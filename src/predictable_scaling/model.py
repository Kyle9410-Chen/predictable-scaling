from huggingface_hub.dataclasses import strict
from transformers import AutoConfig, AutoTokenizer, LlamaConfig, AutoModelForCausalLM, LlamaForCausalLM, LlamaModel, Gemma4TextConfig, initialization as init
from transformers.models.llama.modeling_llama import LlamaPreTrainedModel
import torch.distributed as dist
from liger_kernel.transformers import apply_liger_kernel_to_llama
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM, slice_logits_to_keep
from transformers.modeling_outputs import CausalLMOutputWithPast
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
import torch, torch.nn as nn, torch.nn.functional as F
import math

"""
Requested budget	Layers (L)  Hidden (d)	MLP (m)	Query heads	KV heads	Actual parameters
150M	6	768	    3,072	12	3	149,825,280
300M	9	1,024	5,184	16	4	298,273,792
500M	11	1,536	4,672	24	6	498,731,520
750M	13	1,792	5,888	28	7	745,749,760
1B	    15	1,792	8,000	28	7	995,432,704
"""

class ModelScaleConfig:
    VOCAB_SIZE = 128256
    HEAD_DIM = 64
    
    def __init__(self, layers=6, hidden_size=768, mlp=3072, heads=12, kv_heads=3):
        self.layers = layers
        self.hidden_size = hidden_size
        self.mlp = mlp
        self.heads = heads
        self.kv_heads = kv_heads

    def total_params(self):
        embedding = self.VOCAB_SIZE * self.hidden_size # tie_word_embedding share embedding and lm head

        rms_norm = self.hidden_size

        q_proj = self.hidden_size * self.HEAD_DIM * self.heads
        k_proj = self.hidden_size * self.HEAD_DIM * self.kv_heads
        v_proj = self.hidden_size * self.HEAD_DIM * self.kv_heads
        o_proj = self.hidden_size * self.HEAD_DIM * self.heads
        attn = q_proj + k_proj + v_proj + o_proj

        mlp = 3 * self.hidden_size * self.mlp # gate_proj, up_proj, down_proj (no bias)

        block = rms_norm + attn + mlp + rms_norm

        return embedding + self.layers * block + rms_norm

    def flops_per_token(self, seq_len):
        attn_flops = 6 * self.layers * self.heads * self.HEAD_DIM * seq_len
        return 6 * self.total_params() + attn_flops

predefined_scales = {
    "150M": ModelScaleConfig(6, 768, 3072, 12, 3),
    "300M": ModelScaleConfig(9, 1024, 5184, 16, 4),
    "500M": ModelScaleConfig(11, 1536, 4672, 24, 6),
    "750M": ModelScaleConfig(13, 1792, 5888, 28, 7),
    "1B": ModelScaleConfig(15, 1792, 8000, 28, 7)
}

def build_model(attn_impl="kernels-community/flash-attn3", scale="150M", config=None) -> AutoModelForCausalLM:
    cfg = None

    # custom config override default
    if config is not None:
        cfg = config
    elif scale is not None and scale in predefined_scales:
        cfg = predefined_scales[scale]
    else:
        raise ValueError("Invalid scale: " + str(scale))

    if isinstance(cfg, Gemma4ScaleConfig):
        return build_gemma4(cfg, attn_impl)
    if isinstance(cfg, LlamaKBScaleConfig):
        return build_llama3KB(cfg, attn_impl)

    config = LlamaConfig(
        vocab_size=128256,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.mlp,
        num_hidden_layers=cfg.layers,
        num_attention_heads=cfg.heads,
        num_key_value_heads=cfg.kv_heads,
        head_dim=cfg.HEAD_DIM,
        hidden_act="silu",
        max_position_embeddings=8192,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        # rope_scaling={
        #     "rope_type": "llama3",
        #     "factor": 32.0,
        #     "low_freq_factor": 1.0,
        #     "high_freq_factor": 4.0,
        #     "original_max_position_embeddings": 8192
        # },
        tie_word_embeddings=True,
        attention_bias=False,
        mlp_bias=False,
        initializer_range=0.02,
        bos_token_id=128000,
        eos_token_id=128001,
        use_cache=False,
    )

    # let liger kernel handle LM head, torch compile handle the rest
    apply_liger_kernel_to_llama(rope=False, rms_norm=False, swiglu=False,
                            cross_entropy=False, fused_linear_cross_entropy=True)

    return AutoModelForCausalLM.from_config(config, attn_implementation=attn_impl)

class Gemma4ScaleConfig(ModelScaleConfig):
    """Text-only Gemma 4: 5:1 sliding/global, QK-norm, sandwich norms, no MoE/KV-sharing."""
    def __init__(self, layers, hidden_size, mlp, heads, kv_heads,
                 global_head_dim=128, sliding_window=512, pattern=6, ple_dim=256):
        super().__init__(layers, hidden_size, mlp, heads, kv_heads)
        self.global_head_dim = global_head_dim
        self.sliding_window = sliding_window
        self.ple_dim = ple_dim
        self.layer_types = ["sliding_attention" if (i + 1) % pattern else "full_attention"
                            for i in range(layers)]
        self.layer_types[-1] = "full_attention"  # Gemma4 forces this
    
    def _layer_params(self, hd):
        d, p = self.hidden_size, self.ple_dim
        attn = d * hd * (2 * self.heads + 2 * self.kv_heads)
        ple = (2 * d * p + d) if p else 0           # per_layer_input_gate, per_layer_projection, post norm
        return attn + 2 * hd + 3 * d * self.mlp + 4 * d + ple

    def ple_table_params(self):                     # lookup only: memory, no matmul FLOPs
        return self.VOCAB_SIZE * self.layers * self.ple_dim

    def total_params(self):
        """'Effective' params (excludes the PLE lookup table), used for 6N."""
        n_glob = self.layer_types.count("full_attention")
        n_slide = self.layers - n_glob
        d, p = self.hidden_size, self.ple_dim
        ple_global = (d * self.layers * p + p) if p else 0   # per_layer_model_projection + norm
        return (self.VOCAB_SIZE * d
                + n_slide * self._layer_params(self.HEAD_DIM)
                + n_glob * self._layer_params(self.global_head_dim)
                + d + ple_global)

    def flops_per_token(self, seq_len):
        attn = 0
        for t in self.layer_types:
            if t == "full_attention":
                attn += 6 * self.heads * self.global_head_dim * seq_len
            else:
                attn += 6 * self.heads * self.HEAD_DIM * min(self.sliding_window, seq_len)
        return 6 * self.total_params() + attn


class Gemma4LigerForCausalLM(Gemma4ForCausalLM):
    """Gemma4ForCausalLM with Liger fused linear CE (never materializes full logits)."""
    def __init__(self, config):
        super().__init__(config)
        self.flce = LigerFusedLinearCrossEntropyLoss(softcap=config.final_logit_softcapping)

    def forward(self, input_ids=None, labels=None, logits_to_keep=0, **kwargs):
        h = self.model(input_ids=input_ids, **kwargs).last_hidden_state
        if labels is None:
            logits = self.lm_head(slice_logits_to_keep(h, logits_to_keep))
            return CausalLMOutputWithPast(logits=logits)
        h = h[:, :-1].reshape(-1, h.size(-1))
        y = labels[:, 1:].reshape(-1)
        return CausalLMOutputWithPast(loss=self.flce(self.lm_head.weight, h, y))


predefined_scales.update({
    "gemma4-150M": Gemma4ScaleConfig(6, 768, 3072, 12, 3),
    "gemma4-300M": Gemma4ScaleConfig(9, 1024, 5184, 16, 4),
    "gemma4-500M": Gemma4ScaleConfig(11, 1536, 4672, 24, 6),
    "gemma4-750M": Gemma4ScaleConfig(13, 1792, 5888, 28, 7),
    "gemma4-1B":   Gemma4ScaleConfig(15, 1792, 8000, 28, 7),
}) # append gemma4 spec after the original spec list


def build_gemma4(cfg, attn_impl):
    config = Gemma4TextConfig(
        vocab_size=128256,                 # keep the Llama-3 tokenizer/data
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.mlp,
        num_hidden_layers=cfg.layers,
        num_attention_heads=cfg.heads,
        num_key_value_heads=cfg.kv_heads,
        head_dim=cfg.HEAD_DIM,
        global_head_dim=cfg.global_head_dim,
        sliding_window=cfg.sliding_window,
        layer_types=cfg.layer_types,
        hidden_size_per_layer_input=cfg.ple_dim,     # disable PLE
        vocab_size_per_layer_input=128256,
        max_position_embeddings=8192,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        initializer_range=0.02,
        bos_token_id=128000,
        eos_token_id=128001,
        pad_token_id=None,
        use_cache=False,
    )
    return Gemma4LigerForCausalLM._from_config(config, attn_implementation=attn_impl)

class KnowledgeBase(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.kb_entries, config.kb_dim))

class MemoryPlus(nn.Module):
    # from https://arxiv.org/pdf/2412.09764
    def __init__(self, config, kb):
        super().__init__()
        d, de, = config.hidden_size, config.kb_dim
        self.H, self.dk, self.topk = config.kb_heads, config.kb_key_dim, config.kb_topk
        self._kb = [kb]
        self.n = math.isqrt(config.kb_entries)
        assert self.n * self.n == config.kb_entries, "PKM needs kb_entries = n^2"
        assert self.dk % 2 == 0 and self.topk <= self.n
        self.keys = nn.Parameter(torch.empty(2, self.H, self.n, self.dk // 2))
        self.swilu_proj = nn.Linear(d, de, bias=False)
        self.value_proj = nn.Linear(de, d, bias=False)
        self.q_proj = nn.Linear(d,  self.H * self.dk, bias=False)
        self.register_buffer("usage", torch.zeros(config.kb_entries), persistent=False)

    def forward(self, x):
        shp, H, k, n, h = x.shape[:-1], self.H, self.topk, self.n, self.dk // 2
        q = self.q_proj(x).view(-1, H, 2, h)
        q = F.rms_norm(q, (h,))                                          # unit-RMS half-queries
        s1 = torch.einsum("thd,hnd->thn", q[:, :, 0], self.keys[0])      # [T, H, n]
        s2 = torch.einsum("thd,hnd->thn", q[:, :, 1], self.keys[1])
        v1, i1 = s1.topk(k, dim=-1)                                      # [T, H, k]
        v2, i2 = s2.topk(k, dim=-1)
        cand = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(-2)         # [T, H, k*k]
        scores, c = cand.topk(k, dim=-1)                                 # [T, H, k]
        idx = i1.gather(-1, c // k) * n + i2.gather(-1, c % k)           # row ids into E
        w = scores.float().softmax(-1).to(x.dtype)
        if self.training:
            with torch.no_grad():
                self.usage.index_add_(0, idx.reshape(-1), w.reshape(-1).float())

        E = self._kb[0].weight
        E = F.rms_norm(E, (E.shape[-1],))                                # unit-RMS rows, as in KBCrossAttn
        # fused gather + weighted sum: never materializes [T, H*k, d_E]
        y = F.embedding_bag(idx.reshape(-1, H * k), E, mode="sum",
                            per_sample_weights=w.reshape(-1, H * k))     # [T, d_E]

        y = y.view(*shp, -1)

        return self.value_proj(y * F.silu(self.swilu_proj(x)))

class KBCrossAttn(nn.Module):
    def __init__(self, config, kb):
        super().__init__()
        d, dq, de = config.hidden_size, config.kb_q_dim, config.kb_dim
        self._kb = [kb]
        self.q_proj = nn.Linear(d, dq, bias=False)
        self.k_proj = nn.Linear(de, dq, bias=False)
        self.v_proj = nn.Linear(de, d, bias=False)
        self.b1 = nn.Parameter(torch.zeros(config.kb_entries))   # replaces thresh = Linear(d_E, 1)
        self.out_bias = nn.Parameter(torch.zeros(d))
        self.scale = dq ** -0.5

    def forward(self, x):
        E = self._kb[0].weight
        E = F.rms_norm(E, (E.shape[-1],))                         # unit-RMS rows
        k, v = self.k_proj(E), self.v_proj(E)
        q = F.rms_norm(self.q_proj(x), (self.q_proj.out_features,))   # QK-norm style
        s = F.gelu(q @ k.T * self.scale + self.b1)
        return s @ v + self.out_bias

class PKMCrossAttn(nn.Module):
    """Sparse product-key retrieval (Lample et al. 2019) into the shared KB.

    Per layer: query proj + product sub-keys K1, K2 [heads, n, dk/2] (the "keys").
    Shared:    E [n*n, d_E] is only a value table, read by index (the "lookup").
    Each head: top-k over K1 and K2 separately, top-k of the k*k sums, softmax,
    then a weighted sum of the selected rows of E. Heads are summed in d_E space
    and one per-layer v_proj maps d_E -> d (linear, so same as projecting each row).
    """
    def __init__(self, config, kb):
        super().__init__()
        d, de = config.hidden_size, config.kb_dim
        self.H, self.dk, self.topk = config.kb_heads, config.kb_key_dim, config.kb_topk
        self.n = math.isqrt(config.kb_entries)
        assert self.n * self.n == config.kb_entries, "PKM needs kb_entries = n^2"
        assert self.dk % 2 == 0 and self.topk <= self.n
        self._kb = [kb]
        self.q_proj = nn.Linear(d, self.H * self.dk, bias=False)
        self.keys = nn.Parameter(torch.empty(2, self.H, self.n, self.dk // 2))   # sub-keys K1, K2
        self.v_proj = nn.Linear(de, d, bias=False)
        self.out_bias = nn.Parameter(torch.zeros(d))
        # softmax weight each row of E received since the last reset (train only; read and
        # zeroed by the trainer). Under DDP rank 0's buffer is broadcast, so read it on rank 0.
        self.register_buffer("usage", torch.zeros(config.kb_entries), persistent=False)

    def forward(self, x):
        shp, H, k, n, h = x.shape[:-1], self.H, self.topk, self.n, self.dk // 2
        q = self.q_proj(x).view(-1, H, 2, h)
        q = F.rms_norm(q, (h,))                                          # unit-RMS half-queries
        s1 = torch.einsum("thd,hnd->thn", q[:, :, 0], self.keys[0])      # [T, H, n]
        s2 = torch.einsum("thd,hnd->thn", q[:, :, 1], self.keys[1])
        v1, i1 = s1.topk(k, dim=-1)                                      # [T, H, k]
        v2, i2 = s2.topk(k, dim=-1)
        cand = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(-2)         # [T, H, k*k]
        scores, c = cand.topk(k, dim=-1)                                 # [T, H, k]
        idx = i1.gather(-1, c // k) * n + i2.gather(-1, c % k)           # row ids into E
        w = scores.float().softmax(-1).to(x.dtype)
        if self.training:
            with torch.no_grad():
                self.usage.index_add_(0, idx.reshape(-1), w.reshape(-1).float())

        E = self._kb[0].weight
        E = F.rms_norm(E, (E.shape[-1],))                                # unit-RMS rows, as in KBCrossAttn
        # fused gather + weighted sum: never materializes [T, H*k, d_E]
        r = F.embedding_bag(idx.reshape(-1, H * k), E, mode="sum",
                            per_sample_weights=w.reshape(-1, H * k))     # [T, d_E]
        return self.v_proj(r).view(*shp, -1) + self.out_bias

@strict
class LlamaKBConfig(LlamaConfig):
    model_type = "llama_kb"
    kb_entries: int | None = None   # N: rows of the shared knowledge base E
    kb_dim: int | None = None       # d_E
    kb_q_dim: int | None = None     # d_q, defaults to hidden_size
    kb_type: str = "dense"          # "dense": KBCrossAttn over all N rows; "pkm": PKMCrossAttn; "memplus": MemoryPlus
    kb_heads: int = 4               # pkm: retrieval heads per layer
    kb_key_dim: int = 256           # pkm: query/key dim per head (split into two halves)
    kb_topk: int = 32               # pkm: rows of E read per head per token

    def __post_init__(self, **kwargs):
        if self.kb_q_dim is None:
            self.kb_q_dim = self.hidden_size
        super().__post_init__(**kwargs)

class LlamaKBPreTrainedModel(LlamaPreTrainedModel):
    config_class = LlamaKBConfig

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, KnowledgeBase):
            init.normal_(module.weight, std=1.0)
        elif isinstance(module, KBCrossAttn):
            de, std = self.config.kb_dim, self.config.initializer_range
            init.normal_(module.q_proj.weight, std=std)
            init.normal_(module.k_proj.weight, std=de ** -0.5)
            init.normal_(module.v_proj.weight, std=std * de ** -0.5)
            init.zeros_(module.b1)
            init.zeros_(module.out_bias)
        elif isinstance(module, PKMCrossAttn):
            std = self.config.initializer_range
            init.normal_(module.q_proj.weight, std=std)                  # rms_norm'd anyway
            init.normal_(module.keys, std=(module.dk // 2) ** -0.5)      # half-scores ~ N(0, 1)
            init.normal_(module.v_proj.weight, std=std)
            init.zeros_(module.out_bias)
        elif isinstance(module, MemoryPlus):
            std = self.config.initializer_range
            init.normal_(module.q_proj.weight, std=std)
            init.normal_(module.keys, std=(module.dk // 2) ** -0.5)
            init.normal_(module.swilu_proj.weight, std=std)
            init.normal_(module.value_proj.weight, std=std)

class LlamaKBModel(LlamaKBPreTrainedModel, LlamaModel):
    def __init__(self, config):
        super().__init__(config)
        self.kb = KnowledgeBase(config)                  # E, registered once at model.kb
        block = {"dense": KBCrossAttn, "pkm": PKMCrossAttn, "memplus": MemoryPlus}[config.kb_type]
        for layer in self.layers:
            layer.mlp = block(config, self.kb)           # decoder layer itself unchanged
        self.post_init()

class LlamaKBForCausalLM(LlamaKBPreTrainedModel, LlamaForCausalLM):
    def __init__(self, config):
        LlamaKBPreTrainedModel.__init__(self, config)    # skips LlamaForCausalLM.__init__,
        self.model = LlamaKBModel(config)                # which would build a plain LlamaModel
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
    # forward is inherited from LlamaForCausalLM

AutoConfig.register("llama_kb", LlamaKBConfig)
AutoModelForCausalLM.register(LlamaKBConfig, LlamaKBForCausalLM)

class LlamaKBScaleConfig(ModelScaleConfig):
    """Llama with every MLP replaced by cross-attention to one shared KB E [kb_entries, kb_dim]."""
    def __init__(self, layers, hidden_size, mlp, heads, kv_heads, kb_entries, kb_dim, kb_q_dim=None):
        super().__init__(layers, hidden_size, mlp, heads, kv_heads)
        self.kb_entries, self.kb_dim = kb_entries, kb_dim
        self.kb_q_dim = kb_q_dim or hidden_size

    def total_params(self):
        N = self.kb_entries
        L, d, m, dq, de = self.layers, self.hidden_size, self.mlp, self.kb_q_dim, self.kb_dim
        kb_layer = d * dq + de * dq + de * d + N + d          # q, k, v, thresh, out_bias
        return super().total_params() - L * 3 * d * m + L * kb_layer + self.kb_entries * de

    def flops_per_token(self, seq_len):
        # E is counted once but used by every layer, so count per-token MACs, not 6N.
        L, d, m, N, dq = self.layers, self.hidden_size, self.mlp, self.kb_entries, self.kb_q_dim
        dense = super().total_params() - L * 3 * d * m + L * (d * dq + N * (dq + d))
        return 6 * dense + 6 * L * self.heads * self.HEAD_DIM * seq_len

predefined_scales.update({   # N, d_E matched to the SwiGLU baseline in params and FLOPs/token
    "llama3-kb-150M": LlamaKBScaleConfig(6,  768,  3072, 12, 3, kb_entries=4224,  kb_dim=2880),
    "llama3-kb-300M": LlamaKBScaleConfig(9,  1024, 5184, 16, 4, kb_entries=7296,  kb_dim=5184),
    "llama3-kb-500M": LlamaKBScaleConfig(11, 1536, 4672, 24, 6, kb_entries=6272,  kb_dim=5248),
    "llama3-kb-750M": LlamaKBScaleConfig(13, 1792, 5888, 28, 7, kb_entries=7936,  kb_dim=6784),
    "llama3-kb-1B":   LlamaKBScaleConfig(15, 1792, 8000, 28, 7, kb_entries=11136, kb_dim=9216),
    "llama3-kb-150M-de1536": LlamaKBScaleConfig(6, 768, 3072, 12, 3, kb_entries=4224, kb_dim=1536),
    "llama3-kb-150M-de768":  LlamaKBScaleConfig(6, 768, 3072, 12, 3, kb_entries=4224, kb_dim=768),
})

class LlamaPKMScaleConfig(LlamaKBScaleConfig):
    """Llama with every MLP replaced by PKMCrossAttn into one shared E [n^2, kb_dim]."""
    kb_type = "pkm"
    def __init__(self, layers, hidden_size, mlp, heads, kv_heads, kb_subkeys, kb_dim,
                 kb_heads=4, kb_key_dim=256, kb_topk=32):
        super().__init__(layers, hidden_size, mlp, heads, kv_heads, kb_subkeys ** 2, kb_dim)
        self.kb_subkeys, self.kb_heads, self.kb_key_dim, self.kb_topk = kb_subkeys, kb_heads, kb_key_dim, kb_topk

    def _layer(self, active):
        d, de, H, dk, n = self.hidden_size, self.kb_dim, self.kb_heads, self.kb_key_dim, self.kb_subkeys
        p = d * H * dk + H * n * dk + de * d + d            # q, sub-keys (2 x n x dk/2), v, out_bias
        return p + H * self.kb_topk * de if active else p   # + weighted gather of H*k rows of E

    def total_params(self):
        L, d, m = self.layers, self.hidden_size, self.mlp
        return ModelScaleConfig.total_params(self) - L * 3 * d * m + L * self._layer(False) + self.kb_entries * self.kb_dim

    def flops_per_token(self, seq_len):
        # sparse: E is not read in full, so only the active rows enter the count
        L, d, m = self.layers, self.hidden_size, self.mlp
        dense = ModelScaleConfig.total_params(self) - L * 3 * d * m + L * self._layer(True)
        return 6 * dense + 6 * L * self.heads * self.HEAD_DIM * seq_len

predefined_scales.update({   # params matched to the SwiGLU baseline; FLOPs/token far below it
    "llama3-pkm-150M": LlamaPKMScaleConfig(6, 768, 3072, 12, 3, kb_subkeys=256, kb_dim=512),
})

class LlamaMemoryPlusScaleConfig(LlamaPKMScaleConfig):
    kb_type = "memplus"

    def _layer(self, active):
        d, de, H, dk, n = self.hidden_size, self.kb_dim, self.kb_heads, self.kb_key_dim, self.kb_subkeys
        p = d * H * dk + H * n * dk + 2 * de * d           # q, sub-keys (2 x n x dk/2), value_proj, swilu_proj
        return p + H * self.kb_topk * de if active else p   # + weighted gather of H*k rows of E

predefined_scales.update({
    "llama3-memplus-150M":    LlamaMemoryPlusScaleConfig(6, 768, 3072, 12, 3, kb_subkeys=256, kb_dim=3904),
    "llama3-memplus-150M-h1": LlamaMemoryPlusScaleConfig(6, 768, 3072, 12, 3, kb_subkeys=256, kb_dim=4416, kb_heads=1),
})

def build_llama3KB(cfg, attn_impl):
    config = LlamaKBConfig(
        vocab_size=128256,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.mlp,          # unused: every MLP is replaced by KBCrossAttn
        num_hidden_layers=cfg.layers,
        num_attention_heads=cfg.heads,
        num_key_value_heads=cfg.kv_heads,
        head_dim=cfg.HEAD_DIM,
        hidden_act="silu",
        max_position_embeddings=8192,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        tie_word_embeddings=True,
        attention_bias=False,
        mlp_bias=False,
        initializer_range=0.02,
        bos_token_id=128000,
        eos_token_id=128001,
        use_cache=False,
        kb_entries=cfg.kb_entries,
        kb_dim=cfg.kb_dim,
        kb_q_dim=cfg.kb_q_dim,
        **({"kb_type": cfg.kb_type, "kb_heads": cfg.kb_heads, "kb_key_dim": cfg.kb_key_dim,
            "kb_topk": cfg.kb_topk} if isinstance(cfg, LlamaPKMScaleConfig) else {}),
    )
    # patches LlamaForCausalLM.forward at class level; LlamaKBForCausalLM inherits it
    apply_liger_kernel_to_llama(rope=False, rms_norm=False, swiglu=False,
                                cross_entropy=False, fused_linear_cross_entropy=True)
    return LlamaKBForCausalLM._from_config(config, attn_implementation=attn_impl)

def save_model(model, path):
    model.module.save_pretrained(path)
    AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B").save_pretrained(path)

if __name__ == "__main__":
    print(ModelScaleConfig().total_params())
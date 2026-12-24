from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, AutoModelForCausalLM, Gemma4TextConfig
import torch.distributed as dist
from liger_kernel.transformers import apply_liger_kernel_to_llama
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM, slice_logits_to_keep
from transformers.modeling_outputs import CausalLMOutputWithPast
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from transformers import Qwen3Config, Qwen3ForCausalLM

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

class LlamaLigerForCausalLM(LlamaForCausalLM):
    def __init__(self, config, z_loss: float = 0.0):
        super().__init__(config)
        self.flce = LigerFusedLinearCrossEntropyLoss(lse_square_scale=z_loss, return_z_loss=True)

    def forward(self, input_ids=None, labels=None, logits_to_keep=0, **kwargs):
        h = self.model(input_ids=input_ids, **kwargs).last_hidden_state
        if labels is None:
            return CausalLMOutputWithPast(logits=self.lm_head(slice_logits_to_keep(h, logits_to_keep)))
        h = h[:, :-1].reshape(-1, h.size(-1)); y = labels[:, 1:].reshape(-1)
        o = self.flce(self.lm_head.weight, h, y)
        out = CausalLMOutputWithPast(loss=o.loss)
        out.z_loss = o.z_loss
        return out

class Qwen3LigerForCausalLM(Qwen3ForCausalLM):
    """Our Llama + per-head RMSNorm on q and k before RoPE (Qwen3 attention); everything else identical."""
    def __init__(self, config, z_loss: float = 0.0):
        super().__init__(config)
        self.flce = LigerFusedLinearCrossEntropyLoss(lse_square_scale=z_loss, return_z_loss=True)
    forward = LlamaLigerForCausalLM.forward

def build_model(attn_impl="kernels-community/flash-attn3", scale="150M", config=None, tie_embedding: bool=True, z_loss=0.0, qk_norm: bool=False) -> AutoModelForCausalLM:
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
        tie_word_embeddings=tie_embedding,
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

    if qk_norm:
        qcfg = Qwen3Config(
            vocab_size=config.vocab_size, hidden_size=config.hidden_size, intermediate_size=config.intermediate_size,
            num_hidden_layers=config.num_hidden_layers, num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads, head_dim=config.head_dim, hidden_act="silu",
            max_position_embeddings=config.max_position_embeddings, rms_norm_eps=config.rms_norm_eps,
            rope_parameters=config.rope_parameters, tie_word_embeddings=tie_embedding, attention_bias=False,
            initializer_range=config.initializer_range, bos_token_id=128000, eos_token_id=128001, use_cache=False)
        return Qwen3LigerForCausalLM._from_config(qcfg, attn_implementation=attn_impl, z_loss=z_loss)
    
    return LlamaLigerForCausalLM._from_config(config, attn_implementation=attn_impl, z_loss=z_loss)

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

def save_model(model, path):
    model.module.save_pretrained(path)
    AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B").save_pretrained(path)

if __name__ == "__main__":
    print(ModelScaleConfig().total_params())
from pathlib import Path

from predictable_scaling.dataset_utils import read
import numpy as np
import matplotlib.pyplot as plt
import lance

COLUMNS = ["mtld", "flesch_reading_ease", "n_tokens", "fineweb_edu", "fineweb_edu_int"]

def load(src):
    t = read(src, columns=COLUMNS, limit=None, max_rows=None, fmt="arrow")
    out = {}
    for c in COLUMNS:
        x = t[c].to_numpy()
        out[c] = x[np.isfinite(x)]
    return out

RANGE_PCT = {"mtld": (0, 99.5), "flesch_reading_ease": (5, 99.5), "n_tokens": (0, 80),
             "fineweb_edu": (0, 100), "fineweb_edu_int": (0, 100)}

def plot(data, out):
    fig, axes = plt.subplots(1, len(data), figsize=(13, 4.5))
    for ax, (name, x) in zip(axes, data.items()):
        low, high = np.percentile(x, RANGE_PCT[name])
        ax.hist(x, bins=100, range=(low, high), color='#2a78d6')

        shown = ((x >= low) & (x <= high)).mean()
        ax.set_title(f"{name}  ({1 - shown:.1%} outside range not shown)", loc="left")
        
        med = np.median(x)
        ax.set_xlabel(name)
        ax.axvline(med, color='black')
        ax.text(med, ax.get_ylim()[1] * 0.95, f" median {med:.1f}", va="top")

    fig.tight_layout()
    plt.savefig(out, dpi=150)
    print("saved", out)

GROUP_METRICS = ["mtld", "flesch_reading_ease", "fineweb_edu", "n_tokens"]

def load_grouped(src, n=2_000_000, seed=0):
    """Random sample of rows with metrics plus source / topic / bucket parsed from `subset`."""
    ds = lance.dataset(src)
    idx = np.sort(np.random.default_rng(seed).choice(ds.count_rows(), n, replace=False))
    df = ds.take(idx, columns=GROUP_METRICS + ["subset"]).to_pandas()
    parts = df.pop("subset").str.extract(r"^([^-]+)(?:-(.+?))?(?:-(\d{4}))?$")
    df["source"], df["topic"], df["bucket"] = parts[0], parts[1].fillna("-"), parts[2].fillna("-")
    return df

def wquantile(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]) / w.sum()
    return np.interp(q, c, x[o])

def plot_by_group(df, by, out, min_share=0.005):
    """One panel per metric: token-weighted median and IQR per group, sorted by token share."""
    share = df.groupby(by)["n_tokens"].sum() / df["n_tokens"].sum()
    groups = share[share >= min_share].sort_values().index
    fig, axes = plt.subplots(1, len(GROUP_METRICS), figsize=(4 * len(GROUP_METRICS), 0.32 * len(groups) + 1.5), sharey=True)
    for ax, m in zip(axes, GROUP_METRICS):
        ok = np.isfinite(df[m])
        for i, g in enumerate(groups):
            s = df[ok & (df[by] == g)]
            lo, med, hi = wquantile(s[m].to_numpy(float), s["n_tokens"].to_numpy(float), [0.25, 0.5, 0.75])
            ax.plot([lo, hi], [i, i], color="#2a78d6", lw=3, alpha=0.5)
            ax.plot(med, i, "o", color="#2a78d6", ms=4)
        ax.axvline(wquantile(df.loc[ok, m].to_numpy(float), df.loc[ok, "n_tokens"].to_numpy(float), 0.5), color="black", lw=0.8)
        if m == "n_tokens":
            ax.set_xscale("log")
        ax.set_title(m, loc="left"); ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(range(len(groups)), [f"{g} ({share[g]:.1%})" for g in groups])
    fig.suptitle(f"token-weighted median and IQR by {by} (black: overall median)", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print("saved", out)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--src")
    p.add_argument("--out")
    args = p.parse_args()
    
    plot(load(args.src), Path(args.out) / "score.png")

    df = load_grouped(args.src)
    plot_by_group(df, "source", Path(args.out) / "scores_by_source.png")
    cc = df[df.source == "common_crawl"]
    plot_by_group(cc, "topic", Path(args.out) / "scores_by_topic.png")
    plot_by_group(cc, "bucket", Path(args.out) / "scores_by_bucket.png", min_share=0)
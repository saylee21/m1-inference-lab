# Builds the README charts from measured numbers.
# Sources: harness/reports/bonsai-vs-qwen3-1.7b/latest-*/table.md, harness/results/*.jsonl,
# attention-memory/NOTES.md (full-fa1, full-fa0, kvq sections).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, sys

OUT = sys.argv[1]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white"})
FOOT = "Apple M1 (8-core GPU, 16 GB), llama.cpp b13019 (7f6ead10d), Metal, AC power."

def finish(fig, ax, title, sub, foot, path, grid="both"):
    fig.text(0.03, 0.965, title, fontsize=18, weight="bold", color=INK, va="top")
    fig.text(0.03, 0.905, sub, fontsize=12.5, color=INK2, va="top")
    fig.text(0.03, 0.025, foot, fontsize=10, color=INK2)
    ax.grid(axis=grid, color=GRID, lw=1)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=150)
    plt.close(fig)

# 1. Bonsai: speed vs accuracy
os.makedirs(f"{OUT}/bonsai-vs-qwen3/charts", exist_ok=True)
m = [("Ternary Bonsai 1.7B", "0.49 GB", 65.3, 66.8, 3.0, BLUE),
     ("Qwen3 1.7B Q4_K_M", "1.11 GB", 46.9, 74.4, 2.8, ORANGE),
     ("Qwen3 1.7B Q8_0", "1.83 GB", 31.3, 78.8, 2.6, AQUA)]
fig, ax = plt.subplots(figsize=(11, 6.6))
fig.subplots_adjust(left=0.09, right=0.97, top=0.82, bottom=0.15)
for name, size, tps, acc, se, c in m:
    ax.errorbar(tps, acc, yerr=se, fmt="o", ms=13, color=c, mec="white", mew=2, elinewidth=2, capsize=5, zorder=3)
    ax.annotate(f"{name}\n{size} file, {tps:.1f} tok/s, {acc:.1f}%", (tps, acc), xytext=(14, -4),
                textcoords="offset points", fontsize=12, color=INK, va="center")
ax.set_xlim(25, 82); ax.set_ylim(60, 84)
ax.set_xlabel("decode speed, tokens/s (empty context, batch 1)  →  faster")
ax.set_ylabel("GSM8K, % correct (250 questions)")
finish(fig, ax, "Ternary Bonsai is the fastest, Qwen3 8-bit is the most accurate",
       "Each dot is one model. Error bar = 1 standard error. Bonsai vs Qwen3 Q4_K_M accuracy gap: p = 0.025 (paired McNemar).",
       FOOT + " Decode 3 reps, spread under 2.5%. GSM8K graded on the final answer.",
       f"{OUT}/bonsai-vs-qwen3/charts/speed-vs-accuracy.png")

# 2. Bonsai: decode vs context (grouped bars, three depths)
ctx = ["empty", "4K tokens", "16K tokens"]
dec = {"Ternary Bonsai 1.7B": ([65.3, 43.1, 21.2], BLUE),
       "Qwen3 1.7B Q4_K_M": ([46.9, 34.8, 19.7], ORANGE),
       "Qwen3 1.7B Q8_0": ([31.3, 25.5, 16.2], AQUA)}
fig, ax = plt.subplots(figsize=(11, 6.2))
fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.17)
w = 0.26
for i, (name, (vals, c)) in enumerate(dec.items()):
    xs = [j + (i - 1) * w for j in range(3)]
    bars = ax.bar(xs, vals, w - 0.03, color=c, label=name, zorder=3)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.8, f"{v:.1f}", ha="center", fontsize=11.5, color=INK)
ax.set_xticks(range(3), ctx); ax.set_xlabel("tokens already in the KV cache")
ax.set_ylabel("decode tokens/s"); ax.set_ylim(0, 74)
ax.legend(frameon=False, loc="upper right", fontsize=12)
finish(fig, ax, "Bonsai's speed lead shrinks as the context grows",
       "At 16K tokens, reading the KV cache costs more than reading the weights, and all three models use the same cache.",
       FOOT + " 3 reps per point, spread under 2.5%.",
       f"{OUT}/bonsai-vs-qwen3/charts/decode-vs-context.png", grid="y")

# 3. Attention: decode at 32K, FA on vs off
os.makedirs(f"{OUT}/attention-on-m1/charts", exist_ok=True)
lay = ["MHA", "GQA", "MQA", "MLA\n(absorbed)", "MLA\n(expanded)"]
on = [11.1, 29.6, 37.4, 14.4, 9.5]
off = [6.9, 7.8, 7.9, 1.5, 7.4]
fig, ax = plt.subplots(figsize=(11, 6.2))
fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.17)
w = 0.38
for k, (vals, c, lab) in enumerate([(on, BLUE, "flash attention on"), (off, ORANGE, "flash attention off")]):
    xs = [j + (k - 0.5) * w for j in range(5)]
    ax.bar(xs, vals, w - 0.04, color=c, label=lab, zorder=3)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.5, f"{v:.1f}", ha="center", fontsize=11.5, color=INK)
ax.set_xticks(range(5), lay)
ax.set_ylabel("decode tokens/s at 32K context"); ax.set_ylim(0, 42)
ax.legend(frameon=False, loc="upper right", fontsize=12)
finish(fig, ax, "A smaller KV cache only pays off when flash attention is on",
       "Same 1B model shape, five attention layouts, 32K tokens already in the cache.",
       FOOT + " Random weights, Q4_K_M, 3 reps, spread under 5%.",
       f"{OUT}/attention-on-m1/charts/decode-32k-fa.png", grid="y")

# 4. Attention: KV cache quantization at 32K, relative to f16 cache
lay4 = ["MHA", "GQA", "MQA", "MLA (absorbed)"]
q8 = [1.49, 0.92, 0.76, 0.33]
q4 = [2.12, 0.85, 0.69, 0.16]
fig, ax = plt.subplots(figsize=(11, 6.2))
fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.13)
for k, (vals, c, lab) in enumerate([(q8, BLUE, "q8_0 cache"), (q4, ORANGE, "q4_0 cache")]):
    xs = [j + (k - 0.5) * w for j in range(4)]
    ax.bar(xs, vals, w - 0.04, color=c, label=lab, zorder=3)
    for x, v in zip(xs, vals):
        ax.text(x, v + (0.10 if 0.85 < v < 1.0 else 0.03), f"{v:.2f}x", ha="center", fontsize=11.5, color=INK)
ax.axhline(1.0, color=INK2, lw=1.5, ls="--", zorder=2)
ax.text(1.5, 1.22, "dashed line = f16 cache (1.0x)", color=INK2, fontsize=11.5, ha="center")
ax.set_xticks(range(4), lay4)
ax.set_ylabel("decode speed vs f16 cache, 32K context"); ax.set_ylim(0, 2.4)
ax.legend(frameon=False, loc="upper right", fontsize=12)
finish(fig, ax, "Quantizing the KV cache helps MHA and hurts MLA",
       "Above the line is faster than an f16 cache. MLA with a q4_0 cache runs at 0.16x (14.5 to 2.4 tokens/s).",
       FOOT + " Random weights, Q4_K_M, 3 reps.",
       f"{OUT}/attention-on-m1/charts/kv-quant-32k.png", grid="y")
print("ok")

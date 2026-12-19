# M1 inference lab

Measured LLM inference on a base MacBook M1 (8-core GPU, 16 GB, about 68 GB/s). Every number here comes from a run on that machine, with the raw data next to it.

## Experiments

| | Question | Headline |
|---|---|---|
| [**Ternary Bonsai vs Qwen3 1.7B**](bonsai-vs-qwen3/) | Is a ternary model a better deal than normal 4-bit? | **1.4x faster decode, file 2.3x smaller, but 7.6 points worse on GSM8K (p = 0.025)** |
| [**MLA kernels for Apple Silicon**](mla-metal/) | Can better software make MLA fast on an M1? | **MiniCPM3 4B now runs at 32K context on 16 GB, where mlx-lm runs out of memory. Decode is 1.64x faster at 4K. Runs on any Apple Silicon Mac** |
| [**Attention layouts on M1**](attention-on-m1/) | Does a smaller KV cache make decode faster? | **Only when the kernel is memory bound. MLA is slower than GQA at every context, and a q4_0 KV cache makes it 6x slower** |

<p>
  <a href="bonsai-vs-qwen3/"><img src="bonsai-vs-qwen3/charts/speed-vs-accuracy.png" width="49%" alt="Bonsai vs Qwen3: speed vs accuracy"></a>
  <a href="attention-on-m1/"><img src="attention-on-m1/charts/kv-quant-32k.png" width="49%" alt="KV cache quantization by attention layout"></a>
</p>

## How the runs are kept honest

- **Same machine state every time.** AC power, heavy apps closed, one benchmark at a time, no swap. The CPU speed limit, battery and free memory are recorded before and after every test.
- **Repeats and spread.** 3 reps per speed point (5 for prefill). Points with more than 5% spread are marked noisy and not quoted.
- **Real statistics for accuracy.** Standard errors on every score, and a paired McNemar test when two models answer the same questions.
- **Graders checked by hand.** Default GSM8K graders mis-scored LaTeX and `Answer:` endings, so the headline uses a final-answer grader whose disagreements were checked one by one.
- **Append-only results.** Failed runs stay in the data and are explained, not deleted.
- **Limits stated.** Each page ends with what the result does not prove.

Charts are built by [`scripts/charts.py`](scripts/charts.py) from the measured numbers.

Upstream follow-ups: [llama.cpp#33870](https://github.com/ggml-org/llama.cpp/issues/33870) (M1 Metal matmul thresholds).

By [Saylee Bharsakle](https://github.com/saylee21) · [@say_lee_x](https://x.com/say_lee_x)

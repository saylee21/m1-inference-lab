# Ternary Bonsai 1.7B vs Qwen3 1.7B on a base M1

**Question:** is a ternary model a better deal than a normal 4-bit model on a laptop?

**Short answer:** Ternary Bonsai is the fastest at short context (**65 vs 47 tokens/s**, 1.4x) with a file **less than half the size**. But it lost **7.6 points on GSM8K** against Qwen3 at 4-bit, and that gap is statistically real. Past 16K tokens of context, the speed lead is almost gone.

![Speed vs accuracy](charts/speed-vs-accuracy.png)

## Setup

| | |
|---|---|
| Machine | MacBook Pro 13" M1 2020 (MacBookPro17,1, has a fan), 8-core GPU, 16 GB, about 68 GB/s memory bandwidth |
| Engine | llama.cpp b13019 (`7f6ead10d`), Metal, flash attention on, batch 1 |
| Power | AC power, other heavy apps closed, macOS CPU speed limit 100% before and after every test |
| Models | `Ternary-Bonsai-1.7B-Q2_0_g64.gguf` (0.49 GB), `Qwen3-1.7B-Q4_K_M.gguf` (1.11 GB), `Qwen3-1.7B-Q8_0.gguf` (1.83 GB, reference). Same Qwen3 1.7B shape, different weight storage. sha256 in [`data/results.jsonl`](data/results.jsonl). |
| Thinking | Off for all three models, so they are graded the same way |

## Results

| model | file | prefill 512 | prefill 4096 | decode, empty | decode @4K | decode @16K | WikiText-2 ppl | GSM8K |
|---|---|---|---|---|---|---|---|---|
| **Ternary Bonsai 1.7B** | 0.49 GB | 609 | 524 | **65.3** | **43.1** | **21.2** | 15.63 ± 0.29 | 66.8% ± 3.0 |
| Qwen3 1.7B Q4_K_M | 1.11 GB | 593 | 494 | 46.9 | 34.8 | 19.7 | 15.04 ± 0.29 | 74.4% ± 2.8 |
| Qwen3 1.7B Q8_0 | 1.83 GB | 654 | 537 | 31.3 | 25.5 | 16.2 | 14.83 ± 0.29 | **78.8% ± 2.6** |

Speeds are tokens/s, median of 3 reps, spread under 2.5% at every point. Perplexity: 65,536 tokens, context 2048. GSM8K: the first 250 test questions.

![Decode vs context](charts/decode-vs-context.png)

## Findings

**1. Bonsai's speed comes from reading fewer bytes, but it does not use the bandwidth well.**
Decode at batch 1 is memory bound: each token reads every weight once. File size times tokens/s gives the bandwidth each model actually uses:

| model | GB read per second | share of 68 GB/s |
|---|---|---|
| Bonsai | 0.49 × 65.3 = 32 GB/s | about 47% |
| Qwen3 Q4_K_M | 1.11 × 46.9 = 52 GB/s | about 76% |
| Qwen3 Q8_0 | 1.83 × 31.3 = 57 GB/s | about 84% |

Bonsai reads 2.3x fewer bytes than Q4_K_M but is only 1.4x faster. Unpacking ternary weights costs compute, so the kernel is not limited by memory alone. A faster ternary kernel on Metal could close part of that gap. This is arithmetic from the measured numbers, not a profile.

**2. At long context the KV cache dominates.**
All three models share the same attention shape, so they read the same KV cache. At 16K tokens the cache is about 1.9 GB (28 layers × 8 KV heads × 128 dims × 2 × 2 bytes × 16,384), bigger than any of the three weight files. That is why the gap shrinks from 1.4x to 1.08x.

**3. The accuracy loss is real, and perplexity hides it.**
Perplexity moved only 4% (15.04 to 15.63). GSM8K moved 7.6 points. A paired exact McNemar test on the same 250 questions:

| A vs B | only A right | only B right | p |
|---|---|---|---|
| Bonsai vs Qwen3 Q4_K_M | 23 | 42 | **0.025** |
| Bonsai vs Qwen3 Q8_0 | 13 | 43 | **0.00007** |
| Qwen3 Q4_K_M vs Q8_0 | 18 | 29 | 0.14 (not significant) |

**4. The default graders were wrong in both directions.**
lm-eval's strict grader wants `#### N` at the end and scored the models 40 to 49%. Its flexible grader takes the last number, and fails when an answer ends in LaTeX like `$$`. I added a final-answer grader (last `#### N`, else `\boxed{N}`, else `Answer: N`, else the last number) and hand-checked every disagreement. The ranking also changes: under strict grading Bonsai looks best (49.2% vs 45.6% vs 40.0%). Under final-answer grading it is last.

## What this does not prove

- One machine, one engine build. Other Apple chips or MLX may give a different ratio.
- 250 GSM8K questions, one task. Other tasks may show a smaller or larger gap.
- Run order was fixed (Bonsai, then Q4, then Q8), not rotated. The CPU speed limit stayed at 100% and the 3 reps matched within 2.5%, but that reading does not cover the GPU, so a small order effect is not ruled out.
- The bandwidth shares are arithmetic from file size, not measured with a profiler.

## Raw data

- [`data/results.jsonl`](data/results.jsonl): every row, with machine state before and after, samples, sha256, build. Rows from the first GSM8K attempt are kept and marked as errors (the server hung, fixed and rerun).
  The GSM8K `value` in these rows is lm-eval's strict score, as recorded at run time.
- [`data/gsm8k-answers.jsonl`](data/gsm8k-answers.jsonl): all 750 answers (250 per model) with the question, the target, the full response, the extracted final answer and whether it is correct. Recount the scores from this file: 167, 186 and 197 correct out of 250.
- [`data/table.md`](data/table.md): the generated report table.

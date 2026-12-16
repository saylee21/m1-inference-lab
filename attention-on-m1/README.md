# Attention layouts on a base M1: MHA vs GQA vs MQA vs MLA

**Question:** every new attention layout promises a smaller KV cache. On a laptop GPU, does a smaller cache actually make decode faster?

**Short answer:** only when the attention kernel is limited by memory reads. With flash attention on, GQA and MQA turn their smaller cache into **2.7x and 3.4x** the decode speed of MHA at 32K tokens. MLA has the second smallest cache but is **slower than GQA at every context**, because on this GPU it runs out of compute before it runs out of bandwidth. Quantizing its cache makes it worse: **0.16x** with a q4_0 cache.

![Decode at 32K, flash attention on vs off](charts/decode-32k-fa.png)

## Setup

| | |
|---|---|
| Machine | MacBook Pro 13" M1 2020, 8-core GPU, 16 GB, about 68 GB/s |
| Engine | llama.cpp b13019 (`7f6ead10d`), Metal, batch 1, Q4_K_M weights |
| Models | Random weights in the Llama 3.2 1B shape (2048 wide, 16 layers). Five attention layouts: MHA (32 KV heads), GQA (8), MQA (1), MLA in the DeepSeek-V2-Lite layout, absorbed (latent cache) and expanded (full K/V) |
| Check | The random-weight GQA model matches real Llama-3.2-1B-Instruct Q4_K_M within 1% at every point, prefill and decode, 0 to 32K ([`data/validate-1b.jsonl`](data/validate-1b.jsonl)) |
| Power | AC power, other heavy apps closed, 3 reps per point (5 for prefill) |

KV cache per token: MHA 128 KiB, GQA 32 KiB, MQA 4 KiB, MLA absorbed 18 KiB, MLA expanded 160 KiB.

## Decode speed vs context (flash attention on)

| context | MHA | GQA | MQA | MLA absorbed | MLA expanded |
|---|---|---|---|---|---|
| 0 | 58.6 | 62.9 | 64.3 | 53.7 | 58.5 |
| 4,096 | 38.3 | 54.3 | 56.4 | 37.7 | 35.6 |
| 16,384 | 18.8 | 40.2 | 46.3 | 21.9 | 16.4 |
| 32,768 | 11.1 | 29.6 | 37.4 | 14.4 | 9.5 |

Tokens/s, median of 3 reps, spread under 5%. Full sweep (7 depths) in [`data/full-fa1.jsonl`](data/full-fa1.jsonl).

## Findings

**1. Two groups: memory bound and compute bound.**
I timed one flash attention call per layer with `test-backend-ops` and divided bytes and FLOPs by the time ([`data/kernel-fa-summary.txt`](data/kernel-fa-summary.txt)):

| layout at 32K | GB/s of K/V read | GFLOP/s | bound by |
|---|---|---|---|
| MHA | 59.8 | 60 | memory (88% of 68 GB/s) |
| GQA | 58.9 | 236 | memory |
| MLA expanded | 60.3 | 60 | memory |
| MQA | 11.6 | 370 | compute |
| MLA absorbed | 11.5 | 347 | compute |

The decode kernel tops out at about 350 to 400 GFLOP/s, far below the GPU's spec. So MQA and absorbed MLA save memory traffic they cannot use. At 32K one absorbed MLA layer takes 3.29 ms vs 1.14 ms for GQA, while reading 44% less memory.

**2. Without flash attention, the cache size barely matters.**
With flash attention off, MQA (cache 32x smaller than MHA) is only 1.15x MHA at 32K (7.9 vs 6.9 tokens/s). With it on, the gap is 3.4x. Flash attention speedup at 32K: MHA 1.6x, GQA 3.8x, MQA 4.7x, MLA absorbed 9.6x.

**3. MLA wants a different path for prefill and decode.**
Absorbed MLA is 2.35x slower than expanded at a 16K prompt (178 vs 419 tokens/s prefill, time to first token 92 s vs 39 s), but faster at decode beyond about 1K tokens. vLLM and MLX already switch paths. Mainline llama.cpp always uses the absorbed path for MLA GGUFs.

**4. A quantized KV cache helps only memory-bound layouts.**

![KV cache quantization](charts/kv-quant-32k.png)

q4_0 makes MHA 2.12x faster at 32K, but GQA 0.85x, MQA 0.69x and absorbed MLA 0.16x. Dequantizing adds compute, and the compute-bound layouts have none to spare. Quality cost on real Llama-3.2-1B: q8_0 cache no change (12.34 perplexity), q4_0 +4.3% ([`data/kvq-perplexity.txt`](data/kvq-perplexity.txt)).

**5. Why MLA collapses: dequantization repeats per head.**
At the kernel level, a 32K MLA call goes from 3,262 µs (f16) to 12,143 µs (q8_0) to 25,416 µs (q4_0), 7.8x. A small-head GQA case grows only 2.0x. Metal's decode kernel handles one query head per threadgroup, so each K/V element is dequantized once per head, and MLA has 16 heads reading one big 576-wide latent.

I tested two fixes, 3 rotated rounds each ([`data/kernel-ops/`](data/kernel-ops/)):

| case at 32K | master (µs) | open PR [#30728](https://github.com/ggml-org/llama.cpp/pull/30728) | my head-packing prototype |
|---|---|---|---|
| q4_0 GQA, 4 heads per KV head | 720 | 1.04x | **1.16x** |
| q4_0 GQA, 16 heads per KV head | 724 | 1.02x | **1.22x** |
| f16 GQA, 16 heads per KV head | 361 | 1.05x | 0.76x |
| q4_0 MLA | 25,416 | 0.71x | 1.00x (not engaged) |

Packing the heads of one KV group into one threadgroup helps quantized GQA, but hurts f16, and does not fix MLA: it does not fit in the M1's 32 KB of threadgroup memory at 32K, and at 4K it spills registers. The next idea is to dequantize each K/V chunk once into threadgroup memory and share it across heads.

**6. A 4B model shows the same order, and a memory wall.**
I repeated the speed runs in the exact tensor layout of Qwen3-4B-Instruct-2507 Q4_K_M (2,491,323,904 bytes). The random-weight GQA model matches the real model within 0.2% up to 16K. At 32K the real model is 6% slower (7.70 vs 8.18 tokens/s, both reruns tight), cause not found.

| decode at 32K, 4B shape | KV cache per token | tokens/s | vs GQA |
|---|---|---|---|
| MQA | 18 KiB | 11.1 | 1.36x |
| GQA | 144 KiB | 8.18 | 1.00x |
| MLA absorbed | 40.5 KiB | 3.5 | 0.43x |
| MHA | 576 KiB | not run | |
| MLA expanded | 720 KiB | not run | |

MHA and MLA expanded need about 9 to 11 GiB of KV cache at 16K. With 2.5 GB of weights and llama.cpp's buffers, that is at the edge of the M1's ~12.7 GB Metal working set, so they were capped at 8K. Data: [`data/q4b.jsonl`](data/q4b.jsonl), [`data/q4b-rerun.jsonl`](data/q4b-rerun.jsonl).

**7. Converting a model to MLA costs quality, and the lossy step is partial RoPE.**
SmolLM-135M (GQA) vs its MHA2MLA conversion by OpenMOSS (d_kv 16), plain PyTorch fp32 on MPS, full WikiText-2 test (302,956 tokens scored, 2,048-token windows):

| variant | KV bytes per token (bf16) | perplexity | top-1 agreement with original |
|---|---|---|---|
| original GQA | 23,040 | 17.54 | 100% |
| MLA, fine-tuned | 4,320 | 22.50 (+28%) | 75.1% |
| MLA, no fine-tuning | 4,320 | 85,968 | 1.6% |
| partial RoPE only (8 of 64 dims), no compression | 23,040 | 353 | 22.2% |

The cache shrinks 81%. Without fine-tuning the conversion is unusable, and the partial-RoPE step alone, with no compression, already breaks the model. This is a model converted after training, not one trained with MLA from the start. Data: [`data/mla-quality.jsonl`](data/mla-quality.jsonl).

## What this does not prove

- One machine (base M1), one engine build. M2 and later chips have different kernels and limits.
- Random weights in the speed runs. Validated against a real 1B model within 1%, but only for GQA.
- The kernel timings are for one op, not end-to-end tokens/s.
- Quality is one small model per test and one dataset. Perplexity is not task accuracy.
- The GFLOP/s ceiling is computed from timings, not read from a GPU profiler.

## Raw data

[`data/`](data/): every sweep as JSONL straight from `llama-bench`, the kernel summary, the KV perplexity check, the 4B shape runs, the MLA quality eval, and the raw `test-backend-ops` logs for the kernel comparison.

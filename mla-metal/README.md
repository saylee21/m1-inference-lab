# MLA on Apple Silicon: use the small cache, and make it fast

Multi-head latent attention (MLA) compresses the KV cache into one small vector per token. That only helps if the software stores the small version, and if the extra math it needs is fast.

On a 16 GB M1 neither was true for MiniCPM3 4B. mlx-lm stores its keys and values fully expanded, so an 8K chat already runs out of memory. This folder keeps the small cache and adds Metal kernels for the extra math.

**MiniCPM3 4B, 4-bit, real weights, base M1 with 16 GB. Decode, tokens per second:**

| cached tokens | mlx-lm | this | |
|---|---|---|---|
| empty | **19.0** | 17.9 | 0.94x |
| 2,048 | 12.2 | **15.6** | 1.28x |
| 4,096 | 8.9 | **14.5** | 1.64x |
| 8,192 | swaps, not usable | **12.9** | |
| 16,384 | does not fit, needs about 17 GB | **10.6** | |
| 32,000 | does not fit | **8.3** | |

| | mlx-lm | this |
|---|---|---|
| cache per token | 794 KB | **36 KB** |
| peak memory, 4,096 token prompt | 6.2 GB | **2.8 GB** |
| reading a 2,048 token prompt | **221 tok/s** | 204 tok/s |
| reading a 4,096 token prompt | **199 tok/s** | 190 tok/s |

Median of 5 decode repeats (3 for prompts), spread 1.8% or less, AC power, only one app open. mlx 0.32.4, mlx-lm 0.32.2. Raw data in [`results/`](results/).

It is slower on an empty chat (6%) and at reading the prompt (5 to 8%). It wins from about 2K cached tokens on.

## The kernel on its own

mlx-lm already stores the small cache for DeepSeek V3, so that code shows what the kernel adds. This is a 4B model in that shape with **random weights**, so it measures speed only.

| | mlx-lm, bf16 | mlx-lm, float16 | this, float16 | this vs bf16 | this vs float16 |
|---|---|---|---|---|---|
| decode, empty | 19.1 | 20.1 | 19.9 | 1.05x | 0.99x |
| decode, 8,192 cached | 13.1 | 13.7 | **14.6** | 1.11x | 1.06x |
| decode, 16,384 cached | 10.1 | 10.9 | **12.1** | 1.19x | 1.11x |
| decode, 32,000 cached | 7.1 | 7.9 | **9.3** | 1.31x | 1.18x |
| read a 4,096 token prompt (1 run) | 133 | 184 | **193** | 1.45x | 1.05x |

Part of the gain is float16 instead of bf16. The last column is the kernel and the prompt order alone. Decode is the median of 5, spread 4% or less.

## Run it on your Mac

```bash
git clone https://github.com/saylee21/m1-inference-lab
cd m1-inference-lab/mla-metal
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

python -m mla_metal.bench --quick      # a first look, no model download
python -m mla_metal.bench              # the full synthetic run
python -m mla_metal.bench --tune       # where the kernel starts to win on your chip
```

With the real model (2.4 GB download):

```bash
python -m mla_metal.bench --model mlx-community/MiniCPM3-4B-4bit --verify   # same answers as mlx-lm?
python -m mla_metal.bench --model mlx-community/MiniCPM3-4B-4bit
```

Plug in the charger and close other apps. The `SWAPPED` mark means the Mac ran out of memory, so ignore that row. The run saves a JSON file with the chip, GPU cores, memory, macOS and library versions, power source and results. It stores no names, paths or serial numbers.

**I only have an M1. If you have an M2, M3, M4 or M5, please open an issue with your JSON file.** The tile sizes and the switch point are tuned on my chip. I also expect float16 to matter less on newer chips, and I would like to know.

## Use it in code

```python
from mlx_lm import load
from mla_metal import patch, prefill, make_cache

model, tokenizer = load("mlx-community/MiniCPM3-4B-4bit")
patch(model)
cache = make_cache(model)
logits = prefill(model, tokens, cache)       # tokens has shape [1, N]
logits = model(next_token, cache=cache)      # decode as usual
```

Batch size 1. Works with mlx-lm's `minicpm3` (quantized) and `deepseek_v3` attention. Kernels are tested with 16, 32 and 40 heads.

## What makes it fast

All heads in MLA read one shared cache, so decode attention is a matrix multiply, not one lookup per head. The kernel walks the cache in chunks of 256 tokens and keeps a running softmax, so content and position scores are computed together and never stored.

What I learned on the way, all measured on the M1:

- **An `if` in the hot loop cost about half the speed.** The kernel asked "am I past the end of the cache?" for every small block. Now it asks once per chunk.
- **Loops that are not unrolled were 30x slower** (44.7 ms against 1.5 ms per layer).
- **Three extra tokens made it 60% slower.** 4,096 cached tokens were fast and 4,099 were not, because the last chunk still had checks in its loop. Round numbers in a benchmark hide this.
- **One tile size does not fit all.** With 40 heads, a wider scoring tile was about 5x slower.
- **The prompt is read one layer at a time,** so keys and values are expanded once per token and only one layer's are in memory.

## Is it correct?

- `tests/test_kernels.py`: 108 cases for three model shapes against a float32 CPU reference, worst relative error 2.2e-3.
- `tests/test_models.py`: patched models against mlx-lm's own code. Deliberately broken versions must fail, and do.
- On MiniCPM3 with real weights: the same next token as mlx-lm for all 160 compared tokens (5 prompts, 32 each), mean KL 2.5e-5 or less.

## Earlier work

The ideas are not new, and others got here before me.

- Storing the latent and attending to it directly comes from the [DeepSeek-V2 paper](https://arxiv.org/abs/2405.04434). mlx-lm does it for DeepSeek V3.
- [mlx-lm#1509](https://github.com/ml-explore/mlx-lm/pull/1509) proposed it for DeepSeek V2 and points out that MiniCPM3 has the same issue. It was closed.
- [mlx#3373](https://github.com/ml-explore/mlx/pull/3373) proposed a fused MLA kernel with a 4-bit cache, tested on an M5 Max. It was closed because MLX prefers custom kernels outside the main repo, which is what this is.

## What this does not prove

- One chip. The numbers and the tuning are for a base M1.
- One real model. No full accuracy benchmark has been run on it, only the token comparison above.
- Decode runs fill the cache with random values to save time. On the synthetic model, a real 8K prompt gave the same speed within about 1%.
- One user at a time. There is no batching.

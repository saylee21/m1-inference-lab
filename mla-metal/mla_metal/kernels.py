"""Metal kernels for multi-head latent attention (MLA), run through MLX.

decode_attention   one new token against a long latent cache
prefill_attention  many prompt tokens, causal, against expanded keys and values

Both work in chunks of cached tokens with a running softmax, so the full score table is never stored.
Rules learned by measuring on a base M1:
  - no end-of-cache checks inside the multiply loops (they cost about half the speed)
  - matrix loops fully unrolled, otherwise the 8x8 tiles spill out of registers (30x slower)
  - inputs in float16, running sums in float32
"""
from functools import lru_cache
import mlx.core as mx

HEADER = """#include <metal_simdgroup_matrix>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")
#define EACH(i, n) UNROLL for (int i = 0; i < (n); i++)
typedef simdgroup_half8x8 M8;
typedef simdgroup_float8x8 F8;
// Half and float 8x8 share one lane layout (two elements per lane), so convert lane by lane.
inline F8 widen(thread const M8& a) {
  F8 b; reinterpret_cast<thread float2&>(b) = float2(reinterpret_cast<thread const half2&>(a)); return b;
}
inline M8 narrow(thread const F8& a, float by) {
  M8 b; reinterpret_cast<thread half2&>(b) = half2(by * reinterpret_cast<thread const float2&>(a)); return b;
}
"""
TG_LIMIT = 32768      # bytes of threadgroup memory on every Apple GPU so far


def _tiles(width, q, rows, nrow, ntok, stride=None):
    """Scores for an [nrow*8 queries x ntok*8 tokens] tile over `width` columns."""
    return f"""
      for (int d = 0; d < {width}; d += 8) {{
        F8 a[{nrow}], b[{ntok}]; M8 x;
        EACH(h, {nrow}) {{ simdgroup_load(x, {q} + h * 8 * {width} + d, {width}); a[h] = widen(x); }}
        EACH(u, {ntok}) {{ simdgroup_load(x, {rows} + u * 8 * {width} + d, {stride or width}, ulong2(0), true); b[u] = widen(x); }}
        EACH(h, {nrow}) EACH(u, {ntok}) simdgroup_multiply_accumulate(s[h][u + at], a[h], b[u], s[h][u + at]);
      }}"""


_SOFTMAX = """
  EACH(j, HB) {
    const int r = sg * HB + j;
    threadgroup half* row = S + r * T;
    const int lim = LIMIT;
    const bool open = lim >= T;
    half m = -HALF_MAX;                        // scores and their maximum are float16 values, so stay in float16
    if (open) { UNROLL for (int i = 0; i < T; i += 32) m = max(m, row[i + lane]); }
    else for (int i = lane; i < lim; i += 32) m = max(m, row[i]);
    m = max(simd_max(m), rmax[j]);
    const float f = rmax[j] == -HALF_MAX ? 0.0f : exp(float(rmax[j]) - float(m));
    float sum = 0;
    if (open) { UNROLL for (int i = 0; i < T; i += 32) { const half e = exp(row[i + lane] - m); row[i + lane] = e; sum += e; } }
    else for (int i = lane; i < T; i += 32) { const half e = i < lim ? exp(row[i] - m) : 0.0h; row[i] = e; sum += e; }
    rsum[j] = rsum[j] * f + simd_sum(sum); rmax[j] = m;
    if (lane == 0) fac[(r / 8) * 64 + (r % 8) * 9] = f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
"""


def _decode_source(H, R, P, T, tb, D):
    """tb, D: tile width in 8-blocks for scoring and for the weighted sum. B * width tiles must fit in registers."""
    B, NSG = H // 8, 8
    cols = R // NSG                                             # output columns per SIMD group
    rounds, w = cols // (8 * D), 8 * tb
    return f"""
constexpr int H = {H}, R = {R}, P = {P}, T = {T}, HB = {H // NSG};
threadgroup half S[H * T];
threadgroup half tail[8 * (R + P)];            // last N % 8 cache rows, zero padded
threadgroup float fac[{B} * 64];               // 8x8 diagonal matrices, one rescale factor per head
const int N = dims[0], nch = dims[1], ngr = dims[2];
const int part = threadgroup_position_in_grid.x;
const int sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = sg * 32 + lane;
device float* O = out + part * H * R;
half rmax[HB]; float rsum[HB];
EACH(j, HB) {{ rmax[j] = -HALF_MAX; rsum[j] = 0; }}
for (int i = tid; i < H * R; i += 256) O[i] = 0;
for (int i = tid; i < {B} * 64; i += 256) fac[i] = 0;
if ((N & 7) && part == ngr - 1) {{
  const int first = N & ~7;
  for (int i = tid; i < 8 * (R + P); i += 256) {{
    const int rw = first + i / (R + P), d = i % (R + P);
    tail[i] = rw >= N ? 0.0h : (d < R ? k[rw * R + d] : kp[rw * P + d - R]);
  }}
}}
threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

for (int c = part * nch / ngr; c < (part + 1) * nch / ngr; c++) {{     // even split between groups
  const int base = c * T;
  const bool full = base + T <= N;
  // A. each SIMD group scores {T // NSG} tokens for all heads, content and position together
  for (int to = sg * {T // NSG}; to < (sg + 1) * {T // NSG}; to += {w}) {{
    const int t0 = base + to;
    F8 s[{B}][{tb}];
    EACH(h, {B}) EACH(t, {tb}) s[h][t] = F8(0);
    if (t0 + {w} <= N) {{
      constexpr int at = 0;{_tiles("R", "q", "k + t0 * R", B, tb)}{_tiles("P", "qp", "kp + t0 * P", B, tb)}
    }} else for (int at = 0; at < {tb}; at++) {{    // last chunk: pick the source first, then a loop without checks
      const int row = t0 + at * 8;
      if (row >= N) break;
      if (row + 8 <= N) {{{_tiles("R", "q", "k + row * R", B, 1)}{_tiles("P", "qp", "kp + row * P", B, 1)}
      }} else {{{_tiles("R", "q", "tail", B, 1, "R + P")}{_tiles("P", "qp", "tail + R", B, 1, "R + P")}
      }}
    }}
    EACH(h, {B}) EACH(t, {tb}) simdgroup_store(narrow(s[h][t], scale), S + h * 8 * T + to + t * 8, T);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // B. running max and exp, {H // NSG} heads per SIMD group
{_SOFTMAX.replace("LIMIT", "min(T, N - base)")}
  // C. weighted sum of the same cache rows, each SIMD group owns {cols} of the {R} output columns
  const int tend = full ? T : N - base, twhole = tend & ~7;
  for (int dd = 0; dd < {rounds}; dd++) {{
    const int d0 = sg * {cols} + dd * {8 * D};
    F8 o[{B}][{D}], e[{B}], b[{D}]; M8 x;
    EACH(h, {B}) EACH(d, {D}) o[h][d] = F8(0);
    for (int t = 0; t < twhole; t += 8) {{
      EACH(h, {B}) {{ simdgroup_load(x, S + h * 8 * T + t, T); e[h] = widen(x); }}
      EACH(d, {D}) {{ simdgroup_load(x, k + (base + t) * R + d0 + d * 8, R); b[d] = widen(x); }}
      EACH(h, {B}) EACH(d, {D}) simdgroup_multiply_accumulate(o[h][d], e[h], b[d], o[h][d]);
    }}
    if (twhole < tend) {{
      EACH(h, {B}) {{ simdgroup_load(x, S + h * 8 * T + twhole, T); e[h] = widen(x); }}
      EACH(d, {D}) {{ simdgroup_load(x, tail + d0 + d * 8, R + P); b[d] = widen(x); }}
      EACH(h, {B}) EACH(d, {D}) simdgroup_multiply_accumulate(o[h][d], e[h], b[d], o[h][d]);
    }}
    EACH(h, {B}) {{
      F8 f, old; simdgroup_load(f, fac + h * 64, 8);
      EACH(d, {D}) {{
        device float* p = O + h * 8 * R + d0 + d * 8;
        simdgroup_load(old, p, R);
        simdgroup_multiply_accumulate(o[h][d], f, old, o[h][d]);       // new = rescale * old + this chunk
        simdgroup_store(o[h][d], p, R);
      }}
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
}}
if (lane < HB) {{ pmax[part * H + sg * HB + lane] = rmax[lane]; psum[part * H + sg * HB + lane] = rsum[lane]; }}
"""


@lru_cache(None)
def _decode_kernels(H, R, P, tb=None, D=None):
    if H % 8 or R % 64 or P % 8:
        raise ValueError(f"unsupported MLA shape: {H} heads, latent {R}, rope {P}")
    T = 256
    while H * T * 2 + 16 * (R + P) + H * 32 > TG_LIMIT:
        T //= 2
    if T < 64:
        raise ValueError(f"{H} heads do not fit in threadgroup memory")
    tb = min(tb or (4 if H == 32 else 1), T // 64); D = min(D or 4, R // 64)      # measured on a base M1, see --tune
    main = mx.fast.metal_kernel(name=f"mla_decode_{H}_{R}_{P}_{T}_{tb}_{D}", input_names=["q", "qp", "k", "kp", "scale", "dims"],
                                output_names=["out", "pmax", "psum"], header=HEADER, source=_decode_source(H, R, P, T, tb, D))
    merge = mx.fast.metal_kernel(name=f"mla_merge_{H}_{R}", input_names=["o", "m", "z", "dims"], output_names=["out"], source=f"""
const int h = thread_position_in_grid.y, d = thread_position_in_grid.x, g = dims[0];
float top = -INFINITY, num = 0, den = 0;
for (int p = 0; p < g; p++) top = max(top, m[p * {H} + h]);
for (int p = 0; p < g; p++) {{ const float w = exp(m[p * {H} + h] - top); num += w * o[(p * {H} + h) * {R} + d]; den += w * z[p * {H} + h]; }}
out[h * {R} + d] = half(num / den);
""")
    return main, merge, T


def decode_attention(q, qp, k, kp, scale, groups=16, tile=(None, None)):
    """softmax(scale * (q k^T + qp kp^T)) k, for one new token.

    q [H, R] content query in latent space, qp [H, P] rope query, k [N, R] latent cache, kp [N, P] rope key cache.
    Returns [H, R] in float16.
    """
    (H, R), (N, P), f = q.shape, kp.shape, mx.float16
    main, merge, T = _decode_kernels(H, R, P, *tile)
    q, qp, k, kp = (a.astype(f) for a in (q, qp, k, kp))        # no-op when already float16
    nch = (N + T - 1) // T
    g = min(groups, nch)
    o, m, z = main(inputs=[q, qp, k, kp, float(scale), mx.array([N, nch, g], dtype=mx.int32)], grid=(256 * g, 1, 1),
                   threadgroup=(256, 1, 1), output_shapes=[(g, H, R), (g, H), (g, H)], output_dtypes=[mx.float32] * 3)
    return merge(inputs=[o, m, z, mx.array([g], dtype=mx.int32)], grid=(R, H, 1), threadgroup=(min(R, 256), 1, 1),
                 output_shapes=[(H, R)], output_dtypes=[f])[0]


def decode_matmul(q, qp, k, kp, scale):
    """Same result with two ordinary matmuls. Faster for short caches."""
    s = (q * scale) @ k.T + (qp * scale) @ kp.T
    return mx.softmax(s, axis=-1, precise=True) @ k


def _prefill_source(R, P, V, T, NSG):
    tok, D = T // NSG, V // (8 * NSG)
    return f"""
constexpr int R = {R}, P = {P}, V = {V}, T = {T}, HB = {32 // NSG};
threadgroup half S[32 * T];
threadgroup float fac[4 * 64];
const int pos = dims[0], L = dims[1], cap = dims[2];
const int row0 = threadgroup_position_in_grid.x * 32, head = threadgroup_position_in_grid.y;
const int sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const device half* Q = q + ((size_t)head * L + row0) * R;
const device half* Qp = qp + ((size_t)head * L + row0) * P;
const device half* K = k + (size_t)head * cap * R;
const device half* Vv = v + (size_t)head * cap * V;
const int last = pos + row0 + 32;                // rows of this block see at most this many tokens
half rmax[HB]; float rsum[HB];
EACH(j, HB) {{ rmax[j] = -HALF_MAX; rsum[j] = 0; }}
for (int i = sg * 32 + lane; i < 256; i += {32 * NSG}) fac[i] = 0;
F8 o[4][{D}]; EACH(h, 4) EACH(d, {D}) o[h][d] = F8(0);
for (int base = 0; base < last; base += T) {{
  for (int to = sg * {tok}; to < (sg + 1) * {tok}; to += 32) {{
    const int t0 = base + to;
    if (t0 >= last) break;
    constexpr int at = 0;
    F8 s[4][4]; EACH(h, 4) EACH(t, 4) s[h][t] = F8(0);{_tiles("R", "Q", "K + (size_t)t0 * R", 4, 4)}{_tiles("P", "Qp", "kp + (size_t)t0 * P", 4, 4)}
    EACH(h, 4) EACH(t, 4) simdgroup_store(narrow(s[h][t], scale), S + h * 8 * T + to + t * 8, T);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
{_SOFTMAX.replace("LIMIT", "min(T, pos + row0 + r + 1 - base)       /* causal: a token sees itself and earlier ones */")}
  const int tend = min(T, last - base);
  EACH(h, 4) {{ F8 f; simdgroup_load(f, fac + h * 64, 8); EACH(d, {D}) o[h][d] = f * o[h][d]; }}
  for (int t = 0; t < tend; t += 8) {{
    F8 e[4], b[{D}]; M8 x;
    EACH(h, 4) {{ simdgroup_load(x, S + h * 8 * T + t, T); e[h] = widen(x); }}
    EACH(d, {D}) {{ simdgroup_load(x, Vv + (size_t)(base + t) * V + sg * {D * 8} + d * 8, V); b[d] = widen(x); }}
    EACH(h, 4) EACH(d, {D}) simdgroup_multiply_accumulate(o[h][d], e[h], b[d], o[h][d]);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}}
EACH(j, HB) {{ const int r = sg * HB + j; if (lane == 0) fac[(r / 8) * 64 + (r % 8) * 9] = 1.0f / rsum[j]; }}
threadgroup_barrier(mem_flags::mem_threadgroup);
device half* O = out + ((size_t)head * L + row0) * V + sg * {D * 8};
EACH(h, 4) {{ F8 f; simdgroup_load(f, fac + h * 64, 8); EACH(d, {D}) simdgroup_store(narrow(f * o[h][d], 1.0f), O + h * 8 * V + d * 8, V); }}
"""


CHUNK = 256           # prefill buffers must be a multiple of this long


@lru_cache(None)
def _prefill_kernel(R, P, V, T=None, NSG=None):
    if R % 8 or P % 8 or V not in (64, 128):
        raise ValueError(f"unsupported MLA shape: key {R}, rope {P}, value {V}")
    NSG = NSG or (8 if V == 128 else 4); T = T or 32 * NSG
    return mx.fast.metal_kernel(name=f"mla_prefill_{R}_{P}_{V}_{T}_{NSG}", input_names=["q", "qp", "k", "v", "kp", "scale", "dims"],
                                output_names=["out"], header=HEADER, source=_prefill_source(R, P, V, T, NSG)), NSG


def prefill_attention(q, qp, k, v, kp, scale, pos):
    """Causal attention for prompt rows pos .. pos+L-1.

    q [H, L, R], qp [H, L, P]. Buffers k [H, cap, R], v [H, cap, V], kp [cap, P] in float16, cap a multiple of CHUNK
    and at least pos + L rounded up to 32. Rows past the prompt may hold anything finite. Returns [H, L, V] in float16.
    """
    (H, L0, R), P, V, cap, f = q.shape, qp.shape[2], v.shape[2], k.shape[1], mx.float16
    assert k.dtype == v.dtype == kp.dtype == f and cap % CHUNK == 0 and v.shape[1] == kp.shape[0] == cap
    kern, NSG = _prefill_kernel(R, P, V)
    pad = -L0 % 32
    if pad:
        q, qp = (mx.pad(a, [(0, 0), (0, pad), (0, 0)]) for a in (q, qp))
    L = L0 + pad
    assert pos + L <= cap
    o, = kern(inputs=[q.astype(f), qp.astype(f), k, v, kp, float(scale), mx.array([pos, L, cap], dtype=mx.int32)],
              grid=(L * NSG, H, 1), threadgroup=(32 * NSG, 1, 1), output_shapes=[(H, L, V)], output_dtypes=[f])
    return o[:, :L0]

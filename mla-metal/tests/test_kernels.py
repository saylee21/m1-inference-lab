"""Both kernels against a plain float32 CPU computation, for several real model shapes. Run: python tests/test_kernels.py"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mlx.core as mx
from mla_metal import kernels as K
f = mx.float16; bad = n = 0
rnd = lambda *s: mx.random.normal(s).astype(f)
def check(name, got, ref, tol=1e-2):
    global bad, n
    e = (mx.linalg.norm(got.astype(mx.float32) - ref) / mx.linalg.norm(ref)).item(); n += 1
    if not e < tol: bad += 1; print("FAIL", name, f"{e:.1e}")
    return e
SHAPES = {"MiniCPM3-4B": (40, 256, 32, 64, 64), "synthetic 4B": (32, 512, 64, 128, 128), "DeepSeek-V2-Lite": (16, 512, 64, 128, 128)}
for name, (H, R, P, Rk, V) in SHAPES.items():
    worst = [0, 0]
    for N in (1, 7, 8, 9, 127, 128, 255, 256, 257, 1000, 4099, 8195):
        for amp in (1.0, 4.0):
            mx.random.seed(N); q, qp, k, kp, s = rnd(H, R) * amp, rnd(H, P) * amp, rnd(N, R), rnd(N, P), (Rk + P) ** -0.5
            with mx.stream(mx.cpu):
                a, b, c, d = (x.astype(mx.float32) for x in (q, qp, k, kp)); ref = mx.softmax(s * (a @ c.T + b @ d.T), -1) @ c
            worst[0] = max(worst[0], check(f"{name} decode N={N} amp={amp}", K.decode_attention(q, qp, k, kp, s), ref))
    for L, pos in ((1, 0), (31, 0), (33, 5), (512, 0), (500, 1000), (64, 3001)):
        for amp in (1.0, 4.0):
            cap = -(-(pos + L + 31) // K.CHUNK) * K.CHUNK; N = pos + L; s = (Rk + P) ** -0.5
            q, qp, k, v, kp = rnd(H, L, Rk) * amp, rnd(H, L, P) * amp, rnd(H, cap, Rk), rnd(H, cap, V), rnd(cap, P)
            with mx.stream(mx.cpu):
                a, b, c, d, e = (x.astype(mx.float32) for x in (q, qp, k[:, :N], v[:, :N], kp[:N])); w = s * (a @ c.swapaxes(1, 2) + b @ e.T)
                ref = mx.softmax(mx.where(mx.arange(N)[None] <= (mx.arange(L) + pos)[:, None], w, -mx.inf), -1) @ d
            worst[1] = max(worst[1], check(f"{name} prefill L={L} pos={pos} amp={amp}", K.prefill_attention(q, qp, k, v, kp, s, pos), ref))
    print(f"{name:18s} worst error  decode {worst[0]:.1e}  prefill {worst[1]:.1e}", flush=True)
print(f"{n - bad} of {n} passed"); sys.exit(bad > 0)

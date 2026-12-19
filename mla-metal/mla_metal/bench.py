"""Benchmark MLA on your Mac: mlx-lm's own code against the kernels.

  python -m mla_metal.bench                                  synthetic 4B model, no download
  python -m mla_metal.bench --model mlx-community/MiniCPM3-4B-4bit
  python -m mla_metal.bench --quick                          shorter, for a first look
  python -m mla_metal.bench --tune                           find the crossover length for your chip
  python -m mla_metal.bench --model ... --verify             compare answers on real text, no timing

Decode runs use a cache filled with random numbers, because decode speed depends on sizes, not values.
Each variant runs in its own process, one at a time. Results go to results/<chip>-<time>.json. No personal data is stored.
"""
import argparse, json, platform, re, statistics as st, subprocess, sys, time
from pathlib import Path


def sh(*c):
    try: return subprocess.run(c, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception: return ""


def environment():
    import mlx.core as mx
    from importlib.metadata import version
    g = re.search(r"Total Number of Cores: (\d+)", sh("system_profiler", "SPDisplaysDataType"))
    return dict(chip=sh("sysctl", "-n", "machdep.cpu.brand_string"), gpu_cores=int(g[1]) if g else None,
                memory_gb=round(int(sh("sysctl", "-n", "hw.memsize") or 0) / 2**30), macos=platform.mac_ver()[0],
                mlx=version("mlx"), mlx_lm=version("mlx-lm"), power="AC" if "AC Power" in sh("pmset", "-g", "batt") else "battery",
                gpu_limit_gb=round(mx.device_info()["max_recommended_working_set_size"] / 1e9, 1))


def swaps():
    t = sh("vm_stat"); return [int(re.search(k + r":\s+(\d+)", t)[1]) for k in ("Swapins", "Swapouts")]


def load(name, dtype):
    import mlx.core as mx, mlx.nn as nn
    dt = dict(bf16=mx.bfloat16, f16=mx.float16)[dtype]
    if name.startswith("synthetic-4b"):
        from mlx_lm.models.deepseek_v3 import Model, ModelArgs
        n = int(name.split(":")[1]) if ":" in name else 36
        mx.random.seed(0)
        m = Model(ModelArgs(model_type="deepseek_v3", vocab_size=151936, hidden_size=2560, intermediate_size=9728, num_hidden_layers=n,
                            num_attention_heads=32, num_key_value_heads=32, kv_lora_rank=512, q_lora_rank=None, qk_rope_head_dim=64,
                            v_head_dim=128, qk_nope_head_dim=128, n_routed_experts=None, max_position_embeddings=262144,
                            rms_norm_eps=1e-6, rope_theta=10000.0, rope_scaling=None))
        m.set_dtype(dt); nn.quantize(m, group_size=64, bits=4)
    else:
        from mlx_lm import load as l
        m = l(name)[0]; m.set_dtype(dt)
    mx.eval(m.parameters()); return m


def worker(a):
    """One variant in a fresh process: 'mlx:bf16', 'mlx:f16' or 'ours:f16'."""
    import mlx.core as mx
    from . import adapters as A
    who, dtype = a.worker.split(":"); m = load(a.model, dtype)
    if who == "ours": A.patch(m)
    limit = mx.device_info()["max_recommended_working_set_size"]; V = 1000; tok = mx.array([[1]])
    def cache(d):
        c = A.make_cache(m); mx.eval(m(tok, cache=c))
        if d:
            for x in c:
                z = [(mx.random.normal((1, t.shape[1], d, t.shape[3])) * 0.5).astype(t.dtype) for t in (x.keys, x.values)]
                mx.eval(z); x.state = (*z, d)
        return c
    c = cache(0); per_token = sum((x.keys.nbytes + x.values.nbytes) / x.keys.shape[2] for x in c); weights = mx.get_active_memory() - per_token * c[0].keys.shape[2]; del c
    say = lambda **r: print("@" + json.dumps(dict(variant=a.worker, cache_bytes_per_token=per_token, **r)), flush=True)
    def fits(n, kind):
        need = (weights + per_token * n * 1.1) / 1e9
        if need * 1e9 < limit * 0.95: return True
        say(kind=kind, length=n, skipped=f"needs about {need:.0f} GB, the GPU limit is {limit/1e9:.1f} GB"); return False
    def decode(d):
        c = cache(d); t = tok
        for _ in range(2): mx.eval(m(t, cache=c))
        s = time.perf_counter()
        for _ in range(a.tokens): t = mx.argmax(m(t, cache=c)[:, -1], axis=-1, keepdims=True); mx.eval(t)
        r = a.tokens / (time.perf_counter() - s); del c; mx.clear_cache(); return r
    def read(n):
        t = mx.random.randint(0, V, (1, n)); c = A.make_cache(m); mx.eval(t); mx.reset_peak_memory(); s = time.perf_counter()
        if who == "ours": mx.eval(A.prefill(m, t, c))
        else:
            for i in range(0, n, 2048): mx.eval(m.model(t[:, i:i + 2048], cache=c), [(x.keys, x.values) for x in c])
        r = n / (time.perf_counter() - s); p = mx.get_peak_memory() / 1e9; del c; mx.clear_cache(); return r, p
    decode(0)
    for d in a.depths:
        if fits(d, "decode"):
            w = swaps(); x = [decode(d) for _ in range(a.reps)]; say(kind="decode", length=d, tok_s=x, swap_pages=[q - p for p, q in zip(w, swaps())])
    if a.prompts: read(512)
    for n in a.prompts:
        if fits(n, "prefill"):
            w = swaps(); x = [read(n) for _ in range(a.prefill_reps)]; say(kind="prefill", length=n, tok_s=[r for r, _ in x], peak_gb=max(p for _, p in x), swap_pages=[q - p for p, q in zip(w, swaps())])


def tune(a):
    import mlx.core as mx
    from . import adapters as A, kernels as K
    m = load(a.model if not a.model.startswith("synthetic-4b") else "synthetic-4b:1", "f16"); A.patch(m); s = m.layers[0].self_attn
    H, R, P, Rk, V, scale = next(z for z in A.ADAPTERS if isinstance(s, z.cls)).dims(s); r = lambda *z: mx.random.normal(z).astype(mx.float16)
    best = None
    for N in (515, 1027, 2051, 3075, 4099, 6147, 8195, 12291, 16387):
        D = [(r(H, R), r(H, P), r(N, R), r(N, P)) for _ in range(6)]; mx.eval(D); T = {}
        for _ in range(7):
            for n, f in (("matmul", K.decode_matmul), ("kernel", K.decode_attention)):
                t = time.perf_counter(); prev = None
                for q, qp, k, kp in D * 3: prev = f(q if prev is None else q + prev * 0.001, qp, k, kp, scale)
                mx.eval(prev); T.setdefault(n, []).append((time.perf_counter() - t) / 18e-3)
        x, y = (st.median(T[n][1:]) for n in ("matmul", "kernel")); print(f"{N:6d} cached tokens   matmul {x:.3f} ms   kernel {y:.3f} ms per layer", flush=True)
        best = (best or N) if y < x else None
    print(f"Kernel wins from about {best} tokens. The default is {A.CROSSOVER}; set mla_metal.adapters.CROSSOVER to change it." if best else "Plain matmul won at every length here.")


TEXT = ["Explain in three sentences why the sky is blue.", "What is 17 * 23? Show your steps.", "Write a Python function that reverses a linked list.", "List three differences between a CPU and a GPU."]


def verify(a):
    """Real text: teacher-forced comparison against mlx-lm in float32, plus checks for overflow."""
    import mlx.core as mx
    from mlx_lm import load as l
    from . import adapters as A
    m, tok = l(a.model); long = Path(__file__).with_name("adapters.py").read_text()[:7000]      # about 2,000 tokens: mlx-lm must also fit in memory
    P = [tok.apply_chat_template([dict(role="user", content=t)], add_generation_prompt=True) for t in TEXT] + [tok.apply_chat_template([dict(role="user", content=long + "\n\nSummarize this code.")], add_generation_prompt=True)]
    n = 32
    def gen(p, force=None):
        c = A.make_cache(m); t = mx.array([p])
        y = A.prefill(m, t, c)[0, -1] if patched else [m(t[:, i:i + 512], cache=c) for i in range(0, len(p), 512)][-1][0, -1]
        out, L = [], []
        for i in range(n): L.append(y.astype(mx.float32)); k = int(y.argmax()); out.append(k); y = m(mx.array([[force[i] if force else k]]), cache=c)[0, -1]; mx.eval(y)
        big = max(max(mx.abs(x.keys).max().item(), mx.abs(x.values).max().item()) for x in c); return out, mx.stack(L), big
    patched = False; m.set_dtype(mx.float32); ref = [gen(p) for p in P]; m.set_dtype(mx.float16); half = [gen(p, r[0]) for p, r in zip(P, ref)]
    A.patch(m); patched = True; x = A.CROSSOVER; A.CROSSOVER = 1; res = [gen(p, r[0]) for p, r in zip(P, ref)]; A.CROSSOVER = x; bad = 0
    lp = lambda z: z - mx.logsumexp(z, -1, keepdims=True)
    for p, r, h, o in zip(P, ref, half, res):
        kl = lambda b: (mx.exp(lp(r[1])) * (lp(r[1]) - lp(b[1]))).sum(-1).mean().item(); same = lambda b: sum(i == j for i, j in zip(r[0], b[0]))
        fin = mx.isfinite(o[1]).all().item(); bad += not fin or kl(o) > 0.05
        print(f"prompt {len(p):5d} tokens   same next token: float16 mlx-lm {same(h)}/{n}, kernels {same(o)}/{n}   mean KL {kl(h):.1e} / {kl(o):.1e}   largest cache value {o[2]:.1f}   {'finite' if fin else 'OVERFLOW'}", flush=True)
    print("sample:", tok.decode(res[1][0])[:200].replace("\n", " ")); print("VERIFIED" if not bad else "PROBLEM FOUND"); return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="synthetic-4b"); ap.add_argument("--depths", type=int, nargs="*", default=[0, 4096, 8192, 16384, 32000])
    ap.add_argument("--prompts", type=int, nargs="*", default=[4096, 16384]); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--prefill-reps", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=48); ap.add_argument("--variants", nargs="+", default=["mlx:bf16", "mlx:f16", "ours:f16"])
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--tune", action="store_true"); ap.add_argument("--verify", action="store_true"); ap.add_argument("--worker"); a = ap.parse_args()
    if a.quick: a.depths, a.prompts, a.reps, a.tokens, a.prefill_reps = [0, 16384], [4096], 3, 24, 1
    if a.worker: return worker(a)
    if a.tune: return tune(a)
    if a.verify: sys.exit(verify(a) > 0)
    env = environment(); rows = []; print("  ".join(f"{k} {v}" for k, v in env.items()))
    if env["power"] != "AC": print("WARNING: on battery. Plug in for numbers you can compare.")
    nums = lambda f, v: [f] + [str(x) for x in v]
    for v in a.variants:
        cmd = [sys.executable, "-m", "mla_metal.bench", "--worker", v, "--model", a.model, "--reps", str(a.reps), "--prefill-reps", str(a.prefill_reps), "--tokens", str(a.tokens)] + nums("--depths", a.depths) + nums("--prompts", a.prompts)
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as p:
            for line in p.stdout:
                if not line.startswith("@"): continue
                r = json.loads(line[1:]); rows.append(r)
                if "skipped" in r: print(f"{v:9s} {r['kind']:8s}{r['length']:6d}   skipped, {r['skipped']}", flush=True); continue
                x = r["tok_s"]; md = st.median(x); r.update(median=md, spread_pct=(max(x) - min(x)) / md * 100)
                print(f"{v:9s} {r['kind']:8s}{r['length']:6d} {md:8.2f} tok/s   spread {r['spread_pct']:.1f}%" + (f"   peak {r['peak_gb']:.1f} GB" if "peak_gb" in r else "") + ("   SWAPPED, do not trust" if r["swap_pages"][1] > 1000 else ""), flush=True)
        if p.returncode: print(f"{v} stopped early (exit {p.returncode})")
    out = Path("results"); out.mkdir(exist_ok=True); f = out / f"{env['chip'].replace(' ', '-')}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    f.write_text(json.dumps(dict(environment=env, model=a.model, settings=dict(reps=a.reps, tokens=a.tokens), results=rows), indent=1)); print("saved", f)


if __name__ == "__main__": main()

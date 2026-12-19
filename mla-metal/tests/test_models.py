"""Patched models against mlx-lm's own code on small random models. Broken versions must fail. Run: python tests/test_models.py"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mlx.core as mx, mlx.nn as nn
from mlx_lm.models import deepseek_v3 as ds, minicpm3 as mc
from mla_metal import patch, unpatch, prefill, make_cache
import mla_metal.adapters as P
def build(kind):
    mx.random.seed(0)
    if kind == "minicpm3":
        m = mc.Model(mc.ModelArgs(model_type="minicpm3", hidden_size=2560, dim_model_base=256, num_hidden_layers=2, intermediate_size=1024, num_attention_heads=40, rms_norm_eps=1e-5, vocab_size=2000, num_key_value_heads=40, q_lora_rank=256, qk_nope_head_dim=64, qk_rope_head_dim=32, kv_lora_rank=256, scale_depth=1.4, scale_emb=12, max_position_embeddings=32768, rope_scaling=dict(short_factor=[1.0] * 16, long_factor=[1.1] * 16, original_max_position_embeddings=32768)))
        up = ("q_b_proj", "kv_b_proj", "o_proj")
    else:
        m = ds.Model(ds.ModelArgs(model_type="deepseek_v3", vocab_size=2000, hidden_size=1024, intermediate_size=1024, num_hidden_layers=2, num_attention_heads=32, num_key_value_heads=32, kv_lora_rank=512, q_lora_rank=None, qk_rope_head_dim=64, v_head_dim=128, qk_nope_head_dim=128, n_routed_experts=None, max_position_embeddings=32768, rms_norm_eps=1e-6, rope_theta=1e4, rope_scaling=None)); up = ("q_proj", "kv_a_proj_with_mqa", "o_proj")
    m.set_dtype(mx.float32)
    for l in m.layers:
        for n in up: w = getattr(l.self_attn, n); w.weight = w.weight * 3     # make attention matter in the output
    nn.quantize(m, group_size=64, bits=4); mx.eval(m.parameters()); return m
bad = 0; nrm = lambda a: mx.linalg.norm(a.astype(mx.float32)).item()
def run(m, t, nxt, how):
    c = make_cache(m)
    if how == "layers": out = [prefill(m, t, c)[0, -1]]
    elif how == "two turns": prefill(m, t[:, :500], c); out = [prefill(m, t[:, 500:], c)[0, -1]]
    else:
        for i in range(0, t.shape[1], 512): y = m(t[:, i:i + 512], cache=c); mx.eval(y)
        out = [y[0, -1]]
    for k in nxt: out.append(m(mx.array([[k]]), cache=c)[0, -1])
    r = mx.stack(out).astype(mx.float32); mx.eval(r); return r
for kind in ("deepseek_v3", "minicpm3"):
    unpatch(); m = build(kind); t = mx.random.randint(0, 2000, (1, 1100)); nxt = [5, 9, 77]; ref = run(m, t, nxt, "chunks")
    def rep(name, want=True, **k):
        global bad
        y = run(m, t, nxt, **k); e = nrm(y - ref) / nrm(ref); top = mx.all(y.argmax(-1) == ref.argmax(-1)).item(); ok = e < 2e-2; bad += ok != want
        print(f"{kind:12s} {name:38s} rel diff {e:.1e}  same top token {top}  {'ok' if ok else 'FAIL'}", flush=True)
    patch(m)
    rep("layer-by-layer, matmul decode", how="layers"); rep("512-token chunks", how="chunks"); rep("two turns", how="two turns")
    x = P.CROSSOVER; P.CROSSOVER = 1; rep("layer-by-layer, kernel decode", how="layers")
    real = P.K.decode_attention; P.K.decode_attention = lambda q, qp, *z: real(q, qp * 0, *z); rep("BROKEN decode (must fail)", False, how="layers"); P.K.decode_attention = real; P.CROSSOVER = x
    if kind == "deepseek_v3": rp = P.K.prefill_attention; P.K.prefill_attention = lambda q, qp, *z: rp(q, qp * 0, *z); rep("BROKEN prefill (must fail)", False, how="layers"); P.K.prefill_attention = rp
    else: rs = mx.fast.scaled_dot_product_attention; mx.fast.scaled_dot_product_attention = lambda q, *z, mask=None, **k: rs(q, *z, **k); rep("BROKEN prefill, no causal mask", False, how="layers"); mx.fast.scaled_dot_product_attention = rs
print("ALL AS EXPECTED" if not bad else f"{bad} WRONG"); sys.exit(bad > 0)

"""Plug the MLA kernels into mlx-lm models (batch 1).

    from mlx_lm import load
    from mla_metal import patch, prefill, make_cache
    model, tok = load("mlx-community/MiniCPM3-4B-4bit")
    patch(model)                          # float16 + latent cache + kernels
    cache = make_cache(model)
    logits = prefill(model, tokens, cache)      # tokens [1, N], logits of the last one
    logits = model(next_token, cache=cache)     # decode as usual
"""
import mlx.core as mx
from mlx_lm.models.cache import KVCache
from mlx_lm.models import deepseek_v3, minicpm3
from . import kernels as K

CROSSOVER = 3072            # cache length where the decode kernel takes over from two plain matmuls (base M1, see --tune)
F16 = mx.float16
_stock = {}


class _DeepseekV3:
    """mlx-lm already keeps the latent cache and per-head projections for this one."""
    cls = deepseek_v3.DeepseekV3Attention
    prefill_kernel = True
    @staticmethod
    def setup(a): pass
    @staticmethod
    def dims(a): return a.num_heads, a.kv_lora_rank, a.qk_rope_head_dim, a.qk_nope_head_dim, a.v_head_dim, a.scale
    @staticmethod
    def query(a, x): return a.q_proj(x) if a.q_lora_rank is None else a.q_b_proj(a.q_a_layernorm(a.q_a_proj(x)))
    @staticmethod
    def q_to_latent(a, q): return a.embed_q(q)
    @staticmethod
    def latent_to_v(a, o): return a.unembed_out(o)
    @staticmethod
    def expand(a, kv): return a.embed_q(kv, transpose=False), a.unembed_out(kv)


class _MiniCPM3:
    """mlx-lm stores fully expanded keys and values here. We keep the latent and split kv_b_proj per head, without
    requantizing: its packed rows are output features, so they can be regrouped as they are."""
    cls = minicpm3.Attention
    prefill_kernel = False      # 64-wide values: MLX's own attention on joined keys is faster than our kernel (base M1)
    @staticmethod
    def setup(a):
        H, n, p = a.num_heads, a.qk_nope_head_dim, a.kv_b_proj
        if not hasattr(p, "scales"): raise ValueError("expected a quantized model")
        if p.get("bias") is not None: raise ValueError("kv_b_proj with bias is not supported")
        cut = lambda w: (w.reshape(H, n + a.v_head_dim, -1)[:, :n], w.reshape(H, n + a.v_head_dim, -1)[:, n:])
        parts = [cut(p[z]) for z in ("weight", "scales", "biases")]
        a._mla = dict(k=[mx.contiguous(z[0])[None] for z in parts], v=[mx.contiguous(z[1])[None] for z in parts], q=dict(group_size=p.group_size, bits=p.bits))
        mx.eval(a._mla["k"], a._mla["v"])
    @staticmethod
    def dims(a): return a.num_heads, a.kv_lora_rank, a.qk_rope_head_dim, a.qk_nope_head_dim, a.v_head_dim, a.softmax_scale
    @staticmethod
    def query(a, x): return a.q_b_proj(a.q_a_layernorm(a.q_a_proj(x)))
    @staticmethod
    def q_to_latent(a, q): return mx.quantized_matmul(q, *a._mla["k"], transpose=False, **a._mla["q"])
    @staticmethod
    def latent_to_v(a, o): return mx.quantized_matmul(o, *a._mla["v"], transpose=True, **a._mla["q"])
    @staticmethod
    def expand(a, kv): return tuple(mx.quantized_matmul(kv, *a._mla[z], transpose=True, **a._mla["q"]) for z in "kv")


ADAPTERS = (_DeepseekV3, _MiniCPM3)


class _Expanded:
    """Expanded keys and values of one layer, kept only while the prompt is being read."""
    def __init__(self, ad, a, cap):
        H, R, P, Rk, V, _ = ad.dims(a)
        cap = -(-(cap + 31) // K.CHUNK) * K.CHUNK
        self.join = not ad.prefill_kernel                      # keep content and rope keys side by side
        self.k = mx.zeros((H, cap, Rk + P * self.join), F16)
        self.v, self.kp = mx.zeros((H, cap, V), F16), mx.zeros((cap, P), F16)
    def put(self, ad, a, kv, kp, pos):
        k, v = ad.expand(a, kv); end = pos + kv.shape[2]
        k = k[0].astype(F16)
        if self.join: k = mx.concatenate([k, mx.broadcast_to(kp[0].astype(F16), (*k.shape[:2], kp.shape[3]))], axis=-1)
        self.k[:, pos:end] = k; self.v[:, pos:end] = v[0].astype(F16); self.kp[pos:end] = kp[0, 0].astype(F16)


def _make_call(ad):
    def call(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        if B != 1 or cache is None:
            raise ValueError("mla_metal supports batch 1 with a cache")
        H, R, P, Rk, V, scale = ad.dims(self); pos = cache.offset
        q = ad.query(self, x).reshape(1, L, H, Rk + P).transpose(0, 2, 1, 3)
        q, qp = mx.split(q, [Rk], axis=-1)
        kv, kp = mx.split(self.kv_a_proj_with_mqa(x), [R], axis=-1)
        kv = self.kv_a_layernorm(kv)[:, None]
        qp, kp = self.rope(qp, offset=pos), self.rope(kp[:, None], offset=pos)
        if L == 1:
            ks, kps = cache.update_and_fetch(kv.astype(F16), kp.astype(F16))
            step = K.decode_attention if ks.shape[2] >= CROSSOVER else K.decode_matmul
            o = step(ad.q_to_latent(self, q)[0, :, 0].astype(F16), qp[0, :, 0].astype(F16), ks[0, 0], kps[0, 0], scale)
            o = ad.latent_to_v(self, o[None, :, None].astype(x.dtype))
        else:
            e = getattr(cache, "expanded", None)
            if e is None:                                      # plain chunked call: expand the history for this chunk
                e = _Expanded(ad, self, pos + L)
                if pos: e.put(ad, self, cache.keys[..., :pos, :], cache.values[..., :pos, :], 0)
            e.put(ad, self, kv, kp, pos)
            cache.update_and_fetch(kv.astype(F16), kp.astype(F16))
            if e.join:
                o = mx.fast.scaled_dot_product_attention(mx.concatenate([q, qp], axis=-1).astype(F16), e.k[None, :, :pos + L], e.v[None, :, :pos + L], scale=scale, mask="causal").astype(x.dtype)
            else:
                o = K.prefill_attention(q[0], qp[0], e.k, e.v, e.kp, scale, pos)[None].astype(x.dtype)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(1, L, -1))
    return call


def patch(model, float16_model=True):
    """Switch an mlx-lm MLA model to the latent cache and kernels. float16_model=False keeps the rest in bf16."""
    a0 = model.layers[0].self_attn
    ad = next((z for z in ADAPTERS if isinstance(a0, z.cls)), None)
    if ad is None: raise ValueError(f"no adapter for {type(a0).__module__}.{type(a0).__name__}")
    if float16_model: model.set_dtype(F16)
    for l in model.layers: ad.setup(l.self_attn)
    _stock.setdefault(ad.cls, ad.cls.__call__)
    ad.cls.__call__ = _make_call(ad)
    mx.eval(model.parameters())
    return model


def unpatch():
    for c, f in _stock.items(): c.__call__ = f


def make_cache(model): return [KVCache() for _ in model.layers]


def _embed(model, t):
    h = model.model.embed_tokens(t)
    return h * model.args.scale_emb if isinstance(model, minicpm3.Model) else h


def _head(model, h):
    h = model.model.norm(h)
    if not isinstance(model, minicpm3.Model): return model.lm_head(h)
    if model.args.tie_word_embeddings: return model.model.embed_tokens.as_linear(h)
    return model.lm_head(h / (model.args.hidden_size / model.args.dim_model_base))


def prefill(model, tokens, cache, step=512):
    """Read the prompt one layer at a time, so keys and values are expanded once per token and only one layer's are in
    memory. Fills the cache, returns logits [1, 1, vocab] of the last token."""
    N = tokens.shape[1]; h = _embed(model, tokens); hs = [h[:, i:i + step] for i in range(0, N, step)]
    for l, c in zip(model.layers, cache):
        a = l.self_attn; ad = next(z for z in ADAPTERS if isinstance(a, z.cls)); pos = c.offset
        if N > 1:
            c.expanded = e = _Expanded(ad, a, pos + N)
            if pos: e.put(ad, a, c.keys[..., :pos, :], c.values[..., :pos, :], 0)
        for i, x in enumerate(hs):
            hs[i] = l(x, None, c); ev = [hs[i], c.keys, c.values]
            mx.eval(ev + ([e.k, e.v, e.kp] if N > 1 else [])); del ev, x
        c.expanded = None
    return _head(model, hs[-1][:, -1:])

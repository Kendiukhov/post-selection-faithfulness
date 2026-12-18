"""Independent reference tests of the patching engine ``psf.lm`` on the CPU.

The reference in this file is written from the definitions in the module
docstring of ``psf.lm`` and shares no code with it.  It runs the HuggingFace
``GPT2LMHeadModel`` unchanged (eager attention, all positions of every layer)
with forward pre-hooks on ``attn.c_proj`` (whose input is the concatenation of
the per-head outputs ``z``, head ``h`` occupying coordinates ``h * d_head`` to
``(h + 1) * d_head``) and on ``mlp.c_proj`` (whose input is the vector of
post-activation neurons).  A circuit is evaluated by replacing, for every unit
outside it, that activation at every position by its value in the run on the
corrupted prompt.  An MLP *layer* unit is the set of all neurons of the layer
and is patched at the neurons, not at the MLP output as the engine does, so the
tests also check the engine's identity "patching the output equals patching
all neurons".  Metrics are recomputed in float64 numpy.

Fast tests use small randomly initialised GPT-2 models in float64 and float32
on the CPU.  The GPT-2 small tests (prompts from ``psf.lmtasks``) are skipped
unless the environment variable ``PSF_RUN_SLOW=1`` is set; they need the
locally cached ``gpt2`` weights and the screening files in ``results/tasks``.
Nothing here uses the GPU.
"""

from __future__ import annotations

import contextlib
import copy
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf import lm  # noqa: E402

SLOW = os.environ.get("PSF_RUN_SLOW") == "1"
slow = pytest.mark.skipif(not SLOW, reason="set PSF_RUN_SLOW=1 to run the GPT-2 small reference tests")


# ---------------------------------------------------------------------------
# reference implementation (forward pre-hooks on the HuggingFace model)
# ---------------------------------------------------------------------------


class RefUnits:
    """Unit layout of the module docstring: heads ``l * H + h`` first, then MLP
    units ``L * H + l * M + j`` with ``M = 1`` ("layer") or ``d_mlp``
    ("neuron")."""

    def __init__(self, cfg, granularity):
        self.L, self.H, self.D = cfg.n_layer, cfg.n_head, cfg.n_embd
        self.dh = self.D // self.H
        self.d_mlp = cfg.n_inner if cfg.n_inner is not None else 4 * self.D
        self.M = 1 if granularity == "layer" else self.d_mlp
        self.N = self.L * self.H + self.L * self.M

    def split(self, mask):
        R, nh = mask.shape[0], self.L * self.H
        return mask[:, :nh].reshape(R, self.L, self.H), mask[:, nh:].reshape(R, self.L, self.M)


@contextlib.contextmanager
def _hooks(model, attn_fn=None, mlp_fn=None):
    handles = []
    for l, blk in enumerate(model.transformer.h):
        if attn_fn is not None:
            handles.append(blk.attn.c_proj.register_forward_pre_hook(
                lambda mod, args, l=l: (attn_fn(l, args[0]),)))
        if mlp_fn is not None:
            handles.append(blk.mlp.c_proj.register_forward_pre_hook(
                lambda mod, args, l=l: (mlp_fn(l, args[0]),)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def ref_record(model, tokens):
    """Unpatched run: per layer ``z`` (B, T, D) and neurons (B, T, d_mlp)."""
    z, n = {}, {}

    def fa(l, x):
        z[l] = x.detach().clone()
        return x

    def fm(l, x):
        n[l] = x.detach().clone()
        return x

    with torch.no_grad(), _hooks(model, fa, fm):
        model(torch.as_tensor(np.asarray(tokens)))
    L = model.config.n_layer
    return [z[l] for l in range(L)], [n[l] for l in range(L)]


def ref_patched_logits(model, granularity, tokens, tokens_corrupt, mask, grad=False):
    """Last-position logits (B, V) with ``act <- m * act + (1 - m) * corrupt``
    for every unit; ``mask`` (N,) or (B, N), boolean or float.  With ``grad``
    the mask is a float tensor and the pass is differentiable."""
    U = RefUnits(model.config, granularity)
    zc, nc = ref_record(model, tokens_corrupt)
    m = mask if grad else torch.as_tensor(np.asarray(mask)).to(zc[0].dtype)
    if m.dim() == 1:
        m = m[None]
    mh, mm = U.split(m)

    def fa(l, x):
        w = mh[:, l].repeat_interleave(U.dh, dim=-1)[:, None, :]
        return w * x + (1 - w) * zc[l]

    def fm(l, x):
        w = mm[:, l][:, None, :]
        if U.M == 1:
            w = w.expand(-1, 1, U.d_mlp)
        return w * x + (1 - w) * nc[l]

    with torch.set_grad_enabled(grad), _hooks(model, fa, fm):
        return model(torch.as_tensor(np.asarray(tokens))).logits[:, -1]


def _lse(row, ids):
    v = row[list(ids)]
    mx = v.max()
    return mx + np.log(np.exp(v - mx).sum())


def ref_logit_diff(logits, correct, incorrect):
    x = np.asarray(logits, dtype=np.float64)
    return np.array([_lse(x[i], correct[i]) - _lse(x[i], incorrect[i]) for i in range(x.shape[0])])


def _log_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    mx = x.max(-1, keepdims=True)
    return x - mx - np.log(np.exp(x - mx).sum(-1, keepdims=True))


def _top_gap(x):
    s = np.sort(x, axis=-1)
    return s[..., -1] - s[..., -2]


def ref_scores(model, granularity, batch, masks):
    """Reference of ``score_circuits``, plus the top-1/top-2 logit gaps used to
    recognise ties."""
    U = RefUnits(model.config, granularity)
    tok, tokc = batch["tokens"], batch["tokens_corrupt"]
    cor, inc = batch["correct"], batch["incorrect"]
    with torch.no_grad():
        clean = model(torch.as_tensor(np.asarray(tok))).logits[:, -1].double().numpy()
    logp = _log_softmax(clean)
    masks = np.asarray(masks)
    n, K = clean.shape[0], masks.shape[0]
    out = {"ld": np.zeros((n, K)), "kl": np.zeros((n, K)), "top1": np.zeros((n, K), bool),
           "gap": np.zeros((n, K))}
    for c in range(K):
        lg = ref_patched_logits(model, granularity, tok, tokc, masks[c]).double().numpy()
        out["ld"][:, c] = ref_logit_diff(lg, cor, inc)
        out["kl"][:, c] = (np.exp(logp) * (logp - _log_softmax(lg))).sum(-1)
        out["top1"][:, c] = lg.argmax(-1) == clean.argmax(-1)
        out["gap"][:, c] = np.minimum(_top_gap(lg), _top_gap(clean))
    lg0 = ref_patched_logits(model, granularity, tok, tokc, np.zeros(U.N)).double().numpy()
    out["ld_empty"] = ref_logit_diff(lg0, cor, inc)
    out["ld_full"] = ref_logit_diff(clean, cor, inc)
    out["agree"] = np.sign(out["ld"]) == np.sign(out["ld_full"])[:, None]
    return out


def ref_attribution(model, granularity, batch, steps=1):
    """Reference attribution (n, N): derivative at ``beta = 0`` of LD when the
    activation of unit ``u`` is shifted by ``beta_u * (corrupt - clean)``,
    i.e. the sum over positions and dimensions of ``(corrupt - clean) *
    dLD/dact``; for ``steps > 1`` averaged over runs whose token embeddings
    are ``(1 - a) clean + a corrupt``, ``a = k / steps``, ``k < steps``."""
    U = RefUnits(model.config, granularity)
    tok = torch.as_tensor(np.asarray(batch["tokens"]))
    tokc = torch.as_tensor(np.asarray(batch["tokens_corrupt"]))
    z0, n0 = ref_record(model, tok)
    z1, n1 = ref_record(model, tokc)
    dz = [z1[l] - z0[l] for l in range(U.L)]
    dn = [n1[l] - n0[l] for l in range(U.L)]
    B = tok.shape[0]
    with torch.no_grad():
        e0, e1 = model.transformer.wte(tok), model.transformer.wte(tokc)
    total = torch.zeros(B, U.N, dtype=z0[0].dtype)
    for k in range(steps):
        a = k / steps
        beta = torch.zeros(B, U.N, dtype=z0[0].dtype, requires_grad=True)
        bh, bm = U.split(beta)

        def fa(l, x):
            return x + bh[:, l].repeat_interleave(U.dh, dim=-1)[:, None, :] * dz[l]

        def fm(l, x):
            w = bm[:, l][:, None, :]
            if U.M == 1:
                w = w.expand(-1, 1, U.d_mlp)
            return x + w * dn[l]

        with _hooks(model, fa, fm):
            logits = model(inputs_embeds=(1 - a) * e0 + a * e1).logits[:, -1]
        ld = torch.stack([
            torch.logsumexp(logits[i, list(batch["correct"][i])], 0)
            - torch.logsumexp(logits[i, list(batch["incorrect"][i])], 0)
            for i in range(B)
        ])
        (g,) = torch.autograd.grad(ld.sum(), beta)
        total += g
    return (total / steps).numpy()


def ref_shifted_ld(model, granularity, batch, u, beta):
    """LD of every prompt when only unit ``u`` is set to ``clean + beta *
    (corrupt - clean)``."""
    m = np.ones(RefUnits(model.config, granularity).N)
    m[u] = 1.0 - beta
    lg = ref_patched_logits(model, granularity, batch["tokens"], batch["tokens_corrupt"], m)
    return ref_logit_diff(lg.double().numpy(), batch["correct"], batch["incorrect"])


# ---------------------------------------------------------------------------
# tiny random models and data
# ---------------------------------------------------------------------------

TINY_CONFIGS = {
    "L3H4": dict(n_layer=3, n_head=4, n_embd=32, n_inner=None),
    "L2H2": dict(n_layer=2, n_head=2, n_embd=16, n_inner=24),
}
VOCAB = 97


def tiny_model(seed, n_layer, n_head, n_embd, n_inner):
    """Random GPT-2 in float64 with non-trivial layer norms and biases and
    weights large enough for peaked attention and non-linear MLPs."""
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=VOCAB, n_positions=16, n_embd=n_embd, n_layer=n_layer,
                     n_head=n_head, n_inner=n_inner, resid_pdrop=0.0, embd_pdrop=0.0,
                     attn_pdrop=0.0)
    cfg._attn_implementation = "eager"
    model = GPT2LMHeadModel(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("ln_1.weight", "ln_2.weight", "ln_f.weight")):
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            elif "wte" in name or "wpe" in name:
                p.copy_(torch.randn_like(p))
            else:
                p.copy_(0.25 * torch.randn_like(p))
    model = model.double().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def tiny_batch(seed, n=5, T=8, n_changed=2, template_index=7):
    """Random prompts; the corrupted twin differs at ``n_changed`` positions;
    answer sets of different sizes (1-3 correct, 1-2 incorrect ids)."""
    rng = np.random.default_rng(seed)
    tok = rng.integers(0, VOCAB, size=(n, T))
    tokc = tok.copy()
    for i in range(n):
        pos = rng.choice(T, size=n_changed, replace=False)
        tokc[i, pos] = rng.integers(0, VOCAB, size=n_changed)
    cor, inc = [], []
    for i in range(n):
        ids = rng.permutation(VOCAB)
        a, b = 1 + i % 3, 1 + (i + 1) % 2
        cor.append([int(x) for x in ids[:a]])
        inc.append([int(x) for x in ids[a:a + b]])
    return {"tokens": tok, "tokens_corrupt": tokc, "correct": cor, "incorrect": inc,
            "template_index": template_index}


def mask_set(U, rng, n_random=14):
    """Random circuits of densities 0.05 .. 0.95, structured ones, full, empty."""
    out = [rng.random(U.N) < d for d in np.linspace(0.05, 0.95, n_random)]
    nh = U.L * U.H
    m = np.ones(U.N, bool); m[:U.H] = False; out.append(m)             # first-layer heads out
    m = np.zeros(U.N, bool); m[nh:] = True; out.append(m)              # MLP units only
    m = np.zeros(U.N, bool); m[:nh] = True; out.append(m)              # heads only
    m = np.zeros(U.N, bool); m[(U.L - 1) * U.H:nh] = True; out.append(m)  # last-layer heads only
    out += [np.ones(U.N, bool), np.zeros(U.N, bool)]
    return np.stack(out)


@pytest.fixture(scope="module", params=sorted(TINY_CONFIGS))
def tiny(request):
    m64 = tiny_model(0, **TINY_CONFIGS[request.param])
    return {"f64": m64, "f32": copy.deepcopy(m64).float()}


# tolerances: the engine returns float32 arrays, so even a float64 model is
# compared at float32 storage precision (|LD| <= 20 here: rounding <= 1e-6)
TOL = {"f64": 5e-6, "f32": 1e-4}


def assert_scores_match(res, want, tol, tie=1e-6):
    assert np.abs(res["ld"] - want["ld"]).max() < tol
    assert np.abs(res["kl"] - want["kl"]).max() < tol * (1.0 + want["kl"].max())
    assert np.abs(res["ld_full"] - want["ld_full"]).max() < tol
    assert np.abs(res["ld_empty"] - want["ld_empty"]).max() < tol
    # discrete outputs may differ only at ties of the reference
    bad = res["agree"] != want["agree"]
    near = (np.abs(want["ld"]) < tie) | (np.abs(want["ld_full"])[:, None] < tie)
    assert not (bad & ~near).any()
    bad = res["top1"] != want["top1"]
    assert not (bad & (want["gap"] >= tie)).any()


# ---------------------------------------------------------------------------
# 1. circuit scores
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("granularity", ["layer", "neuron"])
@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_score_circuits_matches_reference(tiny, granularity, precision):
    m64 = tiny["f64"]
    U = RefUnits(m64.config, granularity)
    b = tiny_batch(11)
    masks = mask_set(U, np.random.default_rng(3))
    want = ref_scores(m64, granularity, b, masks)
    # the test is not vacuous: circuits change LD by several units and change
    # the discrete outputs
    assert np.abs(want["ld"] - want["ld_full"][:, None]).max() > 1.0
    assert 0 < want["top1"].mean() < 1 or 0 < want["agree"].mean() < 1
    with lm.LMPatcher(tiny[precision], granularity) as p:
        assert p.units.N == U.N and p.device.type == "cpu"
        assert p.dtype == (torch.float64 if precision == "f64" else torch.float32)
        # the passes below use all three site modes (evaluate a site for all
        # circuits / for none / for a subset): the first in one pass of all
        # circuits, the second in the one-circuit passes of chunk=1
        ext = np.concatenate([masks, np.zeros((1, U.N), bool)])
        modes = set()
        for part in [ext] + [ext[i:i + 1] for i in range(ext.shape[0])]:
            modes |= {mode for kind in p._plan_circuits(part).mode for mode in kind}
        assert {lm._ALL, lm._NONE, lm._SUBSET} <= modes
        for chunk in (None, 1, 5):
            res = p.score_circuits(b, masks, chunk=chunk)
            assert res["ld"].shape == (5, masks.shape[0]) and res["ld_full"].shape == (5,)
            assert_scores_match(res, want, TOL[precision])
    # several prompt sub-batches per call (small forward budget)
    with lm.LMPatcher(tiny[precision], granularity, forward_positions=16) as p:
        assert_scores_match(p.score_circuits(b, masks), want, TOL[precision])


@pytest.mark.parametrize("granularity", ["layer", "neuron"])
def test_evaluate_circuits_over_batches(tiny, granularity):
    m64 = tiny["f64"]
    U = RefUnits(m64.config, granularity)
    b1, b2 = tiny_batch(21, n=5, T=8, template_index=3), tiny_batch(22, n=4, T=6, template_index=9)
    masks = mask_set(U, np.random.default_rng(4), n_random=6)
    w1, w2 = ref_scores(m64, granularity, b1, masks), ref_scores(m64, granularity, b2, masks)
    want = {k: np.concatenate([w1[k], w2[k]]) for k in w1}
    with lm.LMPatcher(m64, granularity) as p:
        res = lm.evaluate_circuits(p, [b1, b2], masks, batch_size=3)
    assert_scores_match(res, want, TOL["f64"])
    assert res["template_index"].tolist() == [3] * 5 + [9] * 4


@pytest.mark.parametrize("granularity", ["layer", "neuron"])
def test_run_masked_exact_in_double_precision(tiny, granularity):
    """Logits of single boolean circuits and of per-row float masks agree with
    the reference to double precision (no float32 storage involved)."""
    m64 = tiny["f64"]
    U = RefUnits(m64.config, granularity)
    b = tiny_batch(31)
    rng = np.random.default_rng(5)
    with lm.LMPatcher(m64, granularity) as p:
        p.cache_corrupt(b["tokens_corrupt"])
        for mask in mask_set(U, rng, n_random=6):
            got = p.run_masked(b["tokens"], mask).numpy()
            want = ref_patched_logits(m64, granularity, b["tokens"], b["tokens_corrupt"], mask).numpy()
            assert np.abs(got - want).max() < 1e-10
        fm = rng.random((5, U.N))
        got = p.run_masked(b["tokens"], fm).numpy()
        want = ref_patched_logits(m64, granularity, b["tokens"], b["tokens_corrupt"], fm).numpy()
        assert np.abs(got - want).max() < 1e-10
        p.clear_cache()


# ---------------------------------------------------------------------------
# 2. attribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("granularity", ["layer", "neuron"])
@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_attribution_matches_autograd_reference(tiny, granularity, precision):
    m64 = tiny["f64"]
    b = tiny_batch(41)
    want = ref_attribution(m64, granularity, b, steps=1)
    want_ig = ref_attribution(m64, granularity, b, steps=4)
    assert np.abs(want).max() > 1.0
    tol = TOL[precision] * max(1.0, np.abs(want).max())
    # grad_positions=16: two prompts per pass, so the chunking is exercised
    with lm.LMPatcher(tiny[precision], granularity, grad_positions=16) as p:
        atp = p.attribution(b, "atp")
        assert np.abs(atp - want).max() < tol
        assert np.array_equal(p.attribution(b, "ig", steps=1), atp)
        assert np.abs(p.attribution(b, "ig", steps=4) - want_ig).max() < tol
        both = lm.attribution_scores(p, [b, b], "atp", batch_size=2)
        assert np.abs(both - np.concatenate([want, want])).max() < tol


@pytest.mark.parametrize("granularity", ["layer", "neuron"])
def test_atp_is_the_derivative_of_ld_along_the_patch(granularity):
    """Central finite differences of LD(clean + beta * (corrupt - clean)) for
    every unit, and the gradient of LD with respect to the mask at the full
    circuit, which must be minus the attribution."""
    m64 = tiny_model(1, **TINY_CONFIGS["L2H2"])
    U = RefUnits(m64.config, granularity)
    b = tiny_batch(51, n=3, T=6)
    eps = 1e-5
    fd = np.stack([(ref_shifted_ld(m64, granularity, b, u, eps)
                    - ref_shifted_ld(m64, granularity, b, u, -eps)) / (2 * eps) for u in range(U.N)], axis=1)
    exact = np.stack([ref_shifted_ld(m64, granularity, b, u, 1.0) for u in range(U.N)], axis=1)
    exact -= ref_shifted_ld(m64, granularity, b, 0, 0.0)[:, None]
    with lm.LMPatcher(m64, granularity) as p:
        atp = p.attribution(b, "atp").astype(np.float64)
        p.cache_corrupt(b["tokens_corrupt"])
        mask = torch.ones(3, U.N, dtype=torch.float64, requires_grad=True)
        ld = lm.logit_diff(p.run_masked(b["tokens"], mask, grad=True), b["correct"], b["incorrect"])
        (g,) = torch.autograd.grad(ld.sum(), mask)
        p.clear_cache()
    scale = max(1.0, np.abs(fd).max())
    assert np.abs(atp - fd).max() < 1e-5 * scale
    assert np.abs(g.numpy() + atp).max() < 1e-5 * scale
    # sign convention: negative attribution = patching the unit lowers LD (first order)
    big = np.abs(exact) > 0.05
    assert np.mean(np.sign(atp[big]) == np.sign(exact[big])) > 0.8


# ---------------------------------------------------------------------------
# 3. learned masks
# ---------------------------------------------------------------------------


def test_mask_from_logits_rule():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0.0, 3.0, 5000), [0.0, -0.0, 1e-12, -1e-12, 50.0, -50.0, 800.0, -800.0]])
    with np.errstate(over="ignore"):
        direct = np.clip(1.0 / (1.0 + np.exp(-x)) * (lm.HC_HIGH - lm.HC_LOW) + lm.HC_LOW, 0.0, 1.0)
    assert np.abs(lm.hard_concrete_gate(x) - direct).max() < 1e-12
    assert np.array_equal(lm.mask_from_logits(x), x > 0)
    assert lm.LMPatcher.mask_from_logits is lm.mask_from_logits
    # stretch limits symmetric about 1/2, so "gate > 1/2" is "logit > 0"
    assert lm.HC_LOW + lm.HC_HIGH == pytest.approx(1.0)


@pytest.mark.parametrize("granularity", ["layer", "neuron"])
def test_learn_mask_objective_matches_reference(granularity):
    """The first-step loss of learn_mask (with the documented gate noise) and
    the gradient of the mean KL with respect to a per-row float mask agree
    with the reference."""
    m64 = tiny_model(0, **TINY_CONFIGS["L3H4"])
    U = RefUnits(m64.config, granularity)
    b = tiny_batch(61, n=6)
    seed, lam, init, beta = 5, 0.7, 3.0, lm.HC_TEMPERATURE
    with torch.no_grad():
        logp = torch.log_softmax(m64(torch.as_tensor(b["tokens"])).logits[:, -1], -1)
    with lm.LMPatcher(m64, granularity) as p:
        hist = []
        p.learn_mask(b, lam=lam, steps=1, batch_size=32, seed=seed, init_logit=init, history=hist)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        u = torch.rand((6, U.N), generator=gen, dtype=torch.float32).clamp_(1e-6, 1 - 1e-6)
        s = torch.sigmoid(((torch.log(u) - torch.log1p(-u)).double() + init) / beta)
        m = (s * (lm.HC_HIGH - lm.HC_LOW) + lm.HC_LOW).clamp(0, 1)
        lg = ref_patched_logits(m64, granularity, b["tokens"], b["tokens_corrupt"], m.numpy())
        kl = (logp.exp() * (logp - torch.log_softmax(lg, -1))).sum(-1).mean().item()
        kept = torch.sigmoid(torch.tensor(init - beta * math.log(-lm.HC_LOW / lm.HC_HIGH),
                                          dtype=torch.float64)).item()
        assert hist[0]["kl"] == pytest.approx(kl, rel=1e-9, abs=1e-12)
        assert hist[0]["kept"] == pytest.approx(kept, rel=1e-12)
        assert hist[0]["loss"] == pytest.approx(kl + lam * kept, rel=1e-9)
        mm = np.random.default_rng(1).random((6, U.N))
        me = torch.tensor(mm, requires_grad=True)
        p.cache_corrupt(b["tokens_corrupt"])
        out = p.run_masked(b["tokens"], me, grad=True)
        p.clear_cache()
        (ge,) = torch.autograd.grad((logp.exp() * (logp - torch.log_softmax(out, -1))).sum(-1).mean(), me)
    mr = torch.tensor(mm, requires_grad=True)
    out = ref_patched_logits(m64, granularity, b["tokens"], b["tokens_corrupt"], mr, grad=True)
    (gr,) = torch.autograd.grad((logp.exp() * (logp - torch.log_softmax(out, -1))).sum(-1).mean(), mr)
    assert float((ge - gr).abs().max()) < 1e-10 * max(1.0, float(gr.abs().max()))


def test_learn_mask_sparsity_grows_with_the_penalty():
    m64 = tiny_model(0, **TINY_CONFIGS["L2H2"])
    b = tiny_batch(71, n=12, T=6)
    with lm.LMPatcher(m64, "neuron") as p:
        sizes = [int(lm.mask_from_logits(p.learn_mask(b, lam=lam, steps=120, batch_size=6, seed=0)).sum())
                 for lam in (0.0, 0.3, 1.0, 3.0, 10.0)]
    assert all(a >= c for a, c in zip(sizes, sizes[1:])), sizes
    assert sizes[0] > sizes[-1]


@pytest.mark.parametrize("retain_bytes", [750_000_000, 0])
def test_learn_mask_uses_only_the_given_prompts(retain_bytes):
    m64 = tiny_model(0, **TINY_CONFIGS["L2H2"])
    b1, b2, other = tiny_batch(81, n=7), tiny_batch(82, n=5), tiny_batch(83, n=7)
    given = {tuple(r) for bt in (b1, b2) for arr in (bt["tokens"], bt["tokens_corrupt"]) for r in arr.tolist()}
    rows1 = {tuple(r) for r in b1["tokens"].tolist()}
    with lm.LMPatcher(m64, "neuron", retain_bytes=retain_bytes) as p:
        seen, mixed = [], []
        cap, fwd, pat = p._capture_run, p._forward, p._run_patched

        def capture(tok):
            seen.extend(tuple(r) for r in tok.tolist())
            return cap(tok)

        def forward(tok=None, wte=None):
            if tok is not None:
                seen.extend(tuple(r) for r in tok.tolist())
            return fwd(tok, wte)

        def patched(tok, plan, start=0, hidden=None):
            rows = [tuple(r) for r in tok.tolist()]
            seen.extend(rows)
            mixed.append(len({r in rows1 for r in rows}) > 1)
            return pat(tok, plan, start, hidden)

        p._capture_run, p._forward, p._run_patched = capture, forward, patched
        p.score_circuits(other, np.ones((1, p.units.N), bool))  # leave state from other prompts
        seen.clear()
        logits = p.learn_mask([b1, b2], lam=0.5, steps=8, batch_size=4, seed=3)
    assert seen and all(r in given for r in seen)
    assert mixed and not any(mixed)
    with lm.LMPatcher(m64, "neuron", retain_bytes=retain_bytes) as q:
        assert np.array_equal(logits, q.learn_mask([b1, b2], lam=0.5, steps=8, batch_size=4, seed=3))


# ---------------------------------------------------------------------------
# 4. ACDC (node level, granularity "layer")
# ---------------------------------------------------------------------------


def test_acdc_sweep_matches_reference_loop():
    m64 = tiny_model(0, **TINY_CONFIGS["L3H4"])
    U = RefUnits(m64.config, "layer")
    b = tiny_batch(91, n=6)

    def mean_kl(keep):
        return float(ref_scores(m64, "layer", b, keep[None])["kl"].mean())

    tau = 0.05 * mean_kl(np.zeros(U.N, bool))
    keep, current = np.ones(U.N, bool), mean_kl(np.ones(U.N, bool))
    with lm.LMPatcher(m64, "layer") as p:
        order = p.acdc_order("reverse")
        got = p.acdc_sweep(b, tau=tau)
    assert order.tolist() == [U.L * U.H + l if j < 0 else l * U.H + j
                              for l in reversed(range(U.L)) for j in [-1] + list(reversed(range(U.H)))]
    for u in order:
        keep[u] = False
        new = mean_kl(keep)
        if new - current < tau:
            current = new
        else:
            keep[u] = True
    assert np.array_equal(got, keep)
    assert 0 < got.sum() < U.N


# ---------------------------------------------------------------------------
# 5. GPT-2 small with task prompts (PSF_RUN_SLOW=1)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gpt2():
    torch.set_num_threads(min(2, torch.get_num_threads()))
    model, tokenizer = lm.load_model("gpt2", "cpu")
    m64 = copy.deepcopy(model).double()
    m64.config._attn_implementation = "eager"
    return model, m64, tokenizer


def task_batches(tokenizer, name, n_templates=2, per_template=3, seed=12345):
    from psf.lmtasks import load_task

    task = load_task(name)
    ids = task.screened()
    pick = [ids[i] for i in np.random.default_rng(seed).choice(len(ids), size=n_templates, replace=False)]
    return [{"tokens": t.tokens, "tokens_corrupt": t.tokens_corrupt, "correct": t.correct,
             "incorrect": t.incorrect, "template_index": t.template_index}
            for t in task.sample(tokenizer, pick, per_template, np.random.default_rng(seed + 1))]


@slow
@pytest.mark.parametrize("granularity", ["layer", "neuron"])
@pytest.mark.parametrize("task", ["ioi", "greater_than"])
def test_gpt2_small_scores_match_reference(gpt2, task, granularity):
    model, m64, tokenizer = gpt2
    batches = task_batches(tokenizer, task)
    U = RefUnits(m64.config, granularity)
    masks = mask_set(U, np.random.default_rng(6), n_random=12)
    want = [ref_scores(m64, granularity, bt, masks) for bt in batches]
    want = {k: np.concatenate([w[k] for w in want]) for k in want[0]}
    with lm.LMPatcher(model, granularity) as p:
        res = lm.evaluate_circuits(p, batches, masks)
    # float32 engine against a float64 reference: logits of size ~100 carry ~1e-4 rounding
    assert_scores_match(res, want, 1e-3, tie=1e-3)
    assert np.abs(want["ld"] - want["ld_full"][:, None]).max() > 1.0


@slow
@pytest.mark.parametrize("granularity", ["layer", "neuron"])
@pytest.mark.parametrize("task", ["ioi", "greater_than"])
def test_gpt2_small_atp_matches_reference(gpt2, task, granularity):
    model, m64, tokenizer = gpt2
    batches = task_batches(tokenizer, task, n_templates=1)
    want = ref_attribution(m64, granularity, batches[0])
    with lm.LMPatcher(model, granularity) as p:
        atp = lm.attribution_scores(p, batches, "atp")
    assert np.abs(atp - want).max() < 1e-3 * max(1.0, np.abs(want).max())

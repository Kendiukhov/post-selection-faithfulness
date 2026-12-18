"""Tests of the counterfactual activation-patching engine (``psf.lm``).

They need the Apple GPU (MPS) and the locally cached GPT-2 small / medium.
The reference implementations in this file are deliberately naive: plain
PyTorch hooks on the HuggingFace model that swap in corrupted activations (or
perturb them), written without any code from ``psf.lm``.  Prompts come from
``psf.ioi`` through a small adapter that produces objects with the fields of
the data interface (``tokens``, ``tokens_corrupt``, ``correct``, ``incorrect``,
``template_index``).
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf import lm  # noqa: E402
from psf.ioi import IOI_TEMPLATES, build_ioi_dataset  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="the engine tests need the MPS device"
)

DEVICE = "mps"
TOL = 1e-3  # tolerance on logits


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def ioi_batches(tokenizer, n_per_template, template_ids, seed=0):
    """Adapter: ``psf.ioi`` groups -> batch objects of the data interface.
    The corrupted prompt is the "ABC" prompt (three unrelated names)."""
    ds = build_ioi_dataset(
        tokenizer,
        n_per_template=n_per_template,
        templates=[IOI_TEMPLATES[i] for i in template_ids],
        seed=seed,
    )
    out = []
    for g, tid in zip(ds.groups, template_ids):
        out.append(
            SimpleNamespace(
                tokens=g["tokens"],
                tokens_corrupt=g["tokens_abc"],
                correct=[[int(t)] for t in g["io_tok"]],
                incorrect=[[int(t)] for t in g["s_tok"]],
                template_index=int(tid),
            )
        )
    return out


@pytest.fixture(scope="module")
def gpt2():
    model, tokenizer = lm.load_model("gpt2", DEVICE)
    return model, tokenizer


@pytest.fixture(scope="module")
def model(gpt2):
    return gpt2[0]


@pytest.fixture(scope="module")
def batches(gpt2):
    # templates 0, 2 and 5 have 15, 19 and 18 tokens
    return ioi_batches(gpt2[1], 8, (0, 2, 5), seed=0)


@pytest.fixture(scope="module")
def patchers(model):
    ps = {g: lm.LMPatcher(model, g) for g in ("layer", "neuron")}
    yield ps
    for p in ps.values():
        p.close()


def dev(x, model=None):
    """``x`` as a tensor on the device of ``model`` (default: the test device)."""
    device = DEVICE if model is None else next(model.parameters()).device
    return torch.as_tensor(np.asarray(x), device=device)


# ---------------------------------------------------------------------------
# independent reference implementation (plain hooks, nothing from psf.lm)
# ---------------------------------------------------------------------------


def capture(model, tokens):
    """Inputs of ``attn.c_proj`` (z) and ``mlp.c_proj`` (neurons) of every
    block in an ordinary forward pass, and the last-position logits."""
    z, a, handles = {}, {}, []
    for l, blk in enumerate(model.transformer.h):
        handles.append(
            blk.attn.c_proj.register_forward_pre_hook(
                lambda mod, args, l=l: z.__setitem__(l, args[0].detach().clone())
            )
        )
        handles.append(
            blk.mlp.c_proj.register_forward_pre_hook(
                lambda mod, args, l=l: a.__setitem__(l, args[0].detach().clone())
            )
        )
    try:
        with torch.no_grad():
            logits = model(dev(tokens, model)).logits[:, -1]
    finally:
        for h in handles:
            h.remove()
    return z, a, logits


def split_mask(model, mask, granularity):
    """Flat circuit -> (head_keep (L, H), neuron_keep (L, d_mlp)) following the
    documented index convention: heads first (l * H + h), then MLP units."""
    cfg = model.config
    L, H, d_mlp = cfg.n_layer, cfg.n_head, cfg.n_inner or 4 * cfg.n_embd
    mask = np.asarray(mask, dtype=bool)
    head_keep = mask[: L * H].reshape(L, H)
    rest = mask[L * H :]
    if granularity == "layer":
        assert rest.shape == (L,)
        neuron_keep = np.repeat(rest[:, None], d_mlp, axis=1)
    else:
        assert rest.shape == (L * d_mlp,)
        neuron_keep = rest.reshape(L, d_mlp)
    return head_keep, neuron_keep


def reference_logits(model, tokens, tokens_corrupt, head_keep, neuron_keep, corrupt=None):
    """Clean run in which every head / neuron that is not kept gets, at all
    positions, its activation from the run on the corrupted prompts
    (``corrupt``: the result of ``capture(model, tokens_corrupt)``, to reuse it)."""
    dh = model.config.n_embd // model.config.n_head
    zc, ac, _ = corrupt if corrupt is not None else capture(model, tokens_corrupt)
    handles = []

    def attn_hook(l):
        def hook(mod, args):
            z = args[0].clone()
            # coordinates h * dh .. (h + 1) * dh - 1 of z belong to head h
            out = np.flatnonzero(~np.repeat(head_keep[l], dh))
            if out.size:
                idx = torch.as_tensor(out, device=z.device)
                z[:, :, idx] = zc[l][:, :, idx]
            return (z,)

        return hook

    def mlp_hook(l):
        def hook(mod, args):
            a = args[0].clone()
            out = np.flatnonzero(~neuron_keep[l])
            if out.size:
                idx = torch.as_tensor(out, device=a.device)
                a[:, :, idx] = ac[l][:, :, idx]
            return (a,)

        return hook

    for l, blk in enumerate(model.transformer.h):
        handles.append(blk.attn.c_proj.register_forward_pre_hook(attn_hook(l)))
        handles.append(blk.mlp.c_proj.register_forward_pre_hook(mlp_hook(l)))
    try:
        with torch.no_grad():
            return model(dev(tokens, model)).logits[:, -1]
    finally:
        for h in handles:
            h.remove()


def np_logsumexp(x):
    x = np.asarray(x, dtype=np.float64)
    m = x.max()
    return m + np.log(np.exp(x - m).sum())


def np_logit_diff(logits, correct, incorrect):
    logits = np.asarray(logits, dtype=np.float64)
    return np.array(
        [
            np_logsumexp(logits[i, correct[i]]) - np_logsumexp(logits[i, incorrect[i]])
            for i in range(logits.shape[0])
        ]
    )


def np_log_softmax(logits):
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def np_kl(clean_logits, patched_logits):
    lp, lq = np_log_softmax(clean_logits), np_log_softmax(patched_logits)
    return (np.exp(lp) * (lp - lq)).sum(axis=-1)


def reference_scores(model, batch, masks, granularity):
    """What ``score_circuits`` must return, from the naive implementation."""
    with torch.no_grad():
        clean = model(dev(batch.tokens, model)).logits[:, -1].cpu().numpy()
    n = clean.shape[0]
    ld_full = np_logit_diff(clean, batch.correct, batch.incorrect)
    out = {
        "ld": np.zeros((n, len(masks))),
        "kl": np.zeros((n, len(masks))),
        "top1": np.zeros((n, len(masks)), dtype=bool),
        "margin": np.zeros((n, len(masks))),
        "ld_full": ld_full,
    }
    corrupt = capture(model, batch.tokens_corrupt)

    def patched(mask):
        hk, nk = split_mask(model, mask, granularity)
        lg = reference_logits(model, batch.tokens, batch.tokens_corrupt, hk, nk, corrupt)
        return lg.cpu().numpy()

    for c, mask in enumerate(masks):
        lg = patched(mask)
        out["ld"][:, c] = np_logit_diff(lg, batch.correct, batch.incorrect)
        out["kl"][:, c] = np_kl(clean, lg)
        out["top1"][:, c] = lg.argmax(-1) == clean.argmax(-1)
        top2 = np.sort(lg.astype(np.float64), axis=-1)[:, -2:]
        out["margin"][:, c] = top2[:, 1] - top2[:, 0]
    out["ld_empty"] = np_logit_diff(
        patched(np.zeros_like(masks[0])), batch.correct, batch.incorrect
    )
    return out


def make_circuits(units, seed=0):
    """A handful of circuits that exercise every code path: dense, sparse,
    whole layers missing, heads only, MLPs only."""
    rng = np.random.default_rng(seed)
    N, L = units.N, units.L
    layer = units.layer_of()
    is_head = units.is_head()
    masks = [
        rng.random(N) < 0.5,
        rng.random(N) < 0.08,
        (rng.random(N) < 0.6) & (layer >= L // 2),  # nothing in the first half
        (rng.random(N) < 0.6) & (layer < L // 2),  # nothing in the second half
        is_head & (rng.random(N) < 0.3),  # heads only
        ~is_head & (rng.random(N) < 0.5),  # MLP units only
        np.ones(N, dtype=bool),
        np.zeros(N, dtype=bool),
    ]
    one_out = np.ones(N, dtype=bool)
    one_out[units.mlp(L // 2, 0) : units.mlp(L // 2, 0) + units.M] = False  # one MLP removed
    masks.append(one_out)
    return np.stack(masks)


# ---------------------------------------------------------------------------
# unit index and small helpers (no GPU work)
# ---------------------------------------------------------------------------


def test_unit_index(model):
    cfg = model.config
    for gran, M, N in (("layer", 1, 156), ("neuron", 3072, 37008)):
        u = lm.UnitIndex(cfg, gran)
        assert (u.L, u.H, u.d_head, u.M, u.N, u.granularity) == (12, 12, 64, M, N, gran)
        assert u.head(0, 0) == 0 and u.head(5, 9) == 5 * 12 + 9
        assert u.mlp(0) == 144 and u.mlp(3, M - 1) == 144 + 3 * M + M - 1
        assert u.describe(u.head(11, 11)) == ("head", 11, 11)
        assert u.describe(u.mlp(7, M - 1)) == ("mlp", 7, M - 1)
        assert u.describe(N - 1) == ("mlp", 11, M - 1)
        names = u.names()
        assert len(names) == N and len(set(names)) == N
        assert names[u.head(5, 9)] == "a5.h9"
        assert names[u.mlp(3, M - 1)] == ("m3" if gran == "layer" else "m3.n3071")
        layer = u.layer_of()
        assert layer.shape == (N,) and layer.dtype.kind == "i"
        for i in (0, 13, 143, 144, N // 2, N - 1):
            assert layer[i] == u.describe(i)[1]
        assert u.is_head().sum() == 144
        m = u.mask(heads=[(9, 9), (10, 0)], mlps=[3])
        assert m.sum() == 2 + M and m[u.head(9, 9)] and m[u.mlp(3, M - 1)]
        heads, mlps = u.split(np.arange(N))
        assert heads.shape == (12, 12) and mlps.shape == (12, M)
        assert heads[5, 9] == u.head(5, 9) and mlps[3, M - 1] == u.mlp(3, M - 1)
        with pytest.raises(IndexError):
            u.head(12, 0)
        with pytest.raises(IndexError):
            u.describe(N)
    with pytest.raises(IndexError):
        lm.UnitIndex(cfg, "layer").mlp(0, 1)
    with pytest.raises(ValueError):
        lm.UnitIndex(cfg, "head")
    med = SimpleNamespace(n_layer=24, n_head=16, n_embd=1024)
    assert lm.UnitIndex(med, "layer").N == 24 * 16 + 24
    assert lm.UnitIndex(med, "neuron").N == 24 * 16 + 24 * 4096


def test_mask_from_logits_rule():
    x = np.array([-5.0, -1e-3, 0.0, 1e-3, 0.7, 30.0], dtype=np.float32)
    gate = lm.hard_concrete_gate(x)
    sig = 1.0 / (1.0 + np.exp(-x.astype(np.float64)))
    expected = np.clip(sig * (lm.HC_HIGH - lm.HC_LOW) + lm.HC_LOW, 0.0, 1.0)
    assert np.allclose(gate, expected, atol=1e-12)
    assert (lm.HC_TEMPERATURE, lm.HC_LOW, lm.HC_HIGH) == (2.0 / 3.0, -0.1, 1.1)
    m = lm.mask_from_logits(x)
    assert m.dtype == bool and m.shape == x.shape
    assert m.tolist() == [False, False, False, True, True, True]
    rng = np.random.default_rng(0)
    y = rng.normal(size=1000).astype(np.float32)
    assert np.array_equal(lm.mask_from_logits(y), y > 0)
    assert np.array_equal(lm.LMPatcher.mask_from_logits(y), y > 0)


def test_logit_diff_with_token_sets():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 50)).astype(np.float32) * 3
    correct = [[1], [2, 3, 4], [5, 6], [7], [8, 9, 10, 11]]
    incorrect = [[20, 21], [22], [23, 24, 25], [26], [27]]
    expected = np_logit_diff(logits, correct, incorrect)
    for device in ("cpu", DEVICE):
        t = torch.as_tensor(logits, device=device)
        got = lm.logit_diff(t, correct, incorrect)
        assert got.shape == (5,) and got.device.type == device
        assert np.allclose(got.cpu().numpy(), expected, atol=1e-5)
        got2 = lm.logit_diff(t, SimpleNamespace(correct=correct, incorrect=incorrect))
        assert torch.equal(got, got2)
    # singletons: the ordinary logit difference, exactly
    t = torch.as_tensor(logits)
    single = lm.logit_diff(t, [[3]] * 5, [[4]] * 5)
    assert torch.equal(single, t[:, 3] - t[:, 4])
    # differentiable with respect to the logits
    t = torch.as_tensor(logits, device=DEVICE).requires_grad_(True)
    (g,) = torch.autograd.grad(lm.logit_diff(t, correct, incorrect).sum(), t)
    g = g.cpu().numpy()
    assert np.isfinite(g).all()
    assert np.allclose(g.sum(axis=1), 0.0, atol=1e-5)  # softmax weights: +1 and -1
    assert np.allclose(g[1, [2, 3, 4]].sum(), 1.0, atol=1e-5) and np.isclose(g[1, 22], -1.0)
    with pytest.raises(ValueError):
        lm.logit_diff(torch.as_tensor(logits), [[1]] * 5, [[2]] * 4 + [[]])


def test_top_k_masks():
    scores = np.array(
        [
            [3.0, -1.0, 0.5, -4.0, 0.0, 2.0],
            [-3.0, -1.0, 0.5, -4.0, 0.0, 2.0],
        ]
    )
    # mean = [0, -1, .5, -4, 0, 2]: unit 0 has the largest mean |score| but a
    # zero mean, so it must come last (ties by index: unit 0 before unit 4)
    masks = lm.top_k_masks(scores, [0, 1, 2, 3, 4, 5, 6, 99])
    assert masks.shape == (8, 6) and masks.dtype == bool
    assert masks.sum(axis=1).tolist() == [0, 1, 2, 3, 4, 5, 6, 6]
    assert masks[1].tolist() == [False, False, False, True, False, False]
    assert masks[2].tolist() == [False, False, False, True, False, True]
    assert masks[3].tolist() == [False, True, False, True, False, True]
    assert masks[4].tolist() == [False, True, True, True, False, True]
    assert masks[5].tolist() == [True, True, True, True, False, True]
    assert all((masks[i] <= masks[i + 1]).all() for i in range(7))  # nested
    assert np.array_equal(lm.top_k_masks(scores.mean(0), [3]), masks[3:4])
    assert lm.top_k_masks(scores, 2).shape == (1, 6)
    with pytest.raises(ValueError):
        lm.top_k_masks(scores, [-1])


# ---------------------------------------------------------------------------
# 1. identity and 2. self-corruption
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("granularity", ["layer", "neuron"])
def test_identity_mask_reproduces_the_model(model, batches, patchers, granularity):
    p = patchers[granularity]
    N = p.units.N
    for b in batches:
        with torch.no_grad():
            ref = model(dev(b.tokens)).logits[:, -1]
        assert ref.shape == (b.tokens.shape[0], model.config.vocab_size)
        assert (p.run_clean(b.tokens) - ref).abs().max().item() < TOL
        p.cache_corrupt(b.tokens_corrupt)
        ones = (
            torch.ones(N, dtype=torch.bool),
            torch.ones(N),
            np.ones(N, dtype=bool),
            torch.ones(b.tokens.shape[0], N, device=DEVICE),
        )
        for mask in ones:
            out = p.run_masked(b.tokens, mask)
            assert out.shape == ref.shape
            assert (out - ref).abs().max().item() < TOL
        # the corrupted prompts really are different: the empty circuit differs
        empty = p.run_masked(b.tokens, torch.zeros(N, dtype=torch.bool))
        assert (empty - ref).abs().max().item() > 1.0


@pytest.mark.parametrize("granularity", ["layer", "neuron"])
def test_self_corruption_is_a_no_op(model, batches, patchers, granularity):
    p = patchers[granularity]
    N = p.units.N
    rng = np.random.default_rng(1)
    b = batches[1]
    B = b.tokens.shape[0]
    with torch.no_grad():
        ref = model(dev(b.tokens)).logits[:, -1]
    p.cache_corrupt(b.tokens)  # "corrupted" prompt == clean prompt
    masks = (
        torch.as_tensor(rng.random(N) < 0.5),
        torch.as_tensor(rng.random((B, N)) < 0.3),
        torch.as_tensor(rng.random(N), dtype=torch.float32),
        torch.as_tensor(rng.random((B, N)), dtype=torch.float32),
        torch.zeros(N),
    )
    for mask in masks:
        out = p.run_masked(b.tokens, mask)
        assert (out - ref).abs().max().item() < TOL


# ---------------------------------------------------------------------------
# 3. independent re-implementation
# ---------------------------------------------------------------------------


def pick_neurons(model, batch, layers):
    """One neuron per requested layer whose clean and corrupted activations
    differ a lot (so that patching it visibly changes the logits)."""
    _, a_clean, _ = capture(model, batch.tokens)
    _, a_corrupt, _ = capture(model, batch.tokens_corrupt)
    out = []
    for l in layers:
        w_out = model.transformer.h[l].mlp.c_proj.weight  # (d_mlp, n_embd)
        diff = (a_clean[l] - a_corrupt[l]).abs().amax(dim=(0, 1)) * w_out.norm(dim=1)
        out.append((l, int(diff.argmax().item())))
    return out


def test_single_units_match_naive_hooks(model, batches, patchers):
    b = batches[0]
    L, H, d_mlp = 12, 12, 3072
    with torch.no_grad():
        clean = model(dev(b.tokens)).logits[:, -1]
    cases = []  # (granularity, flat mask, head_keep, neuron_keep, label)
    for l, h in ((0, 1), (5, 5), (9, 9)):  # duplicate-token, induction, name-mover heads
        for gran in ("layer", "neuron"):
            u = patchers[gran].units
            mask = np.ones(u.N, dtype=bool)
            mask[u.head(l, h)] = False
            hk = np.ones((L, H), dtype=bool)
            hk[l, h] = False
            cases.append((gran, mask, hk, np.ones((L, d_mlp), dtype=bool), f"head {l}.{h}"))
    for l in (0, 5, 11):
        u = patchers["layer"].units
        mask = np.ones(u.N, dtype=bool)
        mask[u.mlp(l)] = False
        nk = np.ones((L, d_mlp), dtype=bool)
        nk[l] = False
        cases.append(("layer", mask, np.ones((L, H), dtype=bool), nk, f"mlp {l}"))
    for l, j in pick_neurons(model, b, (0, 5, 11)):
        u = patchers["neuron"].units
        mask = np.ones(u.N, dtype=bool)
        mask[u.mlp(l, j)] = False
        nk = np.ones((L, d_mlp), dtype=bool)
        nk[l, j] = False
        cases.append(("neuron", mask, np.ones((L, H), dtype=bool), nk, f"neuron {l}.{j}"))
    assert len(cases) == 12
    corrupt = capture(model, b.tokens_corrupt)
    for gran in ("layer", "neuron"):
        p = patchers[gran]
        p.cache_corrupt(b.tokens_corrupt)
        for case_gran, mask, hk, nk, label in cases:
            if case_gran != gran:
                continue
            ref = reference_logits(model, b.tokens, b.tokens_corrupt, hk, nk, corrupt)
            out = p.run_masked(b.tokens, torch.as_tensor(mask))
            err = (out - ref).abs().max().item()
            effect = (ref - clean).abs().max().item()
            assert err < TOL, (label, err)
            # the comparison is not vacuous: removing the unit moves the logits
            assert effect > 20 * TOL, (label, effect)
            # the float-mask path computes the same thing
            outf = p.run_masked(b.tokens, torch.as_tensor(mask, dtype=torch.float32))
            assert (outf - ref).abs().max().item() < TOL, label


@pytest.mark.parametrize("granularity", ["layer", "neuron"])
def test_score_circuits_matches_naive_hooks(model, batches, patchers, granularity):
    p = patchers[granularity]
    all_masks = make_circuits(p.units, seed=3)
    for b, masks in ((batches[0], all_masks), (batches[2], all_masks[[1, 3, 6, 7, 8]])):
        if granularity == "neuron" and b is batches[2]:
            continue
        K = masks.shape[0]
        n = b.tokens.shape[0]
        ref = reference_scores(model, b, masks, granularity)
        res = p.score_circuits(b, masks)
        assert res["ld"].shape == (n, K) and res["ld"].dtype == np.float32
        assert res["kl"].shape == (n, K) and res["kl"].dtype == np.float32
        assert res["agree"].shape == (n, K) and res["agree"].dtype == bool
        assert res["top1"].shape == (n, K) and res["top1"].dtype == bool
        assert res["ld_full"].shape == (n,) and res["ld_full"].dtype == np.float32
        assert res["ld_empty"].shape == (n,) and res["ld_empty"].dtype == np.float32
        assert np.abs(res["ld_full"] - ref["ld_full"]).max() < TOL
        assert np.abs(res["ld_empty"] - ref["ld_empty"]).max() < TOL
        assert np.abs(res["ld"] - ref["ld"]).max() < TOL
        assert np.all(np.abs(res["kl"] - ref["kl"]) < TOL + 1e-3 * ref["kl"])
        assert (res["kl"] >= 0).all()
        # arg-max agreement, except where the runner-up is within rounding
        clear = ref["margin"] > 10 * TOL
        assert np.array_equal(res["top1"][clear], ref["top1"][clear])
        sure = np.abs(ref["ld"]) > 10 * TOL
        agree = np.sign(ref["ld"]) == np.sign(ref["ld_full"])[:, None]
        assert np.array_equal(res["agree"][sure], agree[sure])
        # the full circuit, the empty circuit, and the circuit without one MLP
        full, empty, one_out = (6, 7, 8) if K == 9 else (2, 3, 4)
        assert np.abs(res["ld"][:, full] - res["ld_full"]).max() < TOL
        assert res["kl"][:, full].max() < 1e-5
        assert res["top1"][:, full].all() and res["agree"][:, full].all()
        assert np.abs(res["ld"][:, empty] - res["ld_empty"]).max() < 1e-4
        # the circuits are not all trivially alike
        assert ref["kl"][:, empty].mean() > 0.1 and ref["kl"][:, one_out].mean() > 1e-3


@pytest.mark.parametrize("granularity", ["layer", "neuron"])
def test_site_shortcuts_are_exact(model, batches, patchers, granularity):
    """In a tiled pass a site (the attention or the MLP of a layer) is
    evaluated only for the circuits that contain one of its units; the others
    get its cached corrupted output.  All three cases (everybody, a subset,
    nobody) must give what the naive hooks give."""
    p = patchers[granularity]
    U = p.units
    rng = np.random.default_rng(11)
    layer, is_head = U.layer_of(), U.is_head()
    masks = []
    for _ in range(5):  # near-full circuits: every site is used, a few units are missing
        m = U.full()
        m[rng.choice(U.n_head_units, size=6, replace=False)] = False
        if granularity == "neuron":
            m[U.n_head_units + rng.choice(U.n_mlp_units, size=2000, replace=False)] = False
        masks.append(m)
    a = U.full()  # two MLPs and two attention layers are missing entirely
    a[~is_head & np.isin(layer, (3, 4))] = False
    a[is_head & np.isin(layer, (7, 8))] = False
    b_ = U.full()  # only the first two layers
    b_[layer >= 2] = False
    c = U.full()  # MLP 3 is missing
    c[~is_head & (layer == 3)] = False
    masks = np.stack(masks + [a, b_, c])
    K = masks.shape[0]

    # white box: the plans of the passes below contain all three modes
    plan = p._plan_circuits(np.concatenate([masks, U.empty()[None]]))  # as in score_circuits
    assert plan.mode[1][0] == lm._ALL and plan.patch[1][0]  # MLP 0: all but the empty circuit
    assert plan.mode[1][3] == lm._SUBSET and plan.mode[0][7] == lm._SUBSET
    assert plan.patch[1][3] == (granularity == "neuron") and plan.patch[0][7]
    assert plan.subset[1][3][0].tolist() == [0, 1, 2, 3, 4]
    pair = p._plan_circuits(masks[[5, 6]])
    assert pair.mode[1][3] == lm._NONE and pair.mode[0][7] == lm._NONE
    assert pair.mode[1][5] == lm._SUBSET and pair.mode[0][0] == lm._ALL and not pair.patch[0][0]
    single = p._plan_circuits(masks[:1])
    assert all(mode == lm._ALL for kind in (0, 1) for mode in single.mode[kind])

    b = SimpleNamespace(
        tokens=batches[1].tokens[:4], tokens_corrupt=batches[1].tokens_corrupt[:4],
        correct=batches[1].correct[:4], incorrect=batches[1].incorrect[:4], template_index=2,
    )
    ref = reference_scores(model, b, masks, granularity)
    for chunk in (None, 2):
        res = p.score_circuits(b, masks, chunk=chunk)
        assert res["ld"].shape == (4, K)
        assert np.abs(res["ld"] - ref["ld"]).max() < TOL, chunk
        assert np.all(np.abs(res["kl"] - ref["kl"]) < TOL + 1e-3 * ref["kl"]), chunk
        assert np.abs(res["ld_empty"] - ref["ld_empty"]).max() < TOL, chunk
    # run_masked takes the same shortcuts for a single boolean circuit
    p.cache_corrupt(b.tokens_corrupt)
    for c_index in (5, 6):
        logits = p.run_masked(b.tokens, masks[c_index]).cpu().numpy()
        want = np_logit_diff(logits, b.correct, b.incorrect)
        assert np.abs(want - ref["ld"][:, c_index]).max() < TOL


# ---------------------------------------------------------------------------
# 4. per-row masks and tiling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("granularity", ["layer", "neuron"])
def test_per_row_masks_equal_row_by_row(batches, patchers, granularity):
    p = patchers[granularity]
    N = p.units.N
    rng = np.random.default_rng(4)
    b = batches[0]
    B = 3
    tokens, corrupt = b.tokens[:B], b.tokens_corrupt[:B]
    for mask in (
        torch.as_tensor(rng.random((B, N)) < 0.5),
        torch.as_tensor(rng.random((B, N)), dtype=torch.float32),
    ):
        p.cache_corrupt(corrupt)
        together = p.run_masked(tokens, mask).cpu()
        assert together.shape[0] == B
        for i in range(B):
            p.cache_corrupt(corrupt[i : i + 1])
            alone = p.run_masked(tokens[i : i + 1], mask[i]).cpu()
            assert (alone[0] - together[i]).abs().max().item() < TOL
        # rows really use different masks
        p.cache_corrupt(corrupt)
        shared = p.run_masked(tokens, mask[0]).cpu()
        assert (shared[0] - together[0]).abs().max().item() < TOL
        assert (shared[1:] - together[1:]).abs().max().item() > 20 * TOL
    with pytest.raises(ValueError):
        p.run_masked(tokens, torch.ones(B + 1, N))
    with pytest.raises(ValueError):
        p.run_masked(tokens, torch.ones(N + 1))
    with pytest.raises(RuntimeError):  # cache belongs to other rows
        p.run_masked(b.tokens[: B + 1], torch.ones(N))


@pytest.mark.parametrize("granularity", ["layer", "neuron"])
def test_score_circuits_equals_single_circuit_calls(batches, patchers, granularity):
    p = patchers[granularity]
    masks = make_circuits(p.units, seed=5)
    K = masks.shape[0]
    b = batches[1]
    res = p.score_circuits(b, masks)
    for c in (0, 4, 8):
        one = p.score_circuits(b, masks[c])
        assert one["ld"].shape == (b.tokens.shape[0], 1)
        assert np.abs(one["ld"][:, 0] - res["ld"][:, c]).max() < TOL
        assert np.abs(one["kl"][:, 0] - res["kl"][:, c]).max() < TOL
        assert np.abs(one["ld_full"] - res["ld_full"]).max() < TOL
        assert np.abs(one["ld_empty"] - res["ld_empty"]).max() < TOL
    # explicit chunk sizes and a tiny memory budget give the same numbers
    for chunk in (2, K + 5):
        alt = p.score_circuits(b, masks, chunk=chunk)
        assert np.abs(alt["ld"] - res["ld"]).max() < TOL
        assert np.abs(alt["kl"] - res["kl"]).max() < TOL
        assert np.abs(alt["ld_empty"] - res["ld_empty"]).max() < TOL
    old = p.forward_positions
    try:
        p.forward_positions = 5 * b.tokens.shape[1]  # at most 5 rows per pass
        alt = p.score_circuits(b, masks[:4])
    finally:
        p.forward_positions = old
    assert np.abs(alt["ld"] - res["ld"][:, :4]).max() < TOL
    assert np.abs(alt["kl"] - res["kl"][:, :4]).max() < TOL
    assert np.mean(alt["top1"] != res["top1"][:, :4]) < 0.05
    assert np.abs(alt["ld_full"] - res["ld_full"]).max() < TOL
    with pytest.raises(ValueError):
        p.score_circuits(b, masks[:, :-1])
    with pytest.raises(ValueError):
        p.score_circuits(b, masks.astype(np.float32) * 0.5)


def test_score_circuits_with_token_sets(model, batches, patchers):
    """Multi-token answer sets go through the logsumexp branch."""
    b = batches[0]
    rng = np.random.default_rng(6)
    n = b.tokens.shape[0]
    correct = [
        list(c) + rng.integers(1000, 2000, size=i % 3).tolist() for i, c in enumerate(b.correct)
    ]
    incorrect = [
        list(c) + rng.integers(3000, 4000, size=(i + 1) % 4).tolist()
        for i, c in enumerate(b.incorrect)
    ]
    sets = {  # a dict works as a batch, too
        "tokens": b.tokens,
        "tokens_corrupt": b.tokens_corrupt,
        "correct": correct,
        "incorrect": incorrect,
        "template_index": 7,
    }
    p = patchers["layer"]
    masks = make_circuits(p.units, seed=7)[:3]
    res = p.score_circuits(sets, masks)
    p.cache_corrupt(b.tokens_corrupt)
    for c in range(3):
        logits = p.run_masked(b.tokens, torch.as_tensor(masks[c])).cpu().numpy()
        assert np.abs(res["ld"][:, c] - np_logit_diff(logits, correct, incorrect)).max() < TOL
    clean = p.run_clean(b.tokens)
    want = np_logit_diff(clean.cpu().numpy(), correct, incorrect)
    assert np.abs(res["ld_full"] - want).max() < TOL
    got = lm.logit_diff(clean, correct, incorrect).cpu().numpy()
    assert np.abs(got - res["ld_full"]).max() < 1e-4
    assert res["ld"].shape == (n, 3)


# ---------------------------------------------------------------------------
# 5. attribution patching against finite differences
# ---------------------------------------------------------------------------


def perturbed_ld(model, batch, i, site, layer, sl, diff, t):
    """LD of prompt ``i`` when ``t * diff`` is added to the coordinates ``sl``
    of one site (``"z"`` or ``"mlp"``) of one layer, at all positions."""
    blk = model.transformer.h[layer]
    mod = blk.attn.c_proj if site == "z" else blk.mlp.c_proj

    def hook(m, args):
        x = args[0].clone()
        x[:, :, sl] += t * diff[:, :, sl]
        return (x,)

    handle = mod.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            logits = model(dev(batch.tokens[i : i + 1], model)).logits[:, -1].cpu().numpy()
    finally:
        handle.remove()
    return np_logit_diff(logits, [batch.correct[i]], [batch.incorrect[i]])[0]


def test_atp_matches_finite_differences(model, batches, patchers):
    b = batches[0]
    i = 3  # the prompt that is checked
    rng = np.random.default_rng(8)
    H, dh, L = 12, 64, 12
    atp = {g: patchers[g].attribution(b, "atp") for g in ("layer", "neuron")}
    for g in ("layer", "neuron"):
        assert atp[g].shape == (b.tokens.shape[0], patchers[g].units.N)
        assert atp[g].dtype == np.float32 and np.isfinite(atp[g]).all()
    ul, un = patchers["layer"].units, patchers["neuron"].units
    # heads are the same units at both granularities; an MLP layer is the sum of its neurons
    assert np.allclose(atp["layer"][:, :144], atp["neuron"][:, :144], atol=1e-4)
    by_layer = atp["neuron"][:, 144:].reshape(-1, L, 3072).sum(axis=2)
    assert np.allclose(by_layer, atp["layer"][:, 144:], rtol=1e-3, atol=2e-3)

    one = SimpleNamespace(tokens=b.tokens[i : i + 1], tokens_corrupt=b.tokens_corrupt[i : i + 1])
    z_clean, a_clean, _ = capture(model, one.tokens)
    z_corrupt, a_corrupt, _ = capture(model, one.tokens_corrupt)

    units = []  # (label, score, site, layer, slice)
    for l, h in zip(rng.integers(0, L, size=4), rng.integers(0, H, size=4)):
        units.append((f"a{l}.h{h}", atp["layer"][i, ul.head(l, h)], "z", int(l),
                      slice(h * dh, (h + 1) * dh)))
    for l in rng.choice(L, size=4, replace=False):
        units.append((f"m{l}", atp["layer"][i, ul.mlp(l)], "mlp", int(l), slice(None)))
    # neurons: random among the 100 neurons with the largest |score| on this prompt
    top = np.argsort(-np.abs(atp["neuron"][i, 144:]))[:100]
    for r in rng.choice(top, size=4, replace=False):
        l, j = divmod(int(r), 3072)
        assert un.describe(144 + int(r)) == ("mlp", l, j)
        units.append((f"m{l}.n{j}", atp["neuron"][i, 144 + int(r)], "mlp", l, slice(j, j + 1)))
    assert len(units) == 12

    def central(site, layer, sl, step):
        if site == "z":
            diff = z_corrupt[layer] - z_clean[layer]
        else:
            diff = a_corrupt[layer] - a_clean[layer]
        up = perturbed_ld(model, b, i, site, layer, sl, diff, +step)
        down = perturbed_ld(model, b, i, site, layer, sl, diff, -step)
        return (up - down) / (2 * step)

    n_relative = 0
    for label, score, site, layer, sl in units:
        fd = central(site, layer, sl, 0.02)
        if abs(score) >= 0.05:  # not negligible at this step: float32 noise of the
            n_relative += 1  # difference quotient is about 1e-4 / 0.04
            assert abs(score - fd) < 0.1 * abs(fd), (label, score, fd)
        else:
            assert abs(score - fd) < 0.01, (label, score, fd)
            if label.count(".n") and abs(score) >= 2e-3:
                # single neurons have tiny scores; a wider step resolves them
                fd = central(site, layer, sl, 0.25)
                n_relative += 1
                assert abs(score - fd) < 0.1 * abs(fd), (label, score, fd)
    assert n_relative >= 6, n_relative


def test_mask_gradient_is_minus_the_attribution(batches, patchers):
    """With ``activation = m * clean + (1 - m) * corrupt`` the derivative of LD
    with respect to ``m_u`` at ``m = 1`` is ``-atp_u``: the differentiable mask
    path (used by ``learn_mask``) and the attribution path must agree."""
    src = batches[1]
    b = SimpleNamespace(
        tokens=src.tokens[:4], tokens_corrupt=src.tokens_corrupt[:4], correct=src.correct[:4],
        incorrect=src.incorrect[:4], template_index=2,
    )
    for gran in ("layer", "neuron"):
        p = patchers[gran]
        atp = p.attribution(b, "atp")
        mask = torch.ones(4, p.units.N, device=DEVICE, requires_grad=True)
        p.cache_corrupt(b.tokens_corrupt)
        logits = p.run_masked(b.tokens, mask, grad=True)
        ld = lm.logit_diff(logits, b.correct, b.incorrect)
        (grad,) = torch.autograd.grad(ld.sum(), mask)
        assert grad.shape == mask.shape
        assert np.abs(grad.cpu().numpy() + atp).max() < 1e-3 * np.abs(atp).max()
        # without grad=True nothing is tracked
        assert not p.run_masked(b.tokens, mask).requires_grad


def test_tiny_random_model_in_double_precision_on_cpu():
    """All sizes come from the config.  A small random GPT-2 with an unusual
    MLP width, in float64 on the CPU, allows exact checks that float32 on the
    GPU does not: attribution against finite differences for *every* unit, and
    complete ACDC sweeps against the textbook loop."""
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    cfg = GPT2Config(
        vocab_size=61, n_positions=12, n_embd=24, n_layer=3, n_head=3, n_inner=40,
        initializer_range=0.4,
    )
    tiny = GPT2LMHeadModel(cfg).double().eval()
    for w in tiny.parameters():
        w.requires_grad_(False)
    rng = np.random.default_rng(0)
    n, T = 6, 7
    b = SimpleNamespace(
        tokens=rng.integers(0, 61, size=(n, T)),
        tokens_corrupt=rng.integers(0, 61, size=(n, T)),
        correct=[[int(t)] for t in rng.integers(0, 30, size=n)],
        incorrect=[[int(t), int(t) + 1] for t in rng.integers(30, 60, size=n)],
        template_index=3,
    )
    with torch.no_grad():
        ref = tiny(torch.as_tensor(b.tokens)).logits[:, -1]
    for gran, N in (("layer", 3 * 3 + 3), ("neuron", 3 * 3 + 3 * 40)):
        with lm.LMPatcher(tiny, gran) as p:
            U = p.units
            assert (U.L, U.H, U.d_head, U.d_mlp, U.N) == (3, 3, 8, 40, N)
            assert p.device.type == "cpu" and p.dtype == torch.float64
            assert (p.run_clean(b.tokens) - ref).abs().max().item() < 1e-10
            # random circuits against the naive hooks, to double precision
            masks = np.concatenate([rng.random((6, N)) < 0.5, U.full()[None], U.empty()[None]])
            want = reference_scores(tiny, b, masks, gran)
            res = p.score_circuits(b, masks, chunk=3)
            assert np.abs(res["ld"] - want["ld"]).max() < 1e-5  # stored as float32
            assert np.abs(res["kl"] - want["kl"]).max() < 1e-5
            assert np.abs(res["ld_full"] - want["ld_full"]).max() < 1e-5
            assert np.abs(res["ld_empty"] - want["ld_empty"]).max() < 1e-5
            assert np.abs(want["ld"][:, :6] - want["ld_full"][:, None]).min() > 1e-3  # not vacuous
            # attribution of every unit of one prompt against central differences
            atp = p.attribution(b, "atp").astype(np.float64)
            assert np.abs(p.attribution(b, "ig", steps=1) - atp).max() < 1e-6
            i = 2
            z_clean, a_clean, _ = capture(tiny, b.tokens[i : i + 1])
            z_corrupt, a_corrupt, _ = capture(tiny, b.tokens_corrupt[i : i + 1])
            step = 1e-4
            for u in range(N):
                kind, l, j = U.describe(u)
                if kind == "head":
                    site, diff, sl = "z", z_corrupt[l] - z_clean[l], slice(j * 8, (j + 1) * 8)
                else:
                    site, diff = "mlp", a_corrupt[l] - a_clean[l]
                    sl = slice(None) if gran == "layer" else slice(j, j + 1)
                up = perturbed_ld(tiny, b, i, site, l, sl, diff, +step)
                down = perturbed_ld(tiny, b, i, site, l, sl, diff, -step)
                fd = (up - down) / (2 * step)
                assert abs(atp[i, u] - fd) < 1e-5 * max(1.0, abs(fd)), (gran, u, atp[i, u], fd)
            assert np.abs(atp[i]).max() > 1e-3
            # the mask learner runs and is reproducible
            first = p.learn_mask(b, lam=0.5, steps=5, batch_size=3, seed=4)
            assert np.array_equal(first, p.learn_mask(b, lam=0.5, steps=5, batch_size=3, seed=4))
            assert first.shape == (N,) and np.abs(first - 3.0).max() > 0.1
            if gran == "neuron":
                continue
            # complete ACDC sweeps, both orders, against the textbook loop
            assert p.acdc_sweep(b, tau=0.0).all()
            assert not p.acdc_sweep(b, tau=1e9).any()
            for order in ("reverse", "forward"):
                kls = [mean_kl(p, b, m) for m in (U.full(), U.empty())]
                tau = 0.05 * kls[1]
                keep = U.full()
                current = kls[0]
                for u in p.acdc_order(order):
                    keep[u] = False
                    new = mean_kl(p, b, keep)
                    if new - current < tau:
                        current = new
                    else:
                        keep[u] = True
                got = p.acdc_sweep(b, tau=tau, order=order)
                assert np.array_equal(got, keep), order
                assert 0 < got.sum() < N


# ---------------------------------------------------------------------------
# 6. integrated gradients
# ---------------------------------------------------------------------------


def reference_ig(model, batch, steps):
    """Naive IG attribution of every head, shape (n, L, H), and of every MLP
    neuron, shape (n, L, d_mlp): (corrupt - clean) activation times the
    gradient of LD averaged over input-embedding interpolations."""
    cfg = model.config
    L, H, dh = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head
    tokens, corrupt = dev(batch.tokens), dev(batch.tokens_corrupt)
    n = tokens.shape[0]
    z_clean, a_clean, _ = capture(model, batch.tokens)
    z_corrupt, a_corrupt, _ = capture(model, batch.tokens_corrupt)
    cor = torch.as_tensor([c[0] for c in batch.correct], device=DEVICE)
    inc = torch.as_tensor([c[0] for c in batch.incorrect], device=DEVICE)
    wte = model.transformer.wte
    e_clean, e_corrupt = wte(tokens).detach(), wte(corrupt).detach()
    gz = [torch.zeros_like(z_clean[l]) for l in range(L)]
    ga = [torch.zeros_like(a_clean[l]) for l in range(L)]
    for k in range(steps):
        alpha = k / steps
        emb = ((1 - alpha) * e_clean + alpha * e_corrupt).requires_grad_(True)
        zs, acts, handles = {}, {}, []
        for l, blk in enumerate(model.transformer.h):
            handles.append(blk.attn.c_proj.register_forward_pre_hook(
                lambda mod, args, l=l: zs.__setitem__(l, args[0])))
            handles.append(blk.mlp.c_proj.register_forward_pre_hook(
                lambda mod, args, l=l: acts.__setitem__(l, args[0])))
        try:
            logits = model(inputs_embeds=emb).logits[:, -1]
        finally:
            for h in handles:
                h.remove()
        rows = torch.arange(n, device=DEVICE)
        ld = logits[rows, cor] - logits[rows, inc]
        nodes = [zs[l] for l in range(L)] + [acts[l] for l in range(L)]
        grads = torch.autograd.grad(ld.sum(), nodes)
        for l in range(L):
            gz[l] += grads[l] / steps
            ga[l] += grads[L + l] / steps
    heads = torch.stack(
        [
            ((z_corrupt[l] - z_clean[l]) * gz[l]).view(n, -1, H, dh).sum(dim=(1, 3))
            for l in range(L)
        ],
        dim=1,
    )
    neurons = torch.stack(
        [((a_corrupt[l] - a_clean[l]) * ga[l]).sum(dim=1) for l in range(L)], dim=1
    )
    return heads.cpu().numpy(), neurons.cpu().numpy()


def test_integrated_gradients(model, batches, patchers):
    b = SimpleNamespace(
        tokens=batches[2].tokens[:4], tokens_corrupt=batches[2].tokens_corrupt[:4],
        correct=batches[2].correct[:4], incorrect=batches[2].incorrect[:4], template_index=5,
    )
    n = 4
    ref = {steps: reference_ig(model, b, steps) for steps in (1, 5)}
    for gran in ("layer", "neuron"):
        p = patchers[gran]
        N = p.units.N
        atp = p.attribution(b, "atp")
        ig1 = p.attribution(b, "ig", steps=1)
        ig5 = p.attribution(b, "ig", steps=5)
        scale = np.abs(atp).max()
        assert np.abs(ig1 - atp).max() < 1e-4 * scale  # steps=1 is attribution patching
        assert ig5.shape == (n, N) and ig5.dtype == np.float32 and np.isfinite(ig5).all()
        if gran == "layer":  # the default is five steps
            assert np.abs(p.attribution(b, "ig") - ig5).max() < 1e-4 * scale
        assert np.abs(ig5 - atp).max() > 1e-2 * scale  # and differs from one step
        for steps, got in ((1, atp), (5, ig5)):
            heads, neurons = ref[steps]
            got_heads = got[:, :144].reshape(n, 12, 12)
            assert np.abs(got_heads - heads).max() < 2e-3 * max(1.0, np.abs(heads).max())
            if gran == "layer":
                want = neurons.sum(axis=2)
                assert np.abs(got[:, 144:] - want).max() < 2e-3 * max(1.0, np.abs(want).max())
            else:
                got_neurons = got[:, 144:].reshape(n, 12, 3072)
                assert np.abs(got_neurons - neurons).max() < 2e-3 * max(1.0, np.abs(neurons).max())
        with pytest.raises(ValueError):
            p.attribution(b, "shap")
        with pytest.raises(ValueError):
            p.attribution(b, "ig", steps=0)


def test_attribution_scores_and_top_k(batches, patchers):
    p = patchers["layer"]
    n = sum(b.tokens.shape[0] for b in batches)
    scores = lm.attribution_scores(p, batches, "atp", batch_size=5)
    assert scores.shape == (n, p.units.N) and scores.dtype == np.float32
    first = p.attribution(batches[0], "atp")
    assert np.abs(scores[: first.shape[0]] - first).max() < 1e-3 * np.abs(first).max()
    last = p.attribution(batches[-1], "atp")
    assert np.abs(scores[-last.shape[0] :] - last).max() < 1e-3 * np.abs(last).max()
    masks = lm.top_k_masks(scores, [5, 20, 156])
    assert masks.shape == (3, 156) and masks.sum(axis=1).tolist() == [5, 20, 156]
    order = np.argsort(-np.abs(scores.astype(np.float64).mean(axis=0)), kind="stable")
    assert set(np.flatnonzero(masks[0])) == set(order[:5])
    # the name-mover head 9.9 of the IOI circuit is among the top attributions
    assert masks[1][p.units.head(9, 9)]


# ---------------------------------------------------------------------------
# 7. mask learning
# ---------------------------------------------------------------------------


def test_learn_mask(batches, patchers):
    p = patchers["layer"]
    N = p.units.N
    # no penalty, a few steps: (almost) every unit stays on
    history = []
    free = p.learn_mask(batches, lam=0.0, steps=3, batch_size=8, seed=0, history=history)
    assert free.shape == (N,) and free.dtype == np.float32 and np.isfinite(free).all()
    assert lm.mask_from_logits(free).sum() >= 0.97 * N
    assert len(history) == 3 and all(np.isfinite(h["loss"]) and h["kl"] > -1e-4 for h in history)
    assert all(0.0 <= h["kept"] <= 1.0 for h in history)
    # zero steps return the initial logits
    init = p.learn_mask(batches, lam=1.0, steps=0, init_logit=1.5)
    assert init.shape == (N,) and np.allclose(init, 1.5)
    # a large penalty switches most units off (a larger step size than the
    # default keeps the test short)
    kwargs = dict(lam=50.0, steps=8, lr=0.6, batch_size=8)
    strong = p.learn_mask(batches, seed=0, **kwargs)
    kept = lm.mask_from_logits(strong).sum()
    assert kept <= 0.4 * N, kept
    # deterministic for a fixed seed, different for another seed
    again = p.learn_mask(batches, seed=0, **kwargs)
    assert np.allclose(again, strong, atol=1e-5)
    other = p.learn_mask(batches, lam=0.0, steps=3, batch_size=8, seed=1)
    assert np.abs(other - free).max() > 1e-3
    # recomputing the reference runs for every mini-batch (no retained
    # activations) gives the same optimisation path
    budget, p.retain_bytes = p.retain_bytes, 0
    try:
        recomputed = p.learn_mask(batches, lam=0.0, steps=3, batch_size=8, seed=0)
    finally:
        p.retain_bytes = budget
    assert np.abs(recomputed - free).max() < 1e-2


def test_learn_mask_neuron_granularity(batches, patchers):
    p = patchers["neuron"]
    # a penalty that dominates the KL gradient of (almost) every single neuron
    logits = p.learn_mask(batches[:1], lam=1e4, steps=3, lr=0.5, batch_size=4, seed=0)
    assert logits.shape == (p.units.N,) and np.isfinite(logits).all()
    assert logits.max() <= 3.0 + 1.6 and logits.min() >= 3.0 - 1.6  # about lr per Adam step
    assert (logits < 2.0).mean() > 0.9  # the penalty pushes the logits down
    free = p.learn_mask(batches[:1], lam=0.0, steps=3, lr=0.5, batch_size=4, seed=0)
    assert (free < 2.0).mean() < 0.6  # without it they are not pushed down together
    assert lm.mask_from_logits(free).all() and lm.mask_from_logits(logits).all()


# ---------------------------------------------------------------------------
# 8. ACDC
# ---------------------------------------------------------------------------


def mean_kl(patcher, data, mask):
    res = lm.evaluate_circuits(patcher, data, mask[None, :])
    return float(res["kl"].astype(np.float64).mean())


def test_acdc_sweep(batches, patchers):
    p = patchers["layer"]
    U = p.units
    data = [
        SimpleNamespace(
            tokens=b.tokens[:4], tokens_corrupt=b.tokens_corrupt[:4], correct=b.correct[:4],
            incorrect=b.incorrect[:4], template_index=b.template_index,
        )
        for b in batches[:2]
    ]
    order = p.acdc_order("reverse")
    assert sorted(order.tolist()) == list(range(U.N))
    assert order[0] == U.mlp(11) and order[1] == U.head(11, 11) and order[-1] == U.head(0, 0)
    assert np.all(np.diff(U.layer_of()[order]) <= 0)  # last layer first
    assert np.array_equal(p.acdc_order("forward"), order[::-1])

    # tau = 0: a unit is removed only if that does not increase the KL at all
    small = SimpleNamespace(
        tokens=batches[0].tokens[:3], tokens_corrupt=batches[0].tokens_corrupt[:3],
        correct=batches[0].correct[:3], incorrect=batches[0].incorrect[:3], template_index=0,
    )
    # (every other unit of the sweep order, in all layers, to bound the test time)
    visited = order[::2]
    keep0 = p.acdc_sweep(small, tau=0.0, order=visited)
    assert keep0.shape == (U.N,) and keep0.dtype == bool
    assert keep0[visited].sum() >= 0.95 * visited.size
    assert mean_kl(p, small, keep0) < 1e-5
    # a huge threshold removes everything
    keep_inf = p.acdc_sweep(small, tau=1e9)
    assert keep_inf.shape == (U.N,) and keep_inf.dtype == bool and not keep_inf.any()

    # the sweep over a short custom order equals the textbook loop computed
    # with score_circuits (no shortcuts), on two batches of different length
    sub = np.array([U.mlp(11), U.head(10, 7), U.head(9, 9), U.mlp(5), U.head(5, 5), U.head(3, 0),
                    U.head(0, 5)])
    tau = 0.02
    trace = []
    got = p.acdc_sweep(data, tau=tau, order=sub, trace=trace)
    keep = np.ones(U.N, dtype=bool)
    current = mean_kl(p, data, keep)
    decisions = []
    for u in sub:
        keep[u] = False
        new = mean_kl(p, data, keep)
        decisions.append(new - current)
        if new - current < tau:
            current = new
        else:
            keep[u] = True
    assert min(abs(d - tau) for d in decisions) > 1e-4  # no decision is a coin flip
    assert np.array_equal(got, keep)
    assert [t["unit"] for t in trace] == sub.tolist()
    assert [t["removed"] for t in trace] == [not keep[u] for u in sub]
    assert np.allclose([t["increase"] for t in trace], decisions, atol=1e-4)
    assert 0 < (~got).sum() < len(sub)  # some removed, some kept
    assert got[np.setdiff1d(np.arange(U.N), sub)].all()  # units outside the order are untouched
    # without retained activations (everything recomputed per evaluation): same result
    budget, p.retain_bytes = p.retain_bytes, 0
    try:
        short = p.acdc_sweep(data, tau=tau, order=sub[:4])
    finally:
        p.retain_bytes = budget
    assert np.array_equal(short[sub[:4]], keep[sub[:4]])
    assert short.sum() == U.N - (~keep[sub[:4]]).sum()
    with pytest.raises(ValueError):
        patchers["neuron"].acdc_sweep(data, tau=0.1)
    with pytest.raises(ValueError):
        p.acdc_sweep(data, tau=0.1, order="sideways")


# ---------------------------------------------------------------------------
# 9. evaluate_circuits and faithfulness_summary
# ---------------------------------------------------------------------------


def test_evaluate_circuits_and_summary(batches, patchers):
    p = patchers["layer"]
    U = p.units
    rng = np.random.default_rng(9)
    ioi_heads = [(9, 9), (9, 6), (10, 0), (10, 7), (11, 10), (7, 3), (7, 9), (8, 6), (8, 10),
                 (5, 5), (6, 9), (0, 1), (3, 0), (2, 2), (4, 11)]
    masks = np.stack([
        U.full(),
        U.empty(),
        U.mask(heads=ioi_heads, mlps=range(12)),
        rng.random(U.N) < 0.5,
    ])
    n = sum(b.tokens.shape[0] for b in batches)
    res = lm.evaluate_circuits(p, batches, masks, batch_size=5)
    for key in ("ld", "agree", "top1", "kl"):
        assert res[key].shape == (n, 4), key
    for key in ("ld_full", "ld_empty", "template_index"):
        assert res[key].shape == (n,), key
    assert res["template_index"].dtype.kind == "i"
    expected_tid = np.concatenate([np.full(b.tokens.shape[0], b.template_index) for b in batches])
    assert np.array_equal(res["template_index"], expected_tid)
    # concatenation in order: the rows of the second batch
    n0 = batches[0].tokens.shape[0]
    n1 = batches[1].tokens.shape[0]
    direct = p.score_circuits(batches[1], masks)
    for key in ("ld", "kl", "ld_full", "ld_empty"):
        assert np.abs(res[key][n0 : n0 + n1] - direct[key]).max() < TOL, key
    one = lm.evaluate_circuits(p, batches[0], masks[2])  # a single batch, a single mask
    assert one["ld"].shape == (n0, 1)

    s = lm.faithfulness_summary(res)
    assert set(s) == {"nld", "agree", "top1", "kl"}
    for key in s:
        assert s[key].shape == (4,), key
    assert abs(s["nld"][0] - 1.0) < 1e-4 and abs(s["kl"][0]) < 1e-5
    assert s["agree"][0] == 1.0 and s["top1"][0] == 1.0
    assert abs(s["nld"][1]) < 1e-4 and s["kl"][1] > 0.5
    full, empty = res["ld_full"].mean(), res["ld_empty"].mean()
    assert full > 2.0 and full - empty > 1.0  # GPT-2 solves IOI; corruption removes it
    assert np.allclose(s["nld"], (res["ld"].mean(0) - empty) / (full - empty), atol=1e-5)
    assert np.allclose(s["kl"], res["kl"].mean(0)) and np.allclose(s["top1"], res["top1"].mean(0))
    assert ((0 <= s["agree"]) & (s["agree"] <= 1)).all()
    # heads of the published IOI circuit plus all MLPs recover far more of the
    # logit difference than a random half of all units
    assert s["nld"][2] > s["nld"][3] + 0.2


# ---------------------------------------------------------------------------
# the model is left alone
# ---------------------------------------------------------------------------


def n_hooks(model):
    return sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
        for m in model.modules()
    )


def test_model_is_untouched_and_close_disables(model, batches, patchers):
    b = batches[0]
    assert n_hooks(model) == 0  # the two open patchers registered nothing
    state = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        ref = model(dev(b.tokens)).logits
    with lm.LMPatcher(model, "neuron") as p:
        assert n_hooks(model) == 0
        p.cache_corrupt(b.tokens_corrupt)
        p.run_masked(b.tokens, torch.zeros(p.units.N, dtype=torch.bool))
        p.run_masked(b.tokens, torch.rand(p.units.N), grad=True)
        p.score_circuits(b, np.zeros((2, p.units.N), dtype=bool))
        p.attribution(b, "ig", steps=2)
        p.learn_mask(b, lam=1.0, steps=2, batch_size=4)
        with pytest.raises(RuntimeError):  # score_circuits / learn_mask dropped the cache
            p.run_masked(b.tokens, torch.ones(p.units.N))
    with lm.LMPatcher(model, "layer") as q:
        q.acdc_sweep(b, tau=1e9, order=np.arange(5))
    # nothing changed: same outputs, same weights, still frozen and in eval mode
    with torch.no_grad():
        assert (model(dev(b.tokens)).logits - ref).abs().max().item() < 1e-5
    assert n_hooks(model) == 0 and not model.training
    assert all(not w.requires_grad and w.grad is None for w in model.parameters())
    for name, value in model.state_dict().items():
        assert torch.equal(value, state[name]), name
    # a closed patcher refuses to work; closing twice is fine
    for closed in (p, q):
        with pytest.raises(RuntimeError):
            closed.run_clean(b.tokens)
        with pytest.raises(RuntimeError):
            closed.score_circuits(b, np.ones((1, closed.units.N), dtype=bool))
        closed.close()
    # the patchers of the fixture are unaffected by all of this
    assert (patchers["layer"].run_clean(b.tokens) - ref[:, -1]).abs().max().item() < TOL


def test_unsupported_model_is_rejected(model):
    """The constructor checks that its own forward pass reproduces the model."""
    blk = model.transformer.h[3]
    original = blk.attn.c_proj.bias.data.clone()

    class Wrapped(torch.nn.Module):  # a model whose block 3 does something extra
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.config = inner.config
            self.transformer = inner.transformer
            self.lm_head = inner.lm_head

        def forward(self, tokens):
            out = self.inner(tokens)
            out.logits = out.logits + 1.0
            return out

    wrapped = Wrapped(model).eval()
    with pytest.raises(RuntimeError, match="does not reproduce"):
        lm.LMPatcher(wrapped, "layer")
    assert torch.equal(blk.attn.c_proj.bias.data, original)


def test_load_model_contract(gpt2):
    model, tokenizer = gpt2
    assert not model.training
    assert all(not q.requires_grad for q in model.parameters())
    assert all(q.dtype == torch.float32 for q in model.parameters())
    assert next(model.parameters()).device.type == DEVICE
    assert tokenizer.encode(" Mary") == [5335]
    model.train()
    try:
        with pytest.raises(ValueError):
            lm.LMPatcher(model, "layer")
    finally:
        model.eval()


# ---------------------------------------------------------------------------
# 10. GPT-2 medium smoke test
# ---------------------------------------------------------------------------


def test_gpt2_medium_identity():
    model, tokenizer = lm.load_model("openai-community/gpt2-medium", DEVICE)
    try:
        b = ioi_batches(tokenizer, 4, (0,), seed=1)[0]
        with torch.no_grad():
            ref = model(dev(b.tokens)).logits[:, -1]
        for gran, N in (("layer", 24 * 16 + 24), ("neuron", 24 * 16 + 24 * 4096)):
            with lm.LMPatcher(model, gran) as p:
                u = p.units
                assert (u.L, u.H, u.d_head, u.N) == (24, 16, 64, N)
                p.cache_corrupt(b.tokens_corrupt)
                out = p.run_masked(b.tokens, torch.ones(N))
                assert out.shape == ref.shape and (out - ref).abs().max().item() < TOL
                if gran == "neuron":
                    continue
                assert (p.run_clean(b.tokens) - ref).abs().max().item() < TOL
                out = p.run_masked(b.tokens, torch.ones(N, dtype=torch.bool))
                assert (out - ref).abs().max().item() < TOL
                empty = p.run_masked(b.tokens, torch.zeros(N, dtype=torch.bool))
                assert (empty - ref).abs().max().item() > 1.0
    finally:
        del model
        torch.mps.empty_cache()

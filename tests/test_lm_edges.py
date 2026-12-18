"""Tests of the edge-level patching engine (``psf.lm_edges``).

Two groups of tests:

* **GPT-2 on the Apple GPU** (``test_01`` .. ``test_10``, the numbered checks of
  the project brief): cached GPT-2 small / medium in float32 on MPS, real
  prompts.  Prompts come from ``psf.lmtasks`` if its task files are usable and
  otherwise from ``psf.ioi`` through a small adapter.
* **A tiny random GPT-2 on the CPU in float64** (``test_tiny_*``): the same
  properties to machine precision, plus comparisons with a deliberately naive
  reference implementation of edge patching that is written directly from the
  definition (one residual-stream input per destination, the HuggingFace
  modules for everything else) and shares no code with ``psf.lm_edges``.
"""

from __future__ import annotations

import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf import lm_edges as le  # noqa: E402

HAS_MPS = torch.backends.mps.is_available()
gpu = pytest.mark.skipif(not HAS_MPS, reason="needs the MPS device and the cached GPT-2")
DEVICE = "mps"
TOL = 2e-3  # tolerance on logits (float32, GPT-2 logits are of order 100)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def ioi_adapter(tokenizer, n_per_template, template_ids, seed=0):
    """``psf.ioi`` groups -> batch objects of the data interface.  The
    corrupted prompt is the "ABC" prompt (three unrelated names)."""
    from psf.ioi import IOI_TEMPLATES, build_ioi_dataset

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


def task_batches(tokenizer, name, template_ids, n_per_template, seed=0):
    """Batches of task ``name`` from ``psf.lmtasks``; ``None`` if the module or
    its task files are not usable."""
    try:
        from psf.lmtasks import load_task

        task = load_task(name)
        ids = [task.template_ids()[i] for i in template_ids]
        return task.sample(tokenizer, ids, n_per_template, np.random.default_rng(seed))
    except Exception:  # noqa: BLE001 - any failure means "not usable yet"
        return None


def real_batches(tokenizer, n_per_template, template_ids=(0, 1), seed=0):
    """IOI prompts: from ``psf.lmtasks`` if usable, else from ``psf.ioi``."""
    out = task_batches(tokenizer, "ioi", template_ids, n_per_template, seed)
    if out is None:
        out = ioi_adapter(tokenizer, n_per_template, template_ids, seed)
    return out


def take(batch, idx):
    """Rows ``idx`` (a slice) of a batch, as a new batch object."""
    return SimpleNamespace(
        tokens=np.asarray(batch.tokens)[idx],
        tokens_corrupt=np.asarray(batch.tokens_corrupt)[idx],
        correct=list(batch.correct[idx]),
        incorrect=list(batch.incorrect[idx]),
        template_index=batch.template_index,
    )


def load_gpt2(name):
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained(name, local_files_only=True)
    model = GPT2LMHeadModel.from_pretrained(name, local_files_only=True)
    model = model.to(device=torch.device(DEVICE), dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


@pytest.fixture(scope="module")
def gpt2():
    return load_gpt2("gpt2")


@pytest.fixture(scope="module")
def model(gpt2):
    return gpt2[0]


@pytest.fixture(scope="module")
def patcher(model):
    p = le.EdgePatcher(model)
    yield p
    p.close()


@pytest.fixture(scope="module")
def batches(gpt2):
    """Two IOI templates with 8 prompts each, plus (if ``psf.lmtasks`` is
    usable) one greater-than template, whose answer sets have many tokens."""
    out = real_batches(gpt2[1], 8)
    gt = task_batches(gpt2[1], "greater_than", (0,), 8, seed=1)
    if gt is not None:
        out = out + gt
    return out


def dev(x):
    return torch.as_tensor(np.asarray(x), device=DEVICE)


def model_logits(model, tokens):
    """``model(tokens).logits[:, -1]``: the ordinary HuggingFace forward."""
    with torch.no_grad():
        return model(dev(tokens)).logits[:, -1]


def logit_diff(logits, batch):
    """LD by an explicit loop over prompts (float64 numpy)."""
    x = logits.detach().cpu().double()
    out = []
    for i in range(x.shape[0]):
        c = torch.logsumexp(x[i, list(batch.correct[i])], 0)
        w = torch.logsumexp(x[i, list(batch.incorrect[i])], 0)
        out.append(float(c - w))
    return np.asarray(out)


# ---------------------------------------------------------------------------
# the graph (no model needed)
# ---------------------------------------------------------------------------


def _parse_source(name):
    if name == "input":
        return ("input", -1)
    if name.startswith("a"):
        return ("head", int(name[1:].split(".")[0]))
    return ("mlp", int(name[1:]))


def _parse_dest(name):
    if name == "logits":
        return ("logits", -1)
    if name.startswith("a"):
        return ("head", int(name[1:].split(".")[0]))
    return ("mlp", int(name[1:]))


def _edge_exists(src, dst):
    """The rule of the brief, written out case by case."""
    (sk, sl), (dk, dl) = _parse_source(src), _parse_dest(dst)
    if sk == "input" or dk == "logits":
        return True
    if sk == "head":
        return dl > sl if dk == "head" else dl >= sl
    return dl > sl  # an MLP feeds heads and MLPs of later layers


def test_01_edge_index_gpt2_small():
    cfg = SimpleNamespace(n_layer=12, n_head=12, n_embd=768)
    I = le.EdgeIndex(cfg)
    assert I.n_src == 157 and I.n_dst == 445
    assert I.E == 32491 == len(I) == int(I.valid.sum())
    assert I.sources[:3] == ["input", "a0.h0", "a0.h1"] and I.sources[13] == "m0"
    assert I.sources[14] == "a1.h0" and I.sources[-1] == "m11"
    assert I.dests[:4] == ["a0.h0.q", "a0.h0.k", "a0.h0.v", "a0.h1.q"]
    assert I.dests[36] == "m0" and I.dests[37] == "a1.h0.q" and I.dests[-1] == "logits"
    assert len(set(I.sources)) == I.n_src and len(set(I.dests)) == I.n_dst
    # validity follows the ordering rules, checked name by name
    want = np.array([[_edge_exists(s, d) for d in I.dests] for s in I.sources])
    assert np.array_equal(I.valid, want)
    # documented order: row-major, i.e. sorted by source and then destination
    assert I.edges.shape == (I.E, 2) and I.edges.dtype == np.int64
    assert np.array_equal(I.edges, np.argwhere(I.valid))
    key = I.edges[:, 0] * I.n_dst + I.edges[:, 1]
    assert np.all(np.diff(key) > 0)
    assert np.array_equal(I.edge_id[I.edges[:, 0], I.edges[:, 1]], np.arange(I.E))
    names = I.names()
    assert len(names) == I.E and len(set(names)) == I.E
    e = I.edge("a5.h9", "a9.h9.q")
    assert names[e] == "a5.h9->a9.h9.q"
    assert names[0] == "input->a0.h0.q" and names[-1] == "m11->logits"
    with pytest.raises(KeyError):
        I.edge("a9.h9", "a5.h9.q")  # not upstream
    with pytest.raises(KeyError):
        I.edge("m3", "m3")
    assert I.edge("a3.h0", "m3") >= 0  # a head feeds the MLP of its own layer
    # every edge is read exactly once by the groups of the forward pass
    seen = np.zeros(I.E, dtype=int)
    for kind, layer, d0, n_d, n_up in I.groups:
        assert np.all(I.n_up[d0 : d0 + n_d] == n_up)
        seen[I.edge_id[:n_up, d0 : d0 + n_d].reshape(-1)] += 1
    assert np.all(seen == 1)
    # to_dense / to_flat round trip, numpy and torch, with leading axes
    rng = np.random.default_rng(0)
    flat = rng.normal(size=(3, 2, I.E)).astype(np.float32)
    dense = I.to_dense(flat)
    assert dense.shape == (3, 2, I.n_src, I.n_dst) and dense.dtype == np.float32
    assert np.all(dense[..., ~I.valid] == 0)
    assert np.array_equal(I.to_flat(dense), flat)
    assert dense[1, 0, I.source("a5.h9"), I.dest("a9.h9.q")] == flat[1, 0, e]
    tflat = torch.from_numpy(flat)
    tdense = I.to_dense(tflat)
    assert isinstance(tdense, torch.Tensor) and np.array_equal(tdense.numpy(), dense)
    assert torch.equal(I.to_flat(tdense), tflat)
    b = rng.random(I.E) < 0.3
    assert I.to_dense(b).dtype == np.bool_ and np.array_equal(I.to_flat(I.to_dense(b)), b)
    with pytest.raises(ValueError):
        I.to_dense(np.zeros(I.E + 1))
    # other sizes: GPT-2 medium has 231,877 edges
    med = le.EdgeIndex(SimpleNamespace(n_layer=24, n_head=16, n_embd=1024))
    assert (med.n_src, med.n_dst, med.E) == (409, 1177, 231877)


def test_helpers():
    I = le.EdgeIndex(SimpleNamespace(n_layer=3, n_head=2, n_embd=8))
    # nodes_to_edge_mask: exactly the edges whose source is kept
    m = le.nodes_to_edge_mask(I, ["input", "a1.h0", "m2"])
    keep = {I.source("input"), I.source("a1.h0"), I.source("m2")}
    assert m.dtype == np.bool_ and m.shape == (I.E,)
    assert np.array_equal(m, np.array([u in keep for u, _ in I.edges]))
    kb = np.zeros(I.n_src, dtype=bool)
    kb[list(keep)] = True
    assert np.array_equal(le.nodes_to_edge_mask(I, kb), m)
    assert np.array_equal(le.nodes_to_edge_mask(I, sorted(keep)), m)
    assert le.nodes_to_edge_mask(I, I.sources).all() and not le.nodes_to_edge_mask(I, []).any()
    # top_k_masks: largest absolute mean score, nested, ties to the smaller index
    scores = np.zeros((2, I.E))
    scores[:, 5] = [-3.0, -5.0]  # mean -4
    scores[:, 7] = [9.0, -9.0]  # mean 0
    scores[:, 2] = [1.0, 3.0]  # mean 2
    scores[:, 9] = [2.0, 2.0]  # mean 2 (tie with edge 2)
    top = le.top_k_masks(scores, [0, 1, 2, 3, I.E + 5])
    assert top.shape == (5, I.E) and top.dtype == np.bool_
    assert not top[0].any()
    assert np.flatnonzero(top[1]).tolist() == [5]
    assert np.flatnonzero(top[2]).tolist() == [2, 5]
    assert np.flatnonzero(top[3]).tolist() == [2, 5, 9]
    assert top[4].all()
    assert np.array_equal(le.top_k_masks(scores.mean(0), [2])[0], top[2])
    # faithfulness_summary
    res = {
        "ld": np.array([[2.0, 0.0], [4.0, 2.0]]),
        "agree": np.array([[True, False], [True, True]]),
        "top1": np.array([[True, False], [False, False]]),
        "kl": np.array([[0.0, 1.0], [0.0, 3.0]]),
        "ld_full": np.array([2.0, 4.0]),
        "ld_empty": np.array([0.0, 2.0]),
    }
    s = le.faithfulness_summary(res)
    assert np.allclose(s["nld"], [1.0, 0.0]) and np.allclose(s["agree"], [1.0, 0.5])
    assert np.allclose(s["top1"], [0.5, 0.0]) and np.allclose(s["kl"], [0.0, 2.0])
    # hard-concrete test-time gate
    assert np.array_equal(le.mask_from_logits(np.array([-2.0, -1e-9, 0.0, 1e-9, 3.0])),
                          [False, False, False, True, True])
    assert le.hard_concrete_gate(np.array([-50.0, 0.0, 50.0])).tolist() == [0.0, 0.5, 1.0]


# ---------------------------------------------------------------------------
# GPT-2 small on the GPU: the numbered checks
# ---------------------------------------------------------------------------


@gpu
def test_02_full_mask_reproduces_model(model, patcher, batches, gpt2):
    I = patcher.index
    assert I.E == 32491
    big = real_batches(gpt2[1], 64, template_ids=(0,), seed=3)[0]  # large groups
    for b in list(batches) + [big]:
        n = b.tokens.shape[0]
        ref = model_logits(model, b.tokens)
        assert float((patcher.run_clean(b.tokens) - ref).abs().max()) < TOL
        patcher.cache_corrupt(b.tokens_corrupt)
        out = patcher.run_masked(b.tokens, I.full())
        assert out.shape == ref.shape
        assert float((out - ref).abs().max()) < TOL
        if n <= 8:  # one mask per row, float
            out = patcher.run_masked(b.tokens, np.ones((n, I.E), dtype=np.float32))
            assert float((out - ref).abs().max()) < TOL
    patcher.clear_cache()


@gpu
def test_03_empty_mask_reproduces_corrupted_run(model, patcher, batches):
    I = patcher.index
    for b in batches:
        n = b.tokens.shape[0]
        ref = model_logits(model, b.tokens_corrupt)
        cached = patcher.cache_corrupt(b.tokens_corrupt)
        assert float((cached - ref).abs().max()) < TOL
        out = patcher.run_masked(b.tokens, I.empty())
        assert float((out - ref).abs().max()) < TOL
        out = patcher.run_masked(b.tokens, torch.zeros(n, I.E))
        assert float((out - ref).abs().max()) < TOL
        # the clean and the corrupted prompt really differ
        assert float((model_logits(model, b.tokens) - ref).abs().max()) > 1.0
    patcher.clear_cache()


@gpu
def test_04_self_corruption_is_invisible(model, patcher, batches):
    I = patcher.index
    b = batches[0]
    n = b.tokens.shape[0]
    rng = np.random.default_rng(4)
    ref = model_logits(model, b.tokens)
    patcher.cache_corrupt(b.tokens)  # corrupted prompt == clean prompt
    for mask in (
        rng.random(I.E) < 0.5,
        rng.random(I.E).astype(np.float32),
        rng.random((n, I.E)).astype(np.float32),
    ):
        out = patcher.run_masked(b.tokens, mask)
        assert float((out - ref).abs().max()) < TOL
    patcher.clear_cache()


@gpu
def test_05_per_row_masks_and_tiling(patcher, batches):
    I = patcher.index
    rng = np.random.default_rng(5)
    b = take(batches[1], slice(0, 4))
    # (a) one mask per row == row-by-row evaluation
    M = rng.random((4, I.E)).astype(np.float32)
    M[1] = (M[1] < 0.5).astype(np.float32)
    patcher.cache_corrupt(b.tokens_corrupt)
    per_row = patcher.run_masked(b.tokens, M)
    for i in range(4):
        patcher.cache_corrupt(b.tokens_corrupt[i : i + 1])
        single = patcher.run_masked(b.tokens[i : i + 1], M[i])
        assert float((per_row[i : i + 1] - single).abs().max()) < 1e-3
    # a mask is really applied per row: swapping two rows of M changes the output
    patcher.cache_corrupt(b.tokens_corrupt)
    swapped = patcher.run_masked(b.tokens, M[[1, 0, 2, 3]])
    assert float((per_row[:2] - swapped[:2]).abs().max()) > 1e-2
    assert float((per_row[2:] - swapped[2:]).abs().max()) < 1e-3
    # (b) K circuits per call == K single calls (also with a prescribed chunk)
    b6 = take(batches[0], slice(0, 6))
    masks = rng.random((5, I.E)) < np.array([0.02, 0.1, 0.3, 0.6, 0.9])[:, None]
    res = patcher.score_circuits(b6, masks)
    assert res["ld"].shape == (6, 5) and res["ld"].dtype == np.float32
    assert res["kl"].shape == (6, 5) and res["agree"].shape == (6, 5)
    assert res["top1"].shape == (6, 5) and res["agree"].dtype == np.bool_
    assert res["ld_full"].shape == (6,) and res["ld_empty"].shape == (6,)
    for k in (0, 2, 4):
        one = patcher.score_circuits(b6, masks[k])
        assert np.abs(one["ld"][:, 0] - res["ld"][:, k]).max() < 1e-3
        assert np.abs(one["kl"][:, 0] - res["kl"][:, k]).max() < 1e-3
        assert np.array_equal(one["ld_full"], res["ld_full"])
    res2 = patcher.score_circuits(b6, masks, chunk=2)
    assert np.abs(res2["ld"] - res["ld"]).max() < 1e-3
    # (c) the numbers are what a direct evaluation gives
    patcher.cache_corrupt(b6.tokens_corrupt)
    direct = patcher.run_masked(b6.tokens, masks[2])
    clean = patcher.run_clean(b6.tokens)
    assert np.abs(logit_diff(direct, b6) - res["ld"][:, 2]).max() < 1e-3
    assert np.abs(logit_diff(clean, b6) - res["ld_full"]).max() < 1e-3
    corrupt = patcher.run_masked(b6.tokens, I.empty())
    assert np.abs(logit_diff(corrupt, b6) - res["ld_empty"]).max() < 1e-3
    logp = torch.log_softmax(clean.cpu().double(), -1)
    logq = torch.log_softmax(direct.cpu().double(), -1)
    kl = (logp.exp() * (logp - logq)).sum(-1).numpy()
    assert np.abs(kl - res["kl"][:, 2]).max() < 1e-3
    assert np.array_equal(res["agree"][:, 2], np.sign(res["ld"][:, 2]) == np.sign(res["ld_full"]))
    assert np.array_equal(
        res["top1"][:, 2], (direct.argmax(-1) == clean.argmax(-1)).cpu().numpy()
    )
    # (d) many circuits on few prompts (more groups than the per-group path takes)
    b3 = take(batches[0], slice(0, 3))
    many = rng.random((18, I.E)) < 0.5
    many[0], many[1] = True, False
    resm = patcher.score_circuits(b3, many)
    assert np.abs(resm["ld"][:, 0] - resm["ld_full"]).max() < 1e-3
    assert np.abs(resm["ld"][:, 1] - resm["ld_empty"]).max() < 1e-3
    assert np.abs(resm["kl"][:, 0]).max() < 1e-4 and resm["top1"][:, 0].all()
    one = patcher.score_circuits(b3, many[17])
    assert np.abs(one["ld"][:, 0] - resm["ld"][:, 17]).max() < 1e-3
    # (e) answer sets with several tokens (logsumexp) if such a batch exists
    multi = [x for x in batches if max(len(c) for c in x.correct) > 1]
    if multi:
        bm = take(multi[0], slice(0, 4))
        r = patcher.score_circuits(bm, masks[2:4])
        patcher.cache_corrupt(bm.tokens_corrupt)
        d = patcher.run_masked(bm.tokens, masks[3])
        assert np.abs(logit_diff(d, bm) - r["ld"][:, 1]).max() < 1e-3
    patcher.clear_cache()


@gpu
def test_06_eap_is_minus_the_mask_derivative(patcher, batches):
    I = patcher.index
    rng = np.random.default_rng(6)
    b = take(batches[0], slice(0, 4))
    n = 4
    eap = patcher.attribution(b, "eap")
    assert eap.shape == (n, I.E) and eap.dtype == np.float32 and np.isfinite(eap).all()
    sets = le._AnswerSets(b.correct, b.incorrect, patcher.device)

    # (a) central finite differences of LD in single mask entries around 1:
    # 15 random edges among the 300 with the largest mean |score| (so that the
    # score is not negligible) and 15 edges drawn uniformly.  LD is not linear
    # in a mask entry and float32 logits are noisy, so the differences for two
    # step sizes are combined (Richardson extrapolation removes the h^2 term).
    top = np.argsort(-np.abs(eap.mean(0)))[:300]
    pick = np.concatenate([rng.choice(top, 15, replace=False), rng.choice(I.E, 15, replace=False)])
    fd = {}
    for h in (0.2, 0.1):
        masks = np.ones((2 * len(pick), I.E), dtype=np.float32)
        for j, e in enumerate(pick):
            masks[2 * j, e] = 1.0 + h
            masks[2 * j + 1, e] = 1.0 - h
        ld = np.empty((len(masks), n))
        for c0 in range(0, len(masks), 20):  # 20 masks x 4 prompts per pass, one mask per row
            part = masks[c0 : c0 + 20]
            k = part.shape[0]
            tiled = SimpleNamespace(correct=list(b.correct) * k, incorrect=list(b.incorrect) * k)
            patcher.cache_corrupt(np.tile(b.tokens_corrupt, (k, 1)))
            out = patcher.run_masked(np.tile(b.tokens, (k, 1)), np.repeat(part, n, axis=0))
            ld[c0 : c0 + k] = logit_diff(out, tiled).reshape(k, n)
        fd[h] = (ld[0::2] - ld[1::2]) / (2 * h)  # (30, n): dLD/dm up to O(h^2)
    deriv = (4.0 * fd[0.1] - fd[0.2]) / 3.0
    score = eap[:, pick].T.astype(np.float64)  # (30, n)
    err = np.abs(score + deriv)
    big = np.abs(score) >= 0.05
    assert big[:15].sum() >= 20, "the test needs non-negligible scores"
    assert (err[big] / np.abs(score[big])).max() < 0.10
    assert (err <= 0.10 * np.abs(score) + 5e-3).all()

    # (b) all 32,491 edges at once: minus the autograd derivative of LD with
    # respect to a per-row mask at 1, through the *patched* forward pass
    patcher.cache_corrupt(b.tokens_corrupt)
    m = torch.ones(n, I.E, device=DEVICE, requires_grad=True)
    out = patcher.run_masked(b.tokens, m, grad=True)
    (g,) = torch.autograd.grad(sets.logit_diff(out).sum(), m)
    g = g.cpu().numpy()
    scale = np.abs(eap).max()
    assert scale > 0.5
    assert np.abs(eap + g).max() < 2e-4 * scale
    # one mask shared by all rows: the derivative is the sum over rows
    m1 = torch.ones(I.E, device=DEVICE, requires_grad=True)
    out = patcher.run_masked(b.tokens, m1, grad=True)
    (g1,) = torch.autograd.grad(sets.logit_diff(out).sum(), m1)
    assert np.abs(g1.cpu().numpy() - g.sum(0)).max() < 2e-4 * scale * n

    # (c) the reference implementation (one copy of the stream per destination,
    # everything by autograd) gives the same scores
    ref = patcher.attribution(b, "eap", reference=True)
    assert np.abs(ref - eap).max() < 2e-4 * scale
    patcher.clear_cache()


@gpu
def test_06b_mask_gradient_at_random_masks(patcher, batches):
    """The derivative of the patched pass with respect to the mask away from
    ``m = 1`` (where all sources of a destination are no longer treated alike):
    directional derivatives against finite differences, for one mask per row
    and for one mask shared by all rows."""
    I = patcher.index
    rng = np.random.default_rng(66)
    b = take(batches[1], slice(0, 4))
    n = 4
    sets = le._AnswerSets(b.correct, b.incorrect, patcher.device)
    patcher.cache_corrupt(b.tokens_corrupt)

    def ld_of(mask):
        return logit_diff(patcher.run_masked(b.tokens, mask), b)

    for shape in ((n, I.E), (I.E,)):
        m0 = rng.uniform(0.3, 1.0, size=shape).astype(np.float32)
        m = torch.tensor(m0, device=DEVICE, requires_grad=True)
        out = patcher.run_masked(b.tokens, m, grad=True)
        (g,) = torch.autograd.grad(sets.logit_diff(out).sum(), m)
        g = g.cpu().numpy().astype(np.float64)
        assert np.isfinite(g).all() and np.abs(g).max() > 1e-2
        # two directions: the 200 entries with the largest gradient, and 3000
        # random entries; random signs
        order = np.argsort(-np.abs(g).reshape(-1, I.E).sum(0))
        for support in (order[:200], rng.choice(I.E, 3000, replace=False)):
            v = np.zeros(I.E, dtype=np.float32)
            v[support] = rng.choice([-1.0, 1.0], size=len(support))
            want = (g * v).sum(-1)  # per row (n,) or one number for the shared mask
            fd = {}
            for h in (0.04, 0.02):
                fd[h] = (ld_of(m0 + h * v) - ld_of(m0 - h * v)) / (2 * h)  # (n,)
            deriv = (4.0 * fd[0.02] - fd[0.04]) / 3.0  # Richardson: removes the h^2 term
            if len(shape) == 1:
                deriv = deriv.sum()
            assert np.abs(want - deriv).max() <= 0.02 * np.abs(want).max() + 0.01
    patcher.clear_cache()


@gpu
def test_07_eap_ig(patcher, batches):
    I = patcher.index
    b = take(batches[0], slice(0, 4))
    eap = patcher.attribution(b, "eap")
    ig1 = patcher.attribution(b, "eap-ig", steps=1)
    assert np.abs(ig1 - eap).max() <= 1e-6 * np.abs(eap).max()
    ig5 = patcher.attribution(b, "eap-ig", steps=5)
    assert ig5.shape == (4, I.E) and ig5.dtype == np.float32 and np.isfinite(ig5).all()
    assert np.abs(ig5 - eap).max() > 1e-3  # the other steps do contribute
    # the same edges matter: strong rank agreement of the mean scores
    a, c = np.abs(eap.mean(0)), np.abs(ig5.mean(0))
    assert np.corrcoef(a, c)[0, 1] > 0.5
    # module-level wrapper: concatenation over batches and chunks of prompts
    two = [take(batches[0], slice(0, 3)), take(batches[1], slice(0, 2))]
    s = le.attribution_scores(patcher, two, "eap", batch_size=2)
    assert s.shape == (5, I.E)
    assert np.abs(s[:3] - eap[:3]).max() < 2e-4 * np.abs(eap).max()
    with pytest.raises(ValueError):
        patcher.attribution(b, "atp")


@gpu
def test_08_matches_node_engine(model, patcher, batches):
    try:
        from psf import lm

        node = lm.LMPatcher(model, "layer")
    except Exception as exc:  # noqa: BLE001
        pytest.xfail(f"psf.lm.LMPatcher(model, 'layer') is not usable: {exc!r}")
    I = patcher.index
    U = node.units
    rng = np.random.default_rng(8)
    b = batches[0]
    try:
        for trial in range(3):
            # a random set of heads and MLP layers is removed ("input" stays)
            keep_unit = rng.random(U.N) < (0.3, 0.6, 0.9)[trial]
            keep_src = ["input"]
            keep_src += [
                f"a{l}.h{h}" for l in range(U.L) for h in range(U.H) if keep_unit[U.head(l, h)]
            ]
            keep_src += [f"m{l}" for l in range(U.L) if keep_unit[U.mlp(l)]]
            emask = le.nodes_to_edge_mask(I, keep_src)
            assert 0 < emask.sum() < I.E
            node.cache_corrupt(b.tokens_corrupt)
            want = node.run_masked(b.tokens, keep_unit)
            patcher.cache_corrupt(b.tokens_corrupt)
            got = patcher.run_masked(b.tokens, emask)
            assert float((got - want).abs().max()) < 5e-3
        # all units kept: the node engine's full circuit is the clean model
        patcher.cache_corrupt(b.tokens_corrupt)
        got = patcher.run_masked(b.tokens, le.nodes_to_edge_mask(I, I.sources))
        node.cache_corrupt(b.tokens_corrupt)
        assert float((got - node.run_masked(b.tokens, U.full())).abs().max()) < 5e-3
    finally:
        node.close()
        patcher.clear_cache()


@gpu
def test_09_learn_mask(patcher, batches):
    I = patcher.index
    b = batches[0]
    kw = dict(steps=5, lr=0.5, batch_size=4, seed=0, init_logit=2.0)
    hist: list = []
    free = patcher.learn_mask([b], lam=0.0, history=hist, **kw)
    assert free.shape == (I.E,) and free.dtype == np.float32 and np.isfinite(free).all()
    assert len(hist) == 5 and all(np.isfinite(x["loss"]) for x in hist)
    kept_free = le.mask_from_logits(free)
    assert kept_free.dtype == np.bool_ and kept_free.mean() > 0.85  # lam = 0: keep
    assert np.array_equal(kept_free, patcher.mask_from_logits(free))
    sparse = patcher.learn_mask([b], lam=2e4, **kw)
    assert le.mask_from_logits(sparse).mean() < 0.10  # large lam: prune
    again = patcher.learn_mask([b], lam=2e4, **kw)
    assert np.array_equal(sparse, again)  # deterministic for a fixed seed
    other = patcher.learn_mask([b], lam=2e4, **dict(kw, seed=1, steps=1))
    first = patcher.learn_mask([b], lam=2e4, **dict(kw, steps=1))
    assert not np.array_equal(other, first)  # the seed matters


@gpu
def test_10_gpt2_medium(gpt2):
    model, tokenizer = load_gpt2("openai-community/gpt2-medium")
    b = real_batches(gpt2[1], 4, template_ids=(0,), seed=10)[0]
    with le.EdgePatcher(model) as p:
        I = p.index
        assert (I.L, I.H, I.n_embd, I.E) == (24, 16, 1024, 231877)
        ref = model_logits(model, b.tokens)
        refc = model_logits(model, b.tokens_corrupt)
        cached = p.cache_corrupt(b.tokens_corrupt)
        assert float((cached - refc).abs().max()) < TOL
        assert float((p.run_masked(b.tokens, I.full()) - ref).abs().max()) < TOL
        assert float((p.run_masked(b.tokens, I.empty()) - refc).abs().max()) < TOL
        assert float((ref - refc).abs().max()) > 1.0
    del model
    torch.mps.empty_cache()


@gpu
def test_model_is_left_untouched(model, patcher, batches):
    """No hooks, no parameter changes, and the model still works on its own."""
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0 and len(mod._forward_pre_hooks) == 0
        assert len(mod._backward_hooks) == 0
    assert not any(p.requires_grad for p in model.parameters())
    assert all(p.grad is None for p in model.parameters())
    assert not model.training
    b = batches[0]
    before = model_logits(model, b.tokens)
    with le.EdgePatcher(model) as p:
        res = le.evaluate_circuits(p, [take(b, slice(0, 3)), take(batches[1], slice(0, 2))],
                                   np.stack([p.index.full(), p.index.empty()]), batch_size=2)
        assert res["ld"].shape == (5, 2)
        assert np.array_equal(res["template_index"],
                              [b.template_index] * 3 + [batches[1].template_index] * 2)
        assert np.abs(res["ld"][:, 0] - res["ld_full"]).max() < 1e-3
        assert np.abs(res["ld"][:, 1] - res["ld_empty"]).max() < 1e-3
        s = le.faithfulness_summary(res)
        assert np.allclose(s["nld"], [1.0, 0.0], atol=1e-3)
    with pytest.raises(RuntimeError):
        p.run_clean(b.tokens)  # closed
    assert torch.equal(model_logits(model, b.tokens), before)


# ---------------------------------------------------------------------------
# a tiny random GPT-2 on the CPU, float64: exact checks
# ---------------------------------------------------------------------------


def tiny_model(seed=0, **kw):
    from transformers import GPT2Config, GPT2LMHeadModel

    cfg = dict(n_layer=3, n_head=2, n_embd=8, vocab_size=50, n_positions=16)
    cfg.update(kw)
    torch.manual_seed(seed)
    m = GPT2LMHeadModel(GPT2Config(**cfg))
    with torch.no_grad():  # weights large enough for the model to be non-linear
        for name, p in m.named_parameters():
            if "ln" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.3 * torch.randn_like(p))
            else:
                p.copy_(0.5 * torch.randn_like(p))
    m = m.double().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def tiny_batch(seed=0, n=5, T=7, vocab=50):
    rng = np.random.default_rng(seed)
    tok = rng.integers(0, vocab, size=(n, T))
    tokc = rng.integers(0, vocab, size=(n, T))
    tokc[:, 0] = tok[:, 0]
    return SimpleNamespace(
        tokens=tok,
        tokens_corrupt=tokc,
        correct=[[int(x)] for x in rng.integers(0, vocab, n)],
        incorrect=[[int(x), int(y)] for x, y in rng.integers(0, vocab, (n, 2))],
        template_index=3,
    )


def naive_edge_patching(model, I, tokens, tokens_corrupt, mask_dense):
    """Edge patching straight from the definition, with the HuggingFace
    modules: every destination ``d`` gets the residual-stream input
    ``sum_u [m(u, d) out_u + (1 - m(u, d)) out_u_corrupt]`` (plus the attention
    output biases of earlier layers) and applies its own layer norm.  Returns
    the last-position logits of the patched run and of the corrupted run.
    ``mask_dense`` is ``(n_src, n_dst)``."""
    tr = model.transformer
    L, H, e, f = I.L, I.H, I.n_embd, I.d_head
    cfg = model.config

    def run(tok, mask, corrupt):
        B, T = tok.shape
        outs = [tr.wte(tok) + tr.wpe(torch.arange(T))]
        biases = []  # (number of sources after which the bias is in the stream, bias)

        def dest_input(d):
            n_up = int(I.n_up[d])
            x = torch.zeros(B, T, e, dtype=outs[0].dtype)
            for u in range(n_up):
                if mask is None:
                    x = x + outs[u]
                else:
                    x = x + mask[u, d] * outs[u] + (1 - mask[u, d]) * corrupt[u]
            for count, bias in biases:
                if count <= n_up:
                    x = x + bias
            return x

        causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
        for l in range(L):
            blk = tr.h[l]
            W, bq = blk.attn.c_attn.weight, blk.attn.c_attn.bias
            Wp = blk.attn.c_proj.weight
            scale = 1.0
            if cfg.scale_attn_weights:
                scale /= math.sqrt(f)
            if cfg.scale_attn_by_inverse_layer_idx:
                scale /= l + 1
            new = []
            for h in range(H):
                d = l * (3 * H + 1) + 3 * h
                q, k, v = (
                    blk.ln_1(dest_input(d + j)) @ W[:, j * e + h * f : j * e + (h + 1) * f]
                    + bq[j * e + h * f : j * e + (h + 1) * f]
                    for j in range(3)
                )
                att = (q @ k.transpose(-1, -2)) * scale
                att = att.masked_fill(~causal, float("-inf")).softmax(-1)
                new.append((att @ v) @ Wp[h * f : (h + 1) * f, :])
            outs.extend(new)
            biases.append((len(outs), blk.attn.c_proj.bias))
            x = blk.ln_2(dest_input(l * (3 * H + 1) + 3 * H))
            hidden = blk.mlp.act(x @ blk.mlp.c_fc.weight + blk.mlp.c_fc.bias)
            outs.append(hidden @ blk.mlp.c_proj.weight + blk.mlp.c_proj.bias)
        return model.lm_head(tr.ln_f(dest_input(I.n_dst - 1)))[:, -1], outs

    with torch.no_grad():
        logits_c, corrupt = run(torch.as_tensor(tokens_corrupt), None, None)
        logits, _ = run(torch.as_tensor(tokens), torch.as_tensor(mask_dense), corrupt)
    return logits, logits_c


TINY_CONFIGS = [
    {},
    {"scale_attn_by_inverse_layer_idx": True, "n_inner": 20},
    {"activation_function": "relu", "n_layer": 2, "n_head": 4, "n_embd": 16},
    {"scale_attn_weights": False, "activation_function": "gelu"},
]


@pytest.mark.parametrize("cfg", TINY_CONFIGS)
def test_tiny_matches_definition(cfg):
    model = tiny_model(seed=1, **cfg)
    b = tiny_batch(seed=1)
    rng = np.random.default_rng(1)
    with le.EdgePatcher(model) as p:
        I = p.index
        ref = model(torch.as_tensor(b.tokens)).logits[:, -1]
        refc = model(torch.as_tensor(b.tokens_corrupt)).logits[:, -1]
        assert float((ref - refc).abs().max()) > 0.1
        assert float((p.run_clean(b.tokens) - ref).abs().max()) < 1e-10
        assert float((p.cache_corrupt(b.tokens_corrupt) - refc).abs().max()) < 1e-10
        n = b.tokens.shape[0]
        for per_row in (False, True):
            shape = (n, I.E) if per_row else (I.E,)
            assert float((p.run_masked(b.tokens, np.ones(shape)) - ref).abs().max()) < 1e-10
            assert float((p.run_masked(b.tokens, np.zeros(shape, bool)) - refc).abs().max()) < 1e-10
        # random float masks, a random boolean mask, and values outside [0, 1]
        for trial in range(4):
            m = rng.random(I.E)
            if trial == 2:
                m = (m < 0.5).astype(np.float64)
            if trial == 3:
                m = 3.0 * m - 1.0
            want, wantc = naive_edge_patching(model, I, b.tokens, b.tokens_corrupt, I.to_dense(m))
            assert float((wantc - refc).abs().max()) < 1e-10
            assert float((p.run_masked(b.tokens, m) - want).abs().max()) < 1e-10
        # one mask per row against the definition, row by row
        M = rng.random((n, I.E))
        got = p.run_masked(b.tokens, M)
        for i in range(n):
            want, _ = naive_edge_patching(
                model, I, b.tokens[i : i + 1], b.tokens_corrupt[i : i + 1], I.to_dense(M[i])
            )
            assert float((got[i : i + 1] - want).abs().max()) < 1e-10
        # a single edge removed changes the output, an edge into nothing does not exist
        m = np.ones(I.E)
        m[I.edge("input", "logits")] = 0.0
        assert float((p.run_masked(b.tokens, m) - ref).abs().max()) > 1e-6
        # self-corruption
        p.cache_corrupt(b.tokens)
        assert float((p.run_masked(b.tokens, M) - ref).abs().max()) < 1e-10
        # wrong batch for the cache
        with pytest.raises(RuntimeError):
            p.run_masked(b.tokens[:2], np.ones(I.E))
        with pytest.raises(ValueError):
            p.run_masked(b.tokens, np.ones(I.E + 1))


@pytest.mark.parametrize("n,T", [(1, 5), (3, 1), (4, 2), (1, 1)])
def test_tiny_degenerate_shapes(n, T):
    """A single prompt, and prompts of one or two tokens."""
    model = tiny_model(seed=7)
    b = tiny_batch(seed=7, n=n, T=T)
    if T == 1:
        b.tokens_corrupt = (b.tokens + 1) % 50  # with one token nothing is shared
    rng = np.random.default_rng(7)
    with le.EdgePatcher(model) as p:
        I = p.index
        ref = model(torch.as_tensor(b.tokens)).logits[:, -1]
        refc = model(torch.as_tensor(b.tokens_corrupt)).logits[:, -1]
        assert float((p.cache_corrupt(b.tokens_corrupt) - refc).abs().max()) < 1e-10
        assert float((p.run_masked(b.tokens, I.full()) - ref).abs().max()) < 1e-10
        assert float((p.run_masked(b.tokens, I.empty()) - refc).abs().max()) < 1e-10
        M = rng.random((n, I.E))
        got = p.run_masked(b.tokens, M)
        for i in range(n):
            want, _ = naive_edge_patching(
                model, I, b.tokens[i : i + 1], b.tokens_corrupt[i : i + 1], I.to_dense(M[i])
            )
            assert float((got[i : i + 1] - want).abs().max()) < 1e-10
        want, _ = naive_edge_patching(model, I, b.tokens, b.tokens_corrupt, I.to_dense(M[0]))
        assert float((p.run_masked(b.tokens, M[0]) - want).abs().max()) < 1e-10
        # mask gradient against finite differences, attribution against the gradient
        sets = le._AnswerSets(b.correct, b.incorrect, p.device)
        m0 = torch.tensor(M, requires_grad=True)
        (g,) = torch.autograd.grad(sets.logit_diff(p.run_masked(b.tokens, m0, grad=True)).sum(), m0)
        h = 1e-6
        for e in rng.choice(I.E, 10, replace=False):
            mp, mm = M.copy(), M.copy()
            mp[:, e] += h
            mm[:, e] -= h
            fd = (sets.logit_diff(p.run_masked(b.tokens, mp))
                  - sets.logit_diff(p.run_masked(b.tokens, mm))) / (2 * h)
            assert float((g[:, e] - fd).abs().max()) < 1e-6
        ones = torch.ones(n, I.E, dtype=torch.float64, requires_grad=True)
        (g1,) = torch.autograd.grad(
            sets.logit_diff(p.run_masked(b.tokens, ones, grad=True)).sum(), ones
        )
        eap = p.attribution(b, "eap")
        assert np.abs(eap + g1.numpy()).max() < 1e-6 * max(1.0, np.abs(eap).max())
        res = p.score_circuits(b, np.stack([I.full(), I.empty(), M[0] < 0.5]))
        assert np.abs(res["ld"][:, 0] - res["ld_full"]).max() < 1e-5
        assert np.abs(res["ld"][:, 1] - res["ld_empty"]).max() < 1e-5


def test_tiny_score_circuits_layouts():
    """The scores do not depend on how prompts and circuits are packed into
    passes, including the per-group writes used for large groups."""
    model = tiny_model(seed=2)
    b = tiny_batch(seed=2, n=6)
    rng = np.random.default_rng(2)
    with le.EdgePatcher(model) as p:
        I = p.index
        masks = rng.random((20, I.E)) < rng.random((20, 1))
        masks[0], masks[1] = True, False
        base = p.score_circuits(b, masks)
        assert np.abs(base["ld"][:, 0] - base["ld_full"]).max() < 1e-5
        assert np.abs(base["ld"][:, 1] - base["ld_empty"]).max() < 1e-5
        assert np.abs(base["kl"][:, 0]).max() < 1e-6 and base["top1"][:, 0].all()
        assert base["agree"][:, 0].all()
        # ld by an explicit loop from the definition
        want, wantc = naive_edge_patching(
            model, I, b.tokens, b.tokens_corrupt, I.to_dense(masks[7].astype(np.float64))
        )
        assert np.abs(logit_diff(want, b) - base["ld"][:, 7]).max() < 1e-5
        assert np.abs(logit_diff(wantc, b) - base["ld_empty"]).max() < 1e-5
        clean = model(torch.as_tensor(b.tokens)).logits[:, -1]
        logp, logq = torch.log_softmax(clean, -1), torch.log_softmax(want, -1)
        assert np.abs((logp.exp() * (logp - logq)).sum(-1).numpy() - base["kl"][:, 7]).max() < 1e-5
        variants = []
        variants.append(p.score_circuits(b, masks, chunk=3))
        variants.append(np.concatenate(
            [p.score_circuits(b, masks[k])["ld"] for k in range(20)], axis=1))
        old = p.forward_positions
        p.forward_positions = 2 * b.tokens.shape[1]  # two rows per pass
        variants.append(p.score_circuits(b, masks))
        p.forward_positions = old
        p._by_group_bytes = 0  # per-group writes whenever there are few groups
        variants.append(p.score_circuits(b, masks[:3]))
        variants.append(p.score_circuits(b, masks, chunk=2))
        for v in variants:
            ld = v["ld"] if isinstance(v, dict) else v
            assert np.abs(ld - base["ld"][:, : ld.shape[1]]).max() < 1e-6
        # run_masked in several passes
        p.cache_corrupt(b.tokens_corrupt)
        M = rng.random((6, I.E))
        whole = p.run_masked(b.tokens, M)
        shared = p.run_masked(b.tokens, M[0])
        p.forward_positions = 2 * b.tokens.shape[1]
        assert float((p.run_masked(b.tokens, M) - whole).abs().max()) < 1e-10
        assert float((p.run_masked(b.tokens, M[0]) - shared).abs().max()) < 1e-10
        # evaluate_circuits over two batches with different prompt lengths
        b2 = tiny_batch(seed=5, n=3, T=4)
        b2.template_index = 9
        res = le.evaluate_circuits(p, [b, b2], masks[:4], batch_size=4)
        assert res["ld"].shape == (9, 4)
        assert res["template_index"].tolist() == [3] * 6 + [9] * 3
        assert np.abs(res["ld"][:6] - base["ld"][:, :4]).max() < 1e-6
        empty = le.evaluate_circuits(p, [], masks[:4])
        assert empty["ld"].shape == (0, 4) and empty["template_index"].shape == (0,)


def test_tiny_mask_gradient_against_finite_differences():
    """The derivative of the patched pass with respect to the mask, at random
    masks (one per row, and one shared by all rows)."""
    model = tiny_model(seed=3)
    b = tiny_batch(seed=3)
    rng = np.random.default_rng(3)
    with le.EdgePatcher(model) as p:
        I = p.index
        n = b.tokens.shape[0]
        sets = le._AnswerSets(b.correct, b.incorrect, p.device)
        p.cache_corrupt(b.tokens_corrupt)
        h = 1e-6
        for shape in ((n, I.E), (I.E,)):
            m0 = torch.tensor(rng.random(shape), requires_grad=True)
            out = p.run_masked(b.tokens, m0, grad=True)
            (g,) = torch.autograd.grad(sets.logit_diff(out).sum(), m0)
            for e in rng.choice(I.E, 40, replace=False):
                mp, mm = m0.detach().clone(), m0.detach().clone()
                mp[..., e] += h
                mm[..., e] -= h
                fd = (sets.logit_diff(p.run_masked(b.tokens, mp))
                      - sets.logit_diff(p.run_masked(b.tokens, mm))) / (2 * h)
                want = fd if len(shape) == 2 else fd.sum()
                assert float((g[..., e] - want).abs().max()) < 1e-6
        # a second derivative pass through the same graph gives the same result
        m0 = torch.tensor(rng.random((n, I.E)), requires_grad=True)
        loss = sets.logit_diff(p.run_masked(b.tokens, m0, grad=True)).sum()
        (g1,) = torch.autograd.grad(loss, m0, retain_graph=True)
        (g2,) = torch.autograd.grad(loss, m0)
        assert torch.equal(g1, g2)
        # no gradient requested: no graph
        assert not p.run_masked(b.tokens, m0.detach(), grad=True).requires_grad


def test_tiny_contraction_gradcheck():
    torch.manual_seed(0)
    buf = torch.randn(2, 6, 12, dtype=torch.float64)
    b1 = buf[:, 1:3].clone().view(2, 2, 3, 4).requires_grad_(True)
    b2 = buf[:, 3:6].clone().view(2, 3, 3, 4).requires_grad_(True)
    M = torch.randn(2, 4, 5, dtype=torch.float64, requires_grad=True)

    def fn(M, b1, b2):
        st = le._Buffers(buf.clone(), torch.zeros(2, 5, 12, dtype=torch.float64))
        with torch.no_grad():
            st.buf[:, 1:3] = b1.reshape(2, 2, 12)
            st.buf[:, 3:6] = b2.reshape(2, 3, 12)
        t1, t2 = le._Publish.apply(b1, st, 0), le._Publish.apply(b2, st, 2)
        ext = torch.cat([torch.ones(2, 4, 1, dtype=torch.float64), M], dim=2)
        y1 = le._Contract.apply(ext, st, t1, t2)
        y2 = le._Contract.apply(2.0 * ext[:, :2, :3], st, t1)  # a second read of block 1
        return y1.sum(1) + y2.sum(1) + 0.5 * b1.reshape(2, 2, 12).sum(1)

    assert torch.autograd.gradcheck(fn, (M, b1, b2), eps=1e-6, atol=1e-6)


@pytest.mark.parametrize("cfg", TINY_CONFIGS[:2])
def test_tiny_attribution(cfg):
    model = tiny_model(seed=4, **cfg)
    b = tiny_batch(seed=4)
    with le.EdgePatcher(model) as p:
        I = p.index
        n = b.tokens.shape[0]
        sets = le._AnswerSets(b.correct, b.incorrect, p.device)
        eap = p.attribution(b, "eap")
        assert eap.shape == (n, I.E) and eap.dtype == np.float32
        scale = np.abs(eap).max()
        assert scale > 1e-2
        # minus the derivative of LD with respect to every mask entry at 1
        p.cache_corrupt(b.tokens_corrupt)
        m = torch.ones(n, I.E, dtype=torch.float64, requires_grad=True)
        (g,) = torch.autograd.grad(sets.logit_diff(p.run_masked(b.tokens, m, grad=True)).sum(), m)
        assert np.abs(eap + g.numpy()).max() < 1e-6 * scale
        # the definition, edge by edge, for a few edges: (corrupt - clean) output
        # of the source times the gradient of LD with respect to the destination
        # input, both from the naive implementation by finite differences in m
        h = 1e-6
        rng = np.random.default_rng(4)
        for e in rng.choice(I.E, 6, replace=False):
            mp, mm = np.ones(I.E), np.ones(I.E)
            mp[e] += h
            mm[e] -= h
            lp, _ = naive_edge_patching(model, I, b.tokens, b.tokens_corrupt, I.to_dense(mp))
            lm_, _ = naive_edge_patching(model, I, b.tokens, b.tokens_corrupt, I.to_dense(mm))
            fd = (logit_diff(lp, b) - logit_diff(lm_, b)) / (2 * h)
            assert np.abs(eap[:, e] + fd).max() < 1e-5 * max(scale, 1.0)
        # reference implementation, eap-ig, chunking
        assert np.abs(p.attribution(b, "eap", reference=True) - eap).max() < 1e-6 * scale
        assert np.array_equal(p.attribution(b, "eap-ig", steps=1), eap)
        ig = p.attribution(b, "eap-ig", steps=4)
        ig_ref = p.attribution(b, "eap-ig", steps=4, reference=True)
        assert np.isfinite(ig).all() and np.abs(ig - ig_ref).max() < 1e-6 * scale
        assert np.abs(ig - eap).max() > 1e-4 * scale
        old = p.grad_positions
        p.grad_positions = 2 * b.tokens.shape[1]
        assert np.abs(p.attribution(b, "eap-ig", steps=4) - ig).max() < 1e-6 * scale
        p.grad_positions = old
        # eap-ig by hand: the eap formula with gradients from interpolated inputs
        steps = 4
        acc = np.zeros((n, I.E))
        with torch.no_grad():
            e_clean = p._embed(p._tokens(b.tokens))
            e_corrupt = p._embed(p._tokens(b.tokens_corrupt))
            _, rec_c = p._forward_pure(e_corrupt, keep=True)
            _, rec0 = p._forward_pure(e_clean, keep=True)
            diff = p._source_diff(rec_c, rec0).view(n, I.n_src, -1, I.n_embd)
        for k in range(steps):
            emb = (e_clean + (k / steps) * (e_corrupt - e_clean)).requires_grad_(True)
            logits, rec = p._forward_pure(emb, mode="expand")
            grads = torch.autograd.grad(sets.logit_diff(logits).sum(), rec["inputs"])
            for (kind, _, d0, n_d, n_up), gr in zip(I.groups, grads):
                T = b.tokens.shape[1]
                if kind == "attn":
                    gr = gr.view(n_d, n, T, I.n_embd)
                    s = torch.einsum("butx,dbtx->bud", diff[:, :n_up], gr)
                elif kind == "mlp":
                    s = torch.einsum("butx,btx->bu", diff[:, :n_up], gr.view(n, T, -1))[..., None]
                else:
                    s = torch.einsum("bux,bx->bu", diff[:, :, -1], gr)[..., None]
                acc[:, I.edge_id[:n_up, d0 : d0 + n_d].reshape(-1)] += s.reshape(n, -1).numpy()
        assert np.abs(acc / steps - ig).max() < 1e-6 * scale
        # module-level wrappers
        s2 = le.attribution_scores(p, [b, b], "eap", batch_size=2)
        assert s2.shape == (2 * n, I.E) and np.array_equal(s2[:n], s2[n:])
        assert np.abs(s2[:n] - eap).max() < 1e-6 * scale
        assert le.attribution_scores(p, [], "eap").shape == (0, I.E)


def test_tiny_learn_mask():
    model = tiny_model(seed=5)
    b = tiny_batch(seed=5, n=6)
    with le.EdgePatcher(model) as p:
        I = p.index
        hist: list = []
        free = p.learn_mask([b], lam=0.0, steps=30, lr=0.05, batch_size=4, seed=1, history=hist)
        assert free.shape == (I.E,) and free.dtype == np.float32
        assert le.mask_from_logits(free).mean() > 0.95  # nothing to gain from pruning
        assert len(hist) == 30 and hist[0]["step"] == 0
        # expected fraction kept at the initial logit 3: sigmoid(3 - beta * log(-low / high))
        kept0 = 1 / (1 + math.exp(-(3.0 - le.HC_TEMPERATURE * math.log(0.1 / 1.1))))
        assert abs(hist[0]["kept"] - kept0) < 1e-6
        assert all(abs(x["loss"] - x["kl"]) < 1e-12 for x in hist)  # lam = 0
        sparse = p.learn_mask([b], lam=100.0, steps=45, lr=0.1, batch_size=4, seed=1)
        assert le.mask_from_logits(sparse).mean() < 0.2
        again = p.learn_mask([b], lam=100.0, steps=45, lr=0.1, batch_size=4, seed=1)
        assert np.array_equal(sparse, again)
        short = dict(lam=100.0, steps=5, lr=0.1, batch_size=4)
        assert not np.array_equal(  # the seed matters
            p.learn_mask([b], seed=1, **short), p.learn_mask([b], seed=2, **short)
        )
        # a moderate penalty keeps the edges that matter: the learned circuit
        # is much more faithful than a random circuit of the same size
        mid = p.learn_mask([b], lam=2.0, steps=120, lr=0.1, batch_size=6, seed=0)
        keep = le.mask_from_logits(mid)
        assert 0.02 < keep.mean() < 0.9
        rng = np.random.default_rng(0)
        rand = np.zeros((20, I.E), dtype=bool)
        for r in rand:
            r[rng.choice(I.E, int(keep.sum()), replace=False)] = True
        res = p.score_circuits(b, np.concatenate([keep[None], rand]))
        assert res["kl"][:, 0].mean() < np.median(res["kl"][:, 1:].mean(0))
        # gradient accumulation over several passes changes nothing
        old = p.learn_positions
        p.learn_positions = b.tokens.shape[1]  # one prompt per pass
        split = p.learn_mask([b], lam=100.0, steps=45, lr=0.1, batch_size=4, seed=1)
        p.learn_positions = old
        assert np.abs(split - sparse).max() < 1e-5
        with pytest.raises(ValueError):
            p.learn_mask([], lam=1.0)


def test_tiny_model_is_left_untouched():
    model = tiny_model(seed=6)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    b = tiny_batch(seed=6)
    p = le.EdgePatcher(model)
    assert repr(p).endswith("open)")
    p.score_circuits(b, np.ones((2, p.index.E), dtype=bool))
    p.attribution(b, "eap-ig", steps=2)
    p.learn_mask([b], lam=1.0, steps=3, batch_size=2)
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0 and len(mod._forward_pre_hooks) == 0
    after = model.state_dict()
    assert state.keys() == after.keys() and all(torch.equal(state[k], after[k]) for k in state)
    assert not any(q.requires_grad for q in model.parameters())
    assert all(q.grad is None for q in model.parameters())
    assert p._cache is None  # the public methods clean up after themselves
    p.close()
    p.close()  # idempotent
    assert repr(p).endswith("closed)")
    with pytest.raises(RuntimeError):
        p.cache_corrupt(b.tokens_corrupt)
    # the weights are read when the patcher is created; refresh() re-reads them
    p2 = le.EdgePatcher(model)
    ref = p2.cache_corrupt(b.tokens)
    with torch.no_grad():
        model.transformer.h[0].attn.c_attn.weight.mul_(1.5)
    p2.refresh()
    new = p2.cache_corrupt(b.tokens)
    assert float((new - model(torch.as_tensor(b.tokens)).logits[:, -1]).abs().max()) < 1e-10
    assert float((new - ref).abs().max()) > 1e-6
    # training mode is refused
    model.train()
    with pytest.raises(RuntimeError):
        p2.run_clean(b.tokens)
    with pytest.raises(ValueError):
        le.EdgePatcher(model)
    model.eval()

"""Fast checks on the ground-truth suite (``results/groundtruth``).

The suite is written by ``experiments/groundtruth_models.py``: tiny transformers
with 10 attention heads each, every one of the 1,024 head subsets scored on a
pool of inputs that the analyses treat as the population.  Other experiments
read these files, so the checks here are about the files:

* shapes and dtypes; ``all`` is binary, ``frac`` lies in [0, 1] and the two
  agree (``all == 1`` exactly where ``frac == 1``); the stored per-subset means
  are the exact means of the stored scores;
* the full subset scores 1 on every instance;
* the membership matrix enumerates the 1,024 subsets exactly once, in the
  documented order, and ``sizes`` and ``labels`` are consistent with it;
* ``subtask`` is zero for the single-task models and marks the flag token for
  the flag-task models, whose targets follow the documented rule;
* the JSON carries the configuration, training record, accuracy, seeds, pool
  size, timing and the SHA-256 of the ``.npz``;
* the population facts quoted in ``<name>.json`` and the enumerated truths in
  ``<name>_truth.json`` (best subset and all subsets within 0.02 of it per
  budget, necessity of every head and pair, minimal cut sets) are recomputed
  here from the arrays with independent code;
* (needs torch) the model rebuilt from the weights stored in the ``.npz``
  reproduces a random sample of the stored scores through
  ``psf.interventions.component_scores``, the scoring code of the first version.

A model whose files are absent is skipped, with the reason.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from itertools import combinations

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

# PSF_GROUNDTRUTH_DIR lets a rebuilt copy of the suite be checked in another place
GT = os.environ.get("PSF_GROUNDTRUTH_DIR", os.path.join(ROOT, "results", "groundtruth"))
NAMES = [
    "gt_single", "gt_redundant_s0", "gt_redundant_s1", "gt_mixture",  # as specified
    "gt_indispensable", "gt_pairs",  # extra models
]
FLAG_KINDS = ("mixture", "indispensable", "pairs")
HEADS = [f"L{l}H{h}" for l in range(2) for h in range(5)]
N_SUBSETS = 1024
N_HEADS = 10
EPS = 0.02
SLACK = 1e-9  # a difference of exactly a threshold counts as "within", never as "above"


def _paths(name: str) -> tuple[str, str, str]:
    return (os.path.join(GT, name + ".npz"), os.path.join(GT, name + ".json"),
            os.path.join(GT, name + "_truth.json"))


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Suite:
    """The arrays of one model, loaded once."""

    def __init__(self, name: str):
        npz, js, truth = _paths(name)
        self.name = name
        self.npz_path, self.truth_path = npz, truth
        with open(js) as f:
            self.meta = json.load(f)
        with open(truth) as f:
            self.truth = json.load(f)
        z = np.load(npz)
        self.files = list(z.files)
        self.arr = {k: z[k] for k in z.files if not k.startswith("w::")}
        self.weights = {k[3:]: z[k] for k in z.files if k.startswith("w::")}
        self.n = self.arr["all"].shape[0]
        self.P = int(self.meta["scores"]["n_eval_positions"])
        mem = self.arr["membership"]
        self.full = int(np.flatnonzero(mem.all(axis=1))[0])
        self.empty = int(np.flatnonzero(~mem.any(axis=1))[0])
        self.code = mem.astype(np.int64) @ (1 << np.arange(N_HEADS))
        # integer agreement counts: exact arithmetic for everything below
        self.count = np.rint(self.arr["frac"].astype(np.float64) * self.P).astype(np.int64)

    def successes(self, score: str, rows=None) -> tuple[np.ndarray, int]:
        """Numerator and denominator of the exact mean of every subset."""
        c = self.count if rows is None else self.count[rows]
        if score == "all":
            return (c == self.P).sum(axis=0), c.shape[0]
        return c.sum(axis=0), c.shape[0] * self.P


@pytest.fixture(scope="module", params=NAMES)
def gt(request) -> Suite:
    if not all(os.path.exists(p) for p in _paths(request.param)):
        pytest.skip(f"{request.param} not present (run experiments/groundtruth_models.py)")
    return Suite(request.param)


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------


def test_sha256_matches_json(gt):
    assert _sha256(gt.npz_path) == gt.meta["npz_sha256"]
    assert os.path.getsize(gt.npz_path) == gt.meta["npz_bytes"]
    assert _sha256(gt.truth_path) == gt.meta["truth_sha256"]
    assert gt.meta["truth_file"] == os.path.basename(gt.truth_path)


def test_required_arrays_present(gt):
    for key in ("all", "frac", "membership", "sizes", "labels", "subtask",
                "theta_all", "theta_frac", "tokens", "targets", "candidates"):
        assert key in gt.files, key
    assert any(k.startswith("w::") for k in gt.files)  # the weights


def test_shapes_and_dtypes(gt):
    a = gt.arr
    n = gt.meta["sizes"]["pool"]
    assert gt.n == n
    assert a["all"].shape == (n, N_SUBSETS) and a["all"].dtype == np.uint8
    assert a["frac"].shape == (n, N_SUBSETS) and a["frac"].dtype == np.float32
    assert a["membership"].shape == (N_SUBSETS, N_HEADS) and a["membership"].dtype == np.bool_
    assert a["sizes"].shape == (N_SUBSETS,) and np.issubdtype(a["sizes"].dtype, np.integer)
    assert a["labels"].shape == (N_SUBSETS,) and a["labels"].dtype.kind == "U"
    assert a["subtask"].shape == (n,) and np.issubdtype(a["subtask"].dtype, np.integer)
    assert a["theta_all"].shape == (N_SUBSETS,) and a["theta_all"].dtype == np.float64
    assert a["theta_frac"].shape == (N_SUBSETS,) and a["theta_frac"].dtype == np.float64
    assert list(a["head_names"]) == HEADS
    assert a["tokens"].shape == (n, gt.meta["model_cfg"]["n_ctx"])
    assert a["targets"].shape == (n, gt.P) and a["full_pred"].shape == (n, gt.P)
    assert a["candidates"].shape == (n, 8)
    assert a["eval_positions"].shape == (gt.P,)
    assert list(a["eval_positions"]) == gt.meta["scores"]["eval_positions"]
    if "ld" in a:
        assert a["ld"].shape == (n, N_SUBSETS) and a["ld"].dtype == np.float16
        assert a["ld_full"].shape == (n,) and a["ld_full"].dtype == np.float32


# ---------------------------------------------------------------------------
# scores
# ---------------------------------------------------------------------------


def test_all_is_binary(gt):
    assert set(np.unique(gt.arr["all"]).tolist()) <= {0, 1}


def test_frac_is_a_fraction_of_positions(gt):
    frac = gt.arr["frac"]
    assert frac.min() >= 0.0 and frac.max() <= 1.0
    assert np.abs(gt.count / gt.P - frac).max() < 1e-6  # multiples of 1 / P
    assert gt.count.min() >= 0 and gt.count.max() == gt.P


def test_all_and_frac_agree(gt):
    """``all`` is 1 exactly where every evaluated position agrees."""
    assert np.array_equal(gt.arr["all"] == 1, gt.arr["frac"] == np.float32(1.0))
    assert np.array_equal(gt.arr["all"] == 1, gt.count == gt.P)


def test_full_subset_scores_one_on_every_instance(gt):
    assert (gt.arr["all"][:, gt.full] == 1).all()
    assert (gt.arr["frac"][:, gt.full] == 1.0).all()


def test_stored_means_are_exact(gt):
    num, den = gt.successes("all")
    assert np.array_equal(gt.arr["theta_all"], num / den)
    num, den = gt.successes("frac")
    assert np.array_equal(gt.arr["theta_frac"], num / den)
    assert gt.arr["theta_all"][gt.full] == 1.0 and gt.arr["theta_frac"][gt.full] == 1.0
    # agreeing everywhere is harder than agreeing on average
    assert (gt.arr["theta_all"] <= gt.arr["theta_frac"] + 1e-12).all()


def test_empty_subset_is_not_faithful(gt):
    """Ablating all ten heads must destroy the behaviour (otherwise the heads
    would not be doing the task and the suite would be vacuous)."""
    assert gt.arr["theta_all"][gt.empty] < 0.05


def test_logit_difference(gt):
    if "ld" not in gt.arr:
        pytest.skip("stored without the logit difference (--no-ld)")
    ld = gt.arr["ld"].astype(np.float32)
    assert np.isfinite(ld).all()
    # float16 keeps about three significant digits
    assert np.abs(ld[:, gt.full] - gt.arr["ld_full"]).max() < 0.05
    # the full model prefers the correct token on (almost) every instance; the
    # model with every head ablated does not
    assert (gt.arr["ld_full"] > 0).mean() > 0.99
    assert ld[:, gt.empty].mean() < 0.25 * gt.arr["ld_full"].mean()


# ---------------------------------------------------------------------------
# the circuit class
# ---------------------------------------------------------------------------


def test_membership_enumerates_every_subset_exactly_once(gt):
    assert np.array_equal(np.sort(gt.code), np.arange(N_SUBSETS))


def test_sizes_equal_row_sums(gt):
    assert np.array_equal(gt.arr["sizes"], gt.arr["membership"].sum(axis=1))


def test_enumeration_order(gt):
    """By size, then lexicographically in the head order; empty first, full last."""
    expected = [c for k in range(N_HEADS + 1) for c in combinations(range(N_HEADS), k)]
    got = [tuple(np.flatnonzero(r)) for r in gt.arr["membership"]]
    assert got == expected
    assert gt.empty == 0 and gt.full == N_SUBSETS - 1


def test_labels_match_membership(gt):
    for row, label in zip(gt.arr["membership"], gt.arr["labels"]):
        assert label == "{" + ",".join(HEADS[j] for j in np.flatnonzero(row)) + "}"
    assert gt.arr["labels"][0] == "{}"
    assert len(set(gt.arr["labels"].tolist())) == N_SUBSETS


# ---------------------------------------------------------------------------
# the pool
# ---------------------------------------------------------------------------


def test_pool_sequences(gt):
    toks = gt.arr["tokens"].astype(np.int64)
    off = 1 if gt.meta["kind"] in FLAG_KINDS else 0
    blk = toks[:, off : off + 8]
    assert np.array_equal(blk, toks[:, off + 8 : off + 16])  # the block is written twice
    assert (np.sort(blk, axis=1)[:, 1:] != np.sort(blk, axis=1)[:, :-1]).all()  # distinct symbols
    assert blk.min() >= 0 and blk.max() < 40
    assert list(gt.arr["eval_positions"]) == list(range(off + 8, off + 15))


def test_subtask_and_targets(gt):
    sub = gt.arr["subtask"]
    toks = gt.arr["tokens"].astype(np.int64)
    targets = gt.arr["targets"].astype(np.int64)
    cand = gt.arr["candidates"].astype(np.int64)
    pos = gt.arr["eval_positions"]
    induction = toks[:, pos + 1]
    if gt.meta["kind"] in FLAG_KINDS:
        blk = toks[:, 1:9]
        assert set(np.unique(sub).tolist()) == {0, 1}
        assert np.array_equal(sub, toks[:, 0] - 40)  # the flag token announces the sub-task
        assert abs(sub.mean() - 0.5) < 0.02  # mixed 50/50
        assert np.array_equal(targets[sub == 0], induction[sub == 0])
        alt = gt.meta["task"]["alt"]
        if alt == "perm":
            want = (induction + 1) % 40  # sigma(next token)
            want_cand = np.where(sub[:, None] == 0, blk, (blk + 1) % 40)
        elif alt == "prev":
            want, want_cand = toks[:, pos - 1], blk
        else:
            pytest.fail(f"no check written for alt={alt!r}")
        assert np.array_equal(targets[sub == 1], want[sub == 1])
        assert not np.array_equal(targets[sub == 1], induction[sub == 1])
        assert np.array_equal(cand, want_cand)
    else:
        assert (sub == 0).all()
        assert np.array_equal(targets, induction)
        assert np.array_equal(cand, toks[:, :8])
    # the answer is always one of the 8 candidates
    assert ((cand[:, None, :] == targets[:, :, None]).sum(axis=2) == 1).all()
    counts = {str(int(s)): int((sub == s).sum()) for s in np.unique(sub)}
    assert counts == gt.meta["subtask_counts"]


def test_full_model_predictions(gt):
    ok = gt.arr["full_pred"] == gt.arr["targets"]
    assert np.array_equal(gt.arr["full_correct"], ok.all(axis=1).astype(np.uint8))
    assert ok.mean() == pytest.approx(gt.meta["accuracy_pool"]["position"], abs=1e-12)
    assert ok.all(axis=1).mean() == pytest.approx(gt.meta["accuracy_pool"]["sequence"], abs=1e-12)


# ---------------------------------------------------------------------------
# the JSON
# ---------------------------------------------------------------------------


def test_json_metadata(gt):
    m = gt.meta
    assert m["name"] == gt.name
    cfg = m["model_cfg"]
    assert cfg["n_layers"] == 2 and cfg["n_heads"] == 5 and cfg["d_mlp"] is None
    assert cfg["d_model"] % 5 == 0
    assert m["training"]["steps"] > 0 and "seed" in m["training"]
    for key in ("data_seed", "replicate_seed", "train_seed"):
        assert key in m["seeds"]
    for key in ("pool", "reference", "heldout"):
        assert m["sizes"][key] > 0
    acc = m["accuracy_heldout"]
    assert acc["n"] == m["sizes"]["heldout"]
    assert 0.0 <= acc["sequence"] <= acc["position"] <= 1.0
    assert m["timing_seconds"]["training"] > 0 and m["timing_seconds"]["scoring"] > 0
    assert len(m["npz_sha256"]) == 64
    tr = m["training"]
    if m["kind"] == "redundant":
        assert tr["head_dropout"] > 0 and tr["head_dropout_mode"] == "independent"
    elif m["kind"] == "pairs":
        assert tr["head_dropout"] > 0 and tr["head_dropout_mode"] == "single"
    else:
        assert tr["head_dropout"] == 0
    assert m["circuit_class"]["head_order"] == HEADS
    assert m["extra_model"] == (gt.name in ("gt_indispensable", "gt_pairs"))
    assert m["environment"]["device"] == "cpu"


def test_accuracy_claim_is_what_the_json_says(gt):
    """The README quotes held-out accuracy; a model below 99.5% must not pass
    silently."""
    assert gt.meta["accuracy_heldout"]["position"] >= 0.995


# ---------------------------------------------------------------------------
# population facts, recomputed with independent code and exact arithmetic
# ---------------------------------------------------------------------------


def _best(num, sizes, code, k, forbidden_mask=0):
    """Largest numerator among subsets of at most ``k`` heads that avoid the
    heads in ``forbidden_mask``."""
    ok = (sizes <= k) & ((code & forbidden_mask) == 0)
    return int(num[ok].max())


def _within(num, den, sizes, k, tol):
    """Rows of size <= k whose mean is within ``tol`` of the best such mean; a
    mean exactly ``tol`` below the best counts as within.  Integer arithmetic
    whenever ``tol * den`` is an integer (it is for every pool shipped)."""
    ok = np.flatnonzero(sizes <= k)
    best = int(num[ok].max())
    thr = tol * den
    if abs(thr - round(thr)) < 1e-6:
        return ok[num[ok] >= best - int(round(thr))]
    return ok[num[ok] / den >= best / den - tol - SLACK]


@pytest.mark.parametrize("score", ["all", "frac"])
def test_budget_table(gt, score):
    num, den = gt.successes(score)
    theta = num / den
    sizes, labels = gt.arr["sizes"], gt.arr["labels"]
    s = gt.meta["summary"][score]
    assert s["theta_full"] == 1.0
    assert s["theta_empty"] == pytest.approx(theta[gt.empty], abs=1e-12)
    exact_one = (gt.count == gt.P).all(axis=0)
    assert s["n_exact_one"] == int(exact_one.sum())
    assert [r["k"] for r in s["budget"]] == list(range(N_HEADS + 1))
    for rec in s["budget"]:
        k = rec["k"]
        ok = sizes <= k
        best = theta[ok].max()
        assert rec["best"] == pytest.approx(best, abs=1e-12)
        assert rec["n_subsets"] == int(ok.sum())
        assert rec["n_exact_one"] == int(exact_one[ok].sum())
        assert rec["n_tied_with_best"] == int((num[ok] == num[ok].max()).sum())
        j = int(np.flatnonzero(labels == rec["argbest"])[0])
        assert sizes[j] <= k and num[j] == num[ok].max()
        # among the maximisers the one with the fewest heads is reported
        assert sizes[j] == sizes[ok][num[ok] == num[ok].max()].min()
        for tol in (0.005, 0.01, 0.02):
            assert rec[f"n_within_{tol}"] == len(_within(num, den, sizes, k, tol))


@pytest.mark.parametrize("score", ["all", "frac"])
def test_necessity_values(gt, score):
    num, den = gt.successes(score)
    sizes = gt.arr["sizes"]
    s = gt.meta["summary"][score]
    for k in range(N_HEADS + 1):
        best = _best(num, sizes, gt.code, k)
        for j, h in enumerate(HEADS):
            want = (best - _best(num, sizes, gt.code, k, 1 << j)) / den
            assert want >= 0
            assert s["necessity_single"][h][k] == pytest.approx(want, abs=1e-12)
    assert len(s["necessity_pair"]) == 45
    for i, j in combinations(range(N_HEADS), 2):
        got = s["necessity_pair"][f"{HEADS[i]}+{HEADS[j]}"]
        for k in (1, 3, 5, 10):
            want = (_best(num, sizes, gt.code, k)
                    - _best(num, sizes, gt.code, k, (1 << i) | (1 << j))) / den
            assert got[k] == pytest.approx(want, abs=1e-12)
            # forbidding two heads costs at least as much as forbidding either
            assert got[k] >= max(s["necessity_single"][HEADS[i]][k],
                                 s["necessity_single"][HEADS[j]][k]) - 1e-12
    # the lists quoted in the README
    for k in (3, 5, 10):
        rec = s["necessity_above_eps"][str(k)]
        heads = {h for h in HEADS if s["necessity_single"][h][k] > EPS + SLACK}
        assert {h for h, _ in rec["heads"]} == heads
        pairs = {p for p, v in s["necessity_pair"].items() if v[k] > EPS + SLACK}
        assert {p for p, _ in rec["pairs"]} == pairs and rec["n_pairs"] == len(pairs)
        new = {p for p in pairs if not (set(p.split("+")) & heads)}
        assert {p for p, _ in rec["pairs_without_a_necessary_head"]} == new


@pytest.mark.parametrize("score", ["all", "frac"])
def test_monotonicity_count(gt, score):
    num, den = gt.successes(score)
    theta = num / den
    row = np.empty(N_SUBSETS, dtype=np.int64)
    row[gt.code] = np.arange(N_SUBSETS)
    n_pairs = strict = loose = 0
    for i in range(N_SUBSETS):
        for j in range(N_HEADS):
            if not (gt.code[i] >> j) & 1:
                d = theta[i] - theta[row[gt.code[i] | (1 << j)]]
                n_pairs += 1
                strict += d > 0.001 + 1e-9
                loose += d > 0.001 - 1e-9
    mo = gt.meta["summary"][score]["monotonicity"]
    assert n_pairs == mo["n_pairs"] == 5120
    assert strict <= mo["n_violations"] <= loose
    assert mo["fraction_violations"] == pytest.approx(mo["n_violations"] / n_pairs)


def test_subtask_summaries(gt):
    if gt.meta["kind"] not in FLAG_KINDS:
        assert "subtasks" not in gt.meta["summary"] and "subtasks" not in gt.truth
        return
    sub = gt.arr["subtask"]
    sizes = gt.arr["sizes"]
    for s in (0, 1):
        num, den = gt.successes("all", rows=sub == s)
        rec = gt.meta["summary"]["subtasks"][str(s)]
        assert rec["n"] == int((sub == s).sum()) == den
        for b in rec["all"]["budget"]:
            assert b["best"] == pytest.approx(num[sizes <= b["k"]].max() / den, abs=1e-12)
        for j, h in enumerate(HEADS):
            want = (_best(num, sizes, gt.code, 10) - _best(num, sizes, gt.code, 10, 1 << j)) / den
            assert rec["all"]["necessity_single"][h][10] == pytest.approx(want, abs=1e-12)


# ---------------------------------------------------------------------------
# <name>_truth.json
# ---------------------------------------------------------------------------


def _check_truth_block(gt, block: dict, score: str, rows=None):
    num, den = gt.successes(score, rows)
    sizes = gt.arr["sizes"]
    assert block["denominator"] == den
    assert block["successes"] == num.tolist()
    assert np.array_equal(np.array(block["theta"]), num / den)
    assert [b["k"] for b in block["budget"]] == list(range(1, N_HEADS + 1))
    for b in block["budget"]:
        k = b["k"]
        ok = np.flatnonzero(sizes <= k)
        top = num[ok].max()
        assert b["best_theta"] == pytest.approx(top / den, abs=1e-12)
        assert b["maximiser_rows"] == ok[num[ok] == top].tolist()
        assert b["best_row"] == b["maximiser_rows"][0]
        assert b["best"] == gt.arr["labels"][b["best_row"]]
        assert b["within_eps_rows"] == _within(num, den, sizes, k, EPS).tolist()
        assert b["best_row"] in b["within_eps_rows"]
    for k in range(N_HEADS + 1):
        best = _best(num, sizes, gt.code, k)
        for j, h in enumerate(HEADS):
            want = (best - _best(num, sizes, gt.code, k, 1 << j)) / den
            assert block["necessity_single"][h][k] == pytest.approx(want, abs=1e-12)
    for i, j in combinations(range(N_HEADS), 2):
        for k in (2, 10):
            want = (_best(num, sizes, gt.code, k)
                    - _best(num, sizes, gt.code, k, (1 << i) | (1 << j))) / den
            assert block["necessity_pair"][f"{HEADS[i]}+{HEADS[j]}"][k] == pytest.approx(
                want, abs=1e-12)
    # minimal cut sets at the full budget, by brute force over all 1,023 sets of heads
    top = int(num.max())
    loss = np.array([(top - _best(num, sizes, gt.code, N_HEADS, f)) / den
                     for f in range(N_SUBSETS)])
    cut = loss > EPS + SLACK
    minimal = {
        f for f in range(1, N_SUBSETS)
        if cut[f] and not any(cut[f ^ (1 << j)] for j in range(N_HEADS) if (f >> j) & 1)
    }
    listed = {}
    for item in block["cut_sets_full_budget"]:
        f = sum(1 << HEADS.index(h) for h in item["heads"])
        listed[f] = item["loss"]
    assert set(listed) == minimal
    for f, v in listed.items():
        assert v == pytest.approx(loss[f], abs=1e-12)
    sizes_count: dict = {}
    for f in minimal:
        sizes_count[str(bin(f).count("1"))] = sizes_count.get(str(bin(f).count("1")), 0) + 1
    assert block["cut_set_sizes"] == dict(sorted(sizes_count.items()))


def test_truth_file_header(gt):
    t = gt.truth
    assert t["name"] == gt.name and t["eps"] == EPS
    assert t["n_pool"] == gt.n and t["n_eval_positions"] == gt.P
    assert t["head_order"] == HEADS
    assert t["labels"] == gt.arr["labels"].tolist()
    assert t["sizes"] == gt.arr["sizes"].tolist()


@pytest.mark.parametrize("score", ["all", "frac"])
def test_truth_file(gt, score):
    _check_truth_block(gt, gt.truth["scores"][score], score)


def test_truth_file_by_subtask(gt):
    if gt.meta["kind"] not in FLAG_KINDS:
        pytest.skip("single-task model")
    sub = gt.arr["subtask"]
    for s in (0, 1):
        rec = gt.truth["subtasks"][str(s)]
        assert rec["n"] == int((sub == s).sum())
        _check_truth_block(gt, rec["scores"]["all"], "all", rows=sub == s)


def test_summary_and_truth_file_agree(gt):
    """The two JSON files are written by different functions; they must tell
    the same story."""
    for score in ("all", "frac"):
        s, t = gt.meta["summary"][score], gt.truth["scores"][score]
        for b in t["budget"]:
            rec = s["budget"][b["k"]]
            assert rec["argbest"] == b["best"]
            assert rec["n_within_0.02"] == len(b["within_eps_rows"])
            assert rec["n_tied_with_best"] == len(b["maximiser_rows"])
        assert s["minimal_forbidden_sets"]["n_sets"] == len(t["cut_sets_full_budget"])
        assert s["minimal_forbidden_sets"]["n_by_size"] == t["cut_set_sizes"]


# ---------------------------------------------------------------------------
# the stored scores are what the stored model produces
# ---------------------------------------------------------------------------


def test_stored_model_reproduces_stored_scores(gt):
    torch = pytest.importorskip("torch")
    from psf.interventions import ComponentSet, component_scores
    from psf.models import TinyConfig, TinyTransformer

    cfg = TinyConfig(**json.loads(str(gt.arr["model_cfg"])))
    assert cfg.to_dict() == gt.meta["model_cfg"]
    model = TinyTransformer(cfg)
    model.load_state_dict({k: torch.tensor(v) for k, v in gt.weights.items()})
    model.eval()
    device = torch.device("cpu")
    abl = {f"z.{l}": torch.tensor(gt.arr[f"abl_z{l}"]) for l in range(cfg.n_layers)}

    rng = np.random.default_rng(2026)
    rows = np.sort(rng.choice(gt.n, size=48, replace=False))
    cols = np.unique(np.concatenate([[gt.empty, gt.full], rng.choice(N_SUBSETS, size=62)]))
    circuits = [
        ComponentSet(tuple((j // 5, j % 5) for j in np.flatnonzero(gt.arr["membership"][c])))
        for c in cols
    ]
    assert [c.label() for c in circuits] == gt.arr["labels"][cols].tolist()

    toks = gt.arr["tokens"][rows].astype(np.int64)
    targets = gt.arr["targets"][rows].astype(np.int64)
    cand = gt.arr["candidates"][rows].astype(np.int64)
    pos = gt.arr["eval_positions"]
    dis = np.stack(
        [cand[cand != targets[:, p : p + 1]].reshape(len(rows), 7) for p in range(gt.P)],
        axis=1,
    )
    with torch.no_grad():
        pred = model(torch.tensor(toks))[:, torch.tensor(pos)].argmax(-1).numpy()
        res = component_scores(model, toks, circuits, abl, pos, targets, dis, device,
                               batch_size=len(rows))
    assert np.array_equal(pred, gt.arr["full_pred"][rows])

    stored = gt.count[np.ix_(rows, cols)]
    count = np.rint(res["agree"].astype(np.float64) * gt.P).astype(np.int64)
    mismatch = count != stored
    # arithmetic differs in the last bits between the two code paths, so an
    # arg-max sitting on a near-tie may flip; anything beyond that is a bug
    assert mismatch.mean() <= 0.002, f"{int(mismatch.sum())} of {mismatch.size} entries differ"
    if "ld" in gt.arr:
        stored_ld = gt.arr["ld"][np.ix_(rows, cols)].astype(np.float32)
        assert np.abs(res["ld"] - stored_ld).max() < 0.05  # float16 storage

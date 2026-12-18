"""Tests for the template pools (``data/tasks/*.json``) and ``psf.lmtasks``.

Three groups:

* file-level checks that need nothing but the json files (schema, unique ids,
  resolvable placeholders, pool sizes);
* sampler checks that need the cached GPT-2 *tokenizer* but no model and no GPU
  (equal token length of clean and corrupted prompts, answer sets, alignment,
  reproducibility).  They are skipped if the tokenizer cannot be loaded;
* one model test, skipped unless ``PSF_RUN_GPU_TESTS=1`` is set (it runs GPT-2
  small on a handful of prompts; device from ``PSF_TEST_DEVICE``, default cpu).

Run with

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        python -m pytest tests/test_lmtasks.py -q -p no:cacheprovider
"""

from __future__ import annotations

import json
import os
import re
import sys
import warnings

# the batch tokenizer's thread pool only slows short calls down on a busy machine
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from psf import lmtasks as L  # noqa: E402

TASKS = ("ioi", "greater_than", "gender_pronoun", "sva", "capital_country")
MAX_TOKENS = 28
SG_VERBS = (" is", " was", " has", " does")
PL_VERBS = (" are", " were", " have", " do")


def raw(name: str) -> dict:
    with open(os.path.join(ROOT, "data", "tasks", f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def tok():
    """The GPT-2 tokenizer from the local cache (no network, no model)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from transformers import GPT2TokenizerFast

            return GPT2TokenizerFast.from_pretrained("gpt2")
    except Exception as err:  # pragma: no cover - depends on the machine
        pytest.skip(f"GPT-2 tokenizer not available: {err}")


def one(tok, text: str) -> int:
    ids = tok.encode(text)
    assert len(ids) == 1, (text, ids)
    return ids[0]


# ---------------------------------------------------------------------------
# 1. the json files
# ---------------------------------------------------------------------------


def test_task_names():
    assert tuple(L.TASK_NAMES) == TASKS


@pytest.mark.parametrize("name", TASKS)
def test_json_schema(name):
    d = raw(name)
    for key in ("task", "description", "answer_rule", "slots", "templates"):
        assert key in d, key
    assert d["task"] == name
    assert isinstance(d["description"], str) and len(d["description"]) > 100
    assert isinstance(d["answer_rule"], str) and len(d["answer_rule"]) > 30
    assert isinstance(d["slots"], dict) and d["slots"]
    for slot, fillers in d["slots"].items():
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*", slot), slot
        assert isinstance(fillers, list) and fillers, slot
        assert all(isinstance(x, str) and x and x == x.strip() for x in fillers), slot
        assert len(set(fillers)) == len(fillers), f"duplicate fillers in {slot}"
    for role, slots in d.get("roles", {}).items():
        assert isinstance(slots, list) and slots
        assert all(s in d["slots"] for s in slots), role
        assert role not in d["slots"], f"{role} is both a role and a slot"
    assert isinstance(d["templates"], list)
    for i, t in enumerate(d["templates"]):
        assert set(t) == {"id", "text", "family"}, t
        assert all(isinstance(t[k], str) and t[k] for k in ("id", "text", "family")), t
        assert t["id"] == f"{name}_{i:03d}", t["id"]
        assert re.fullmatch(r"[a-z][a-z0-9_]*", t["family"]), t["family"]
        assert t["text"] == t["text"].strip() and "\n" not in t["text"] and "  " not in t["text"]


@pytest.mark.parametrize("name", TASKS)
def test_ids_and_texts_unique(name):
    ts = raw(name)["templates"]
    assert len({t["id"] for t in ts}) == len(ts)
    assert len({t["text"] for t in ts}) == len(ts)
    # no two frames that differ only in punctuation or capitalisation
    norm = [re.sub(r"[^a-z0-9{} ]", "", t["text"].lower()) for t in ts]
    assert len(set(norm)) == len(norm)


@pytest.mark.parametrize("name", TASKS)
def test_slot_references_resolvable(name):
    d = raw(name)
    known = set(d["slots"]) | set(d.get("roles", {}))
    used = set()
    for t in d["templates"]:
        fields = re.findall(r"\{([^{}]*)\}", t["text"])
        assert fields, f"{t['id']} has no placeholder"
        assert "{" not in re.sub(r"\{[A-Z][A-Z0-9_]*\}", "", t["text"]), t["text"]
        for f in fields:
            assert f in known, f"{t['id']}: unknown placeholder {f}"
        used.update(fields)
        # position 0 is fixed text (GPT-2 without BOS reads position 0 poorly)
        assert not t["text"].startswith("{"), t["id"]
    # every role and every ordinary slot is used by some template
    answer_only = {"COUNTRY"}
    by_role = {s for slots in d.get("roles", {}).values() for s in slots}
    for slot in d["slots"]:
        assert slot in used or slot in by_role or slot in answer_only, f"unused slot {slot}"


@pytest.mark.parametrize("name", TASKS)
def test_pool_size_and_families(name):
    ts = raw(name)["templates"]
    assert len(ts) >= 150
    sizes = {}
    for t in ts:
        sizes[t["family"]] = sizes.get(t["family"], 0) + 1
    assert len(sizes) >= 12, sizes
    # roughly balanced
    assert min(sizes.values()) >= 8 and max(sizes.values()) <= 2 * min(sizes.values()), sizes


@pytest.mark.parametrize("name", TASKS)
def test_slots_follow_a_space(name):
    """Fillers are single tokens only in their leading-space form, so every
    placeholder must be preceded by a space.  The exceptions are the year of
    the greater-than task ({YY} is glued to {XX}; {XX} may follow '(' or a
    dash)."""
    for t in raw(name)["templates"]:
        for m in re.finditer(r"\{([A-Z0-9_]+)\}", t["text"]):
            prev = t["text"][m.start() - 1]
            if m.group(1) == "YY":
                assert t["text"][m.start() - 4 : m.start()] == "{XX}", t["id"]
            elif m.group(1) == "XX":
                assert prev in " (-–", t["id"]
            else:
                assert prev == " ", t["id"]


def test_ioi_keeps_the_frames_of_psf_ioi():
    """The first 15 templates are the frames of the existing generator."""
    src = open(os.path.join(ROOT, "src", "psf", "ioi.py"), encoding="utf-8").read()
    block = src[src.index("_BASE_TEMPLATES = [") : src.index("# (template_string, order)")]
    ns: dict = {}
    exec(block, ns)  # a plain list literal
    old = [
        t.replace("{n1}", "{A}").replace("{n2}", "{B}").replace("{s}", "{S}")
        .replace("{obj}", "{OBJECT}").replace("{place}", "{PLACE}")
        for t in ns["_BASE_TEMPLATES"]
    ]
    assert len(old) == 15
    assert [t["text"] for t in raw("ioi")["templates"][:15]] == old


@pytest.mark.parametrize("name", TASKS)
def test_load_task(name):
    task = L.load_task(name)
    d = raw(name)
    assert task.name == name and len(task) == len(d["templates"])
    assert task.template_ids() == [t["id"] for t in d["templates"]]
    t5 = task.template(5)
    assert task.template(t5.id) is t5 and t5.index == 5
    assert sum(len(v) for v in task.families().values()) == len(task)
    with pytest.raises(KeyError):
        task.template("nope")


def test_load_task_rejects_bad_files(tmp_path):
    good = raw("gender_pronoun")
    with pytest.raises(ValueError):
        L.load_task("no_such_task")

    def write(d):
        with open(tmp_path / "gender_pronoun.json", "w") as f:
            json.dump(d, f)

    bad = json.loads(json.dumps(good))
    bad["templates"][1]["id"] = bad["templates"][0]["id"]
    write(bad)
    with pytest.raises(ValueError, match="duplicate"):
        L.load_task("gender_pronoun", str(tmp_path))

    bad = json.loads(json.dumps(good))
    bad["templates"][0]["text"] = "Yesterday {PERSON} said that"
    write(bad)
    with pytest.raises(ValueError, match="neither a slot nor a role"):
        L.load_task("gender_pronoun", str(tmp_path))

    bad = json.loads(json.dumps(good))
    bad["templates"][0]["text"] = "{NAME} said that"
    write(bad)
    with pytest.raises(ValueError, match="start with fixed text"):
        L.load_task("gender_pronoun", str(tmp_path))

    bad = json.loads(json.dumps(good))
    del bad["answer_rule"]
    write(bad)
    with pytest.raises(ValueError, match="missing key"):
        L.load_task("gender_pronoun", str(tmp_path))


# ---------------------------------------------------------------------------
# 2. scoring (no tokenizer needed)
# ---------------------------------------------------------------------------


def test_logit_diff_numpy():
    rng = np.random.default_rng(0)
    n, V = 7, 50
    logits = rng.normal(size=(n, V)) * 3
    correct = [list(rng.choice(V, size=rng.integers(1, 6), replace=False)) for _ in range(n)]
    incorrect = [
        list(rng.choice([v for v in range(V) if v not in c], size=rng.integers(1, 6),
                        replace=False))
        for c in correct
    ]
    got = L.logit_diff(logits, (correct, incorrect))
    want = np.array([
        np.log(np.exp(logits[i, correct[i]]).sum()) - np.log(np.exp(logits[i, incorrect[i]]).sum())
        for i in range(n)
    ])
    assert got.shape == (n,) and np.allclose(got, want, atol=1e-10)
    # singleton sets: the ordinary logit difference
    c1, w1 = [[3]] * n, [[9]] * n
    assert np.allclose(L.logit_diff(logits, (c1, w1)), logits[:, 3] - logits[:, 9])
    # no overflow for large logits
    big = np.full((1, V), 1e4)
    assert np.isfinite(L.logit_diff(big, ([[1, 2]], [[3]]))).all()
    with pytest.raises(ValueError):
        L.logit_diff(logits, ([[1]] * n, [[]] * n))
    with pytest.raises(ValueError):
        L.logit_diff(logits[:3], (correct, incorrect))


def test_logit_diff_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    n, V = 9, 64
    logits = rng.normal(size=(n, V)).astype(np.float32) * 4
    half = V // 2
    correct = [
        list(map(int, rng.choice(half, size=rng.integers(1, 9), replace=False)))
        for _ in range(n)
    ]
    incorrect = [
        list(map(int, half + rng.choice(half, size=rng.integers(1, 9), replace=False)))
        for _ in range(n)
    ]
    a = L.logit_diff(logits, (correct, incorrect))
    x = torch.tensor(logits, requires_grad=True)
    b = L.logit_diff_torch(x, (correct, incorrect))
    assert b.shape == (n,) and b.dtype == torch.float32
    assert np.allclose(a, b.detach().numpy(), atol=1e-4)
    b.sum().backward()  # differentiable; gradient only on the answer tokens
    g = x.grad.numpy()
    for i in range(n):
        off = np.ones(V, dtype=bool)
        off[correct[i] + incorrect[i]] = False
        assert np.all(g[i, off] == 0)
        assert np.all(g[i, correct[i]] > 0) and np.all(g[i, incorrect[i]] < 0)


# ---------------------------------------------------------------------------
# 3. fillers and sampler (tokenizer, no model)
# ---------------------------------------------------------------------------


def test_fillers_are_single_tokens(tok):
    d = raw("ioi")
    for slot in ("NAME", "PLACE", "OBJECT", "ITEM"):
        for w in d["slots"][slot]:
            one(tok, " " + w)
    assert len(d["slots"]["NAME"]) >= 50

    d = raw("gender_pronoun")
    male, female = d["slots"]["NAME_MALE"], d["slots"]["NAME_FEMALE"]
    assert len(male) >= 40 and len(female) >= 40 and not set(male) & set(female)
    for w in male + female:
        one(tok, " " + w)
    assert one(tok, " he") != one(tok, " she")

    d = raw("sva")
    n_nouns = 0
    for cls in ("PERSON", "THING", "ANIMAL"):
        sg, pl = d["slots"][cls + "_SG"], d["slots"][cls + "_PL"]
        assert len(sg) == len(pl)
        for a, b in zip(sg, pl):
            assert a != b and one(tok, " " + a) != one(tok, " " + b)
        n_nouns += len(sg)
    assert n_nouns >= 60
    assert len({one(tok, v) for v in SG_VERBS + PL_VERBS}) == 8

    d = raw("capital_country")
    caps, countries = d["slots"]["CAPITAL"], d["slots"]["COUNTRY"]
    assert len(caps) == len(countries) >= 40
    for c in caps:
        one(tok, " " + c)
    first = [tok.encode(" " + c)[0] for c in countries]
    assert len(set(first)) == len(first), "country names must start with distinct tokens"
    assert not set(first) & {one(tok, " the"), one(tok, " The")}

    d = raw("greater_than")
    assert len({one(tok, f"{y:02d}") for y in range(100)}) == 100
    assert d["slots"]["YY"] == [f"{y:02d}" for y in range(2, 99)]
    for w in d["slots"]["EVENT"]:
        one(tok, " " + w)
    task = L.load_task("greater_than")
    valid = task.valid_years(tok)
    assert len(valid) >= 0.9 * len(d["slots"]["XX"]) * len(d["slots"]["YY"])
    assert {x for x, _ in valid} == set(d["slots"]["XX"])
    for xx, yy in valid:
        assert tok.encode(" " + xx + yy) == [one(tok, " " + xx), one(tok, yy)]
        assert tok.encode(xx + yy) == [one(tok, xx), one(tok, yy)]
    for xx in d["slots"]["XX"]:
        assert tok.encode(" " + xx + "01") == [one(tok, " " + xx), one(tok, "01")]


def _check_batch(tok, task, b, n):
    """Constraints every batch of every task must satisfy."""
    t = task.template(b.template_id)
    assert b.template_index == t.index and b.family == t.family
    assert b.tokens.dtype == np.int64 and b.tokens_corrupt.dtype == np.int64
    assert b.tokens.shape == b.tokens_corrupt.shape == (n, b.T) and b.n == n == len(b)
    assert 2 <= b.T <= MAX_TOKENS, (b.template_id, b.T)
    assert len(b.prompts) == len(b.prompts_corrupt) == len(b.correct) == len(b.incorrect) == n
    assert len(b.fillers) == n and b.n_rejected == 0
    n_crit = sum(1 for f in t.fields if f in task.critical)
    assert n_crit >= 1
    for i in range(n):
        # clean and corrupted prompt: same token length, tokens as stated
        assert tok.encode(b.prompts[i]) == b.tokens[i].tolist()
        assert tok.encode(b.prompts_corrupt[i]) == b.tokens_corrupt[i].tolist()
        # they differ exactly at the critical filler position(s)
        assert int((b.tokens[i] != b.tokens_corrupt[i]).sum()) == n_crit
        # answer sets: non-empty, disjoint, no repeats
        c, w = b.correct[i], b.incorrect[i]
        assert len(c) >= 1 and len(w) >= 1
        assert len(set(c)) == len(c) and len(set(w)) == len(w) and not set(c) & set(w)
        assert b.prompts[i] != b.prompts_corrupt[i]
        assert "{" not in b.prompts[i] and "{" not in b.prompts_corrupt[i]


@pytest.mark.parametrize("name", TASKS)
def test_every_template_samples_with_equal_length(tok, name):
    """All templates: clean and corrupted prompts have the same token length,
    at most 28 tokens, and no prompt has to be redrawn."""
    task = L.load_task(name)
    batches = task.sample(tok, None, 3, np.random.default_rng(11))
    assert [b.template_id for b in batches] == task.template_ids()
    for b in batches:
        _check_batch(tok, task, b, 3)


@pytest.mark.parametrize("name", TASKS)
def test_task_semantics_on_random_templates(tok, name):
    """A random sample of templates per task: the answer sets and the corrupted
    prompt follow the task's rule."""
    task = L.load_task(name)
    d = raw(name)
    pick = np.random.default_rng(5).choice(len(task), size=30, replace=False)
    n = 24
    for b in task.sample(tok, [int(k) for k in sorted(pick)], n, np.random.default_rng(6)):
        _check_batch(tok, task, b, n)
        for i in range(n):
            f, c, w = b.fillers[i], b.correct[i], b.incorrect[i]
            p, pc = b.prompts[i], b.prompts_corrupt[i]
            if name == "ioi":
                io, s = f["IO"], f["S"]
                assert io != s and {f["A"], f["B"]} == {io, s}
                assert (f["order"] == "ABBA") == (f["B"] == s)
                assert c == [one(tok, " " + io)] and w == [one(tok, " " + s)]
                name_re = r"\b(?:%s)\b" % "|".join(d["slots"]["NAME"])
                names = re.findall(name_re, p)
                n_s = names.count(s)  # one in the introduction + the repetitions
                assert names.count(io) == 1 and n_s >= 2 and len(names) == n_s + 1
                abc = f["corrupt"]
                assert len({abc["A"], abc["B"], abc["S"], io, s}) == 5
                assert sorted(re.findall(name_re, pc)) == sorted(
                    [abc["A"], abc["B"]] + [abc["S"]] * (n_s - 1)
                )
            elif name == "greater_than":
                y = int(f["YY"])
                assert 2 <= y <= 98 and f["corrupt"] == {"YY": "01"}
                sfx = [one(tok, f"{k:02d}") for k in range(100)]
                assert c == sfx[y + 1 :] and w == sfx[: y + 1]
                assert p.endswith(f["XX"]) and f["XX"] + f["YY"] in p and f["XX"] + "01" in pc
                assert p.replace(f["XX"] + f["YY"], f["XX"] + "01", 1) == pc
            elif name == "gender_pronoun":
                male = f["NAME"] in d["slots"]["NAME_MALE"]
                assert male == (f["gender"] == "male")
                assert male != (f["NAME"] in d["slots"]["NAME_FEMALE"])
                assert c == [one(tok, " he" if male else " she")]
                assert w == [one(tok, " she" if male else " he")]
                other = f["corrupt"]["NAME"]
                assert other in d["slots"]["NAME_FEMALE" if male else "NAME_MALE"]
                assert p.replace(f["NAME"], other) == pc
            elif name == "sva":
                (role,) = task.template(b.template_id).fields
                cls, sing = f["noun_class"], f["number"] == "singular"
                k = d["slots"][cls + "_SG"].index(f["lemma"])
                assert f[role] == d["slots"][cls + ("_SG" if sing else "_PL")][k]
                assert f["corrupt"][role] == d["slots"][cls + ("_PL" if sing else "_SG")][k]
                assert cls + "_SG" in d["roles"][role]
                sg, pl = [one(tok, v) for v in SG_VERBS], [one(tok, v) for v in PL_VERBS]
                assert (c, w) == ((sg, pl) if sing else (pl, sg))
            else:
                caps, countries = d["slots"]["CAPITAL"], d["slots"]["COUNTRY"]
                assert countries[caps.index(f["CAPITAL"])] == f["COUNTRY"]
                oc, octry = f["corrupt"]["CAPITAL"], f["corrupt"]["COUNTRY"]
                assert oc != f["CAPITAL"] and countries[caps.index(oc)] == octry
                assert c == [tok.encode(" " + f["COUNTRY"])[0]]
                assert w == [tok.encode(" " + octry)[0]]
                assert p.replace(f["CAPITAL"], oc) == pc


def test_both_labels_occur(tok):
    """Order, gender and number are drawn per prompt, not per template."""
    rng = np.random.default_rng(3)
    (b,) = L.load_task("ioi").sample(tok, ["ioi_000"], 64, rng)
    assert {f["order"] for f in b.fillers} == {"ABBA", "BABA"}
    (b,) = L.load_task("gender_pronoun").sample(tok, [0], 64, rng)
    assert {f["gender"] for f in b.fillers} == {"male", "female"}
    (b,) = L.load_task("sva").sample(tok, [0], 64, rng)
    assert {f["number"] for f in b.fillers} == {"singular", "plural"}
    assert {f["noun_class"] for f in b.fillers} == {"PERSON", "THING", "ANIMAL"}


@pytest.mark.parametrize("name", TASKS)
def test_sampling_is_reproducible(tok, name):
    task = L.load_task(name)
    ids = task.template_ids()[::37]
    a = task.sample(tok, ids, 12, np.random.default_rng(123))
    b = task.sample(tok, ids, 12, np.random.default_rng(123))
    c = task.sample(tok, ids, 12, np.random.default_rng(124))
    for x, y in zip(a, b):
        assert x.template_id == y.template_id
        assert np.array_equal(x.tokens, y.tokens)
        assert np.array_equal(x.tokens_corrupt, y.tokens_corrupt)
        assert x.prompts == y.prompts and x.prompts_corrupt == y.prompts_corrupt
        assert x.correct == y.correct and x.incorrect == y.incorrect and x.fillers == y.fillers
    assert any(x.prompts != y.prompts for x, y in zip(a, c))
    # an integer seed is the same as a generator with that seed
    d = task.sample(tok, ids, 12, 123)
    assert all(x.prompts == y.prompts for x, y in zip(a, d))
    # a template's prompts do not depend on the other templates of the call,
    # and a fresh task object (no memoised tables) gives the same prompts
    (e,) = L.load_task(name).sample(tok, [ids[-1]], 12, np.random.default_rng(123))
    assert e.prompts == a[-1].prompts and np.array_equal(e.tokens, a[-1].tokens)
    # consecutive calls with one generator give different prompts
    g = np.random.default_rng(9)
    (p1,), (p2,) = task.sample(tok, [ids[0]], 12, g), task.sample(tok, [ids[0]], 12, g)
    assert p1.prompts != p2.prompts
    with pytest.raises(TypeError):
        task.sample(tok, ids, 4, None)


def test_prepend_bos_and_empty_batch(tok):
    task = L.load_task("capital_country")
    (a,) = task.sample(tok, [3], 5, 0)
    (b,) = task.sample(tok, [3], 5, 0, prepend_bos=True)
    assert b.T == a.T + 1
    assert np.all(b.tokens[:, 0] == tok.bos_token_id)
    assert np.all(b.tokens_corrupt[:, 0] == tok.bos_token_id)
    assert np.array_equal(b.tokens[:, 1:], a.tokens)
    assert np.array_equal(b.tokens_corrupt[:, 1:], a.tokens_corrupt)
    (e,) = task.sample(tok, [3], 0, 0)
    assert e.tokens.shape == (0, a.T) and e.prompts == []


def test_unequal_lengths_are_resampled(tok, tmp_path):
    """A filler with a different token count is redrawn (bounded retries)."""
    d = raw("ioi")
    assert len(tok.encode(" planetarium")) > 1
    d["slots"]["PLACE"] = ["store", "planetarium", "school", "office"]
    d["templates"] = d["templates"][:3]
    with open(tmp_path / "ioi.json", "w") as f:
        json.dump(d, f)
    task = L.load_task("ioi", str(tmp_path))
    (b,) = task.sample(tok, [0], 60, 1)
    assert b.n == 60 and b.n_rejected > 0
    assert all("planetarium" not in p for p in b.prompts)
    assert {len(tok.encode(p)) for p in b.prompts + b.prompts_corrupt} == {b.T}
    with pytest.raises(RuntimeError, match="equal-length"):
        task.sample(tok, [0], 60, 1, max_tries=1)


def test_screening_results(tmp_path):
    """results/tasks/<task>_screen.json, if present, is consistent with the
    task files and leaves at least 150 templates per task."""
    for name in TASKS:
        task = L.load_task(name)
        if not os.path.exists(task.screen_path()):
            pytest.skip("screening results not present (run scripts/screen_tasks.py)")
        with open(task.screen_path()) as f:
            screen = json.load(f)
        assert screen["task"] == name and screen["model"] == "gpt2"
        assert set(screen["templates"]) == set(task.template_ids())
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # a stale screen file would warn
            ok = task.screened()
        assert ok == [k for k in task.template_ids() if screen["templates"][k]["ok"]]
        assert len(ok) >= 150 and screen["summary"]["n_ok"] == len(ok)
        assert set(task.screened(0.9)) <= set(ok) <= set(task.screened(0.0))
        assert task.screened(1.01) == []
        for row in screen["templates"].values():
            assert row["n"] == screen["n_per_template"] and row["n_tokens"] <= MAX_TOKENS
            assert row["ok"] == (row["accuracy"] >= screen["min_accuracy"] and row["length_ok"])
        # without a screening file: a warning, and every template is returned
        with pytest.warns(UserWarning, match="not found"):
            assert task.screened(results_dir=str(tmp_path)) == task.template_ids()


# ---------------------------------------------------------------------------
# 4. model test (skipped unless PSF_RUN_GPU_TESTS=1)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("PSF_RUN_GPU_TESTS") != "1",
    reason="needs GPT-2 small; set PSF_RUN_GPU_TESTS=1 (device: PSF_TEST_DEVICE, default cpu)",
)
def test_gpt2_small_solves_screened_templates(tok):
    torch = pytest.importorskip("torch")
    from transformers import GPT2LMHeadModel

    device = torch.device(os.environ.get("PSF_TEST_DEVICE", "cpu"))
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    for name in TASKS:
        task = L.load_task(name)
        ids = task.screened()[::40]
        for b in task.sample(tok, ids, 16, 0):
            with torch.no_grad():
                toks = torch.as_tensor(np.concatenate([b.tokens, b.tokens_corrupt]), device=device)
                logits = model(toks).logits[:, -1].float()
            ld = L.logit_diff_torch(logits[: b.n], b).cpu().numpy()
            ld_c = L.logit_diff_torch(logits[b.n :], b).cpu().numpy()
            assert np.allclose(ld, L.logit_diff(logits[: b.n].cpu().numpy(), b), atol=1e-3)
            assert np.mean(ld > 0) >= 0.6, (b.template_id, ld)
            assert ld.mean() > ld_c.mean(), b.template_id

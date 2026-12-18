"""Template pools for five next-token tasks, with a reproducible prompt sampler.

The unit of replication in this module is the **template** (a sentence frame
with slots), not the prompt.  Each task ships as ``data/tasks/<name>.json``
with a few hundred hand-written templates; two prompts drawn from the same
template differ only in their slot fillers.  The five tasks follow the GPT-2
small suite of the edge-attribution-patching literature:

``ioi``
    indirect object identification -- answer with the non-repeated name;
``greater_than``
    complete the second year of a span with a two-digit suffix larger than the
    suffix of the first year;
``gender_pronoun``
    continue with the subject pronoun that matches a first name;
``sva``
    subject-verb agreement -- continue with a verb form that agrees in number
    with a noun subject;
``capital_country``
    name the country of a capital city.

For every task a *clean* prompt comes with a *corrupted* twin generated from
the same template and the same non-critical fillers.  Both have exactly the
same number of tokens and differ only at the positions of the critical
filler(s), so activations can be patched position by position, and the answer
is always read at the last token position.

Typical use::

    from transformers import GPT2TokenizerFast
    import numpy as np
    from psf.lmtasks import load_task, logit_diff

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    task = load_task("greater_than")
    ids = task.screened()                       # templates GPT-2 small solves
    batches = task.sample(tok, ids, 64, np.random.default_rng(0))
    b = batches[0]
    b.tokens, b.tokens_corrupt                  # (64, T) int64 arrays, same T
    # logits_last: (64, vocab) array of last-position logits of some model
    # ld = logit_diff(logits_last, b)           # (64,) logsumexp difference

Conventions that matter downstream:

* Prompts are tokenised **without** a beginning-of-sequence token, exactly as
  in :mod:`psf.ioi` (pass ``prepend_bos=True`` to :meth:`LMTask.sample` to
  change that).  GPT-2 reads the content of position 0 poorly when there is no
  BOS token, so no template starts with a slot: position 0 is always fixed
  text.  This also keeps every filler in its "leading space" form, in which all
  fillers shipped with the tasks are single GPT-2 tokens.
* The score of a prompt is ``logsumexp(logits[correct]) -
  logsumexp(logits[incorrect])``; for singleton answer sets this is the usual
  logit difference.
* Only numpy is needed to import this module.  ``torch`` is imported lazily by
  :func:`logit_diff_torch`; a tokenizer is always passed in by the caller.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import string
import warnings
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence, Union

import numpy as np

__all__ = [
    "TASK_NAMES",
    "Template",
    "TemplateBatch",
    "LMTask",
    "load_task",
    "logit_diff",
    "logit_diff_torch",
    "padded_answers",
]

TASK_NAMES = ("ioi", "greater_than", "gender_pronoun", "sva", "capital_country")

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_DATA_DIR = os.path.join(_REPO_ROOT, "data", "tasks")
_SCREEN_DIR = os.path.join(_REPO_ROOT, "results", "tasks")

# number of candidate prompts used to determine a template's token length
_N_PROBE = 32


# ---------------------------------------------------------------------------
# containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Template:
    """One sentence frame.

    ``text`` is a :meth:`str.format` pattern such as
    ``"Then, {A} and {B} went to the {PLACE}. {S} gave a {OBJECT} to"``;
    ``fields`` lists its placeholders in order of appearance (with repeats);
    ``family`` is a short tag for the syntactic type of the frame.
    """

    id: str
    index: int
    text: str
    family: str
    fields: tuple[str, ...]


@dataclass
class TemplateBatch:
    """``n`` prompts drawn from one template, with their corrupted twins.

    Attributes
    ----------
    template_id, template_index, family
        Identify the template (``template_index`` is its position in the task
        file).
    tokens, tokens_corrupt
        ``(n, T)`` int64 arrays of token ids; the same ``T`` for both, and row
        ``i`` of ``tokens_corrupt`` is the corrupted twin of row ``i`` of
        ``tokens``.  The two rows differ only at the critical filler positions.
    correct, incorrect
        Lists of ``n`` lists of token ids: the answer sets of each *clean*
        prompt.  They are non-empty and disjoint.
    prompts, prompts_corrupt
        The prompt strings (for debugging and for the paper's examples).
    fillers
        One dict per prompt with the slot values that were drawn, the task
        label (e.g. ``order`` for IOI, ``gender``, ``number``) and, under the
        key ``"corrupt"``, the values that differ in the corrupted prompt.
    n_rejected
        Number of candidate prompts that were discarded and redrawn because
        they violated the token-length/alignment constraint.  Zero for the
        fillers shipped with the tasks and the GPT-2 tokenizer.
    """

    template_id: str
    template_index: int
    family: str
    tokens: np.ndarray
    tokens_corrupt: np.ndarray
    correct: list
    incorrect: list
    prompts: list
    prompts_corrupt: list
    fillers: list = field(default_factory=list)
    n_rejected: int = 0

    @property
    def n(self) -> int:
        """Number of prompts."""
        return int(self.tokens.shape[0])

    @property
    def T(self) -> int:
        """Number of tokens per prompt."""
        return int(self.tokens.shape[1])

    def __len__(self) -> int:
        return self.n


@dataclass
class _Draw:
    """One candidate prompt before tokenisation (internal)."""

    clean: dict
    corrupt: dict
    correct: list
    incorrect: list
    meta: dict


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _parse_fields(text: str) -> tuple[str, ...]:
    """Placeholders of a ``str.format`` pattern, in order, with repeats."""
    out = []
    for _, name, spec, conv in string.Formatter().parse(text):
        if name is None:
            continue
        if spec or conv or not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
            raise ValueError(f"bad placeholder {{{name}}} in template {text!r}")
        out.append(name)
    return tuple(out)


def _encode_batch(tokenizer, texts: Sequence[str]) -> list:
    """Token ids of several strings, without padding or special tokens."""
    if not texts:
        return []
    try:
        ids = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    except TypeError:  # a tokenizer without the batch call interface
        ids = [tokenizer.encode(t) for t in texts]
    return [list(map(int, x)) for x in ids]


def _single_token(tokenizer, text: str) -> Optional[int]:
    """The id of ``text`` if it is exactly one token, else ``None``."""
    ids = _encode_batch(tokenizer, [text])[0]
    return ids[0] if len(ids) == 1 else None


def _first_token(tokenizer, text: str) -> int:
    return _encode_batch(tokenizer, [text])[0][0]


def _as_generator(rng) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool):
        return np.random.default_rng(int(rng))
    raise TypeError("rng must be a numpy.random.Generator or an integer seed")


def _content_sha256(spec: dict) -> str:
    """Hash of the parts of a task file that determine the prompts (task name,
    slots, roles and templates); descriptions and notes can change freely."""
    core = {k: spec.get(k) for k in ("task", "slots", "roles", "templates")}
    blob = json.dumps(core, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("ascii")).hexdigest()


# ---------------------------------------------------------------------------
# the task class
# ---------------------------------------------------------------------------


class LMTask:
    """A task: a pool of templates, slot fillers, and a prompt sampler.

    Instances are created by :func:`load_task`.  The public attributes mirror
    the task file: ``name``, ``description``, ``answer_rule``, ``slots``
    (``{slot: [filler, ...]}``), ``roles`` (``{placeholder: [slot, ...]}`` for
    placeholders that are filled from one or several slots according to the
    task's rule, e.g. ``{"A": ["NAME"]}``), ``notes`` (provenance remarks, a
    list of strings) and ``templates`` (a list of :class:`Template`).
    ``content_sha256`` identifies the slots, roles and templates; the screening
    file records it so that stale screening results can be detected.

    Treat a loaded task as immutable.  The token ids of the fillers and the
    token length of each template are computed once per tokenizer object and
    memoised on the instance (there is no module-level state), so edits to
    ``slots`` after the first call of :meth:`sample` would be ignored.
    """

    #: placeholders whose filler differs between the clean and corrupted prompt
    critical: tuple = ()
    #: slots that the task's own rule fills (never filled as ordinary slots)
    reserved: tuple = ()

    def __init__(self, spec: dict, path: str):
        self.path = path
        self.name: str = spec["task"]
        self.description: str = spec["description"]
        self.answer_rule: str = spec["answer_rule"]
        self.slots: dict = {k: list(v) for k, v in spec["slots"].items()}
        self.roles: dict = {k: list(v) for k, v in spec.get("roles", {}).items()}
        self.notes: list = list(spec.get("notes", []))
        self.content_sha256: str = _content_sha256(spec)
        self.templates: list = []
        self._by_id: dict = {}
        self._memo: Optional[dict] = None  # tokenizer-dependent tables, see _prepared
        for i, t in enumerate(spec["templates"]):
            tmpl = Template(
                id=t["id"], index=i, text=t["text"], family=t["family"],
                fields=_parse_fields(t["text"]),
            )
            if tmpl.id in self._by_id:
                raise ValueError(f"{self.name}: duplicate template id {tmpl.id}")
            self._by_id[tmpl.id] = tmpl
            self.templates.append(tmpl)
        self._validate()

    # -- description -----------------------------------------------------------

    def __repr__(self) -> str:
        return f"LMTask({self.name!r}, {len(self.templates)} templates)"

    def __len__(self) -> int:
        return len(self.templates)

    def template_ids(self) -> list:
        """All template ids, in file order."""
        return [t.id for t in self.templates]

    def template(self, key: Union[str, int, Template]) -> Template:
        """Look a template up by id (``"ioi_003"``) or by index (``3``)."""
        if isinstance(key, Template):
            return key
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            return self.templates[int(key)]
        try:
            return self._by_id[key]
        except KeyError:
            raise KeyError(f"{self.name}: unknown template {key!r}") from None

    def families(self) -> dict:
        """``{family: [template id, ...]}`` in file order."""
        out: dict = {}
        for t in self.templates:
            out.setdefault(t.family, []).append(t.id)
        return out

    # -- validation ------------------------------------------------------------

    def _validate(self) -> None:
        """Structural checks that need no tokenizer."""
        if not self.templates:
            raise ValueError(f"{self.name}: no templates")
        for slot, fillers in self.slots.items():
            if not fillers or len(set(fillers)) != len(fillers):
                raise ValueError(f"{self.name}: slot {slot} is empty or has duplicates")
        for role, slots in self.roles.items():
            missing = [s for s in slots if s not in self.slots]
            if missing or not slots:
                raise ValueError(f"{self.name}: role {role} refers to unknown slots {missing}")
        seen_text: dict = {}
        for t in self.templates:
            if not t.family:
                raise ValueError(f"{t.id}: empty family tag")
            for f in t.fields:
                if f not in self.slots and f not in self.roles:
                    raise ValueError(f"{t.id}: placeholder {{{f}}} is neither a slot nor a role")
            if t.text.startswith("{") or t.text != t.text.strip():
                raise ValueError(
                    f"{t.id}: a template must start with fixed text and must not "
                    "start or end with white space"
                )
            if t.text in seen_text:
                raise ValueError(f"{t.id}: same text as {seen_text[t.text]}")
            seen_text[t.text] = t.id
            self._validate_template(t)

    def _validate_template(self, t: Template) -> None:
        """Task-specific structural check of one template."""
        raise NotImplementedError

    # -- hooks implemented by the five tasks -------------------------------------

    def _prepare(self, tokenizer) -> dict:
        """Tokenizer-dependent tables (token ids of fillers and answers)."""
        raise NotImplementedError

    def _prepared(self, tokenizer) -> dict:
        """:meth:`_prepare` memoised for the most recently used tokenizer.

        The memo holds a reference to the tokenizer and is keyed by object
        identity, so a different tokenizer object always triggers a rebuild.
        It also stores the template lengths found by
        :meth:`_reference_length` under the key ``"length"``.
        """
        memo = self._memo
        if memo is None or memo["tokenizer"] is not tokenizer:
            memo = {"tokenizer": tokenizer, "prep": self._prepare(tokenizer), "length": {}}
            self._memo = memo
        return memo

    def _draw(self, t: Template, rng: np.random.Generator, prep: dict) -> _Draw:
        """Draw the fillers of one prompt and of its corrupted twin."""
        raise NotImplementedError

    def _check(self, a: list, b: list, draw: _Draw, prep: dict) -> bool:
        """Extra task-specific test on the clean (``a``) and corrupted (``b``)
        token ids of a candidate prompt."""
        return True

    # -- sampling --------------------------------------------------------------

    def _plain(self, t: Template, rng: np.random.Generator) -> dict:
        """Uniform fillers for the non-critical slots of ``t`` (in order of
        first appearance)."""
        out: dict = {}
        for f in t.fields:
            if f in out or f in self.roles or f in self.critical or f in self.reserved:
                continue
            fillers = self.slots[f]
            out[f] = fillers[int(rng.integers(len(fillers)))]
        return out

    def _n_critical(self, t: Template) -> int:
        """Number of token positions at which clean and corrupted must differ."""
        return sum(1 for f in t.fields if f in self.critical)

    def _aligned(self, a: list, b: list, t: Template, draw: _Draw, prep: dict) -> bool:
        if len(a) != len(b):
            return False
        if sum(x != y for x, y in zip(a, b)) != self._n_critical(t):
            return False
        return self._check(a, b, draw, prep)

    def _candidates(self, tokenizer, t: Template, rng, prep: dict, m: int):
        """``m`` candidate prompts with token ids and an alignment flag."""
        draws = [self._draw(t, rng, prep) for _ in range(m)]
        clean = [t.text.format(**d.clean) for d in draws]
        corrupt = [t.text.format(**d.corrupt) for d in draws]
        ids = _encode_batch(tokenizer, clean + corrupt)
        out = []
        for i, d in enumerate(draws):
            a, b = ids[i], ids[m + i]
            out.append((d, clean[i], corrupt[i], a, b, self._aligned(a, b, t, d, prep)))
        return out

    def _reference_length(self, tokenizer, t: Template, prep: dict) -> int:
        """The token length of template ``t``.

        All prompts of a template must have the same length.  With the fillers
        shipped in the task files every candidate has the same length anyway;
        to stay well defined for other fillers or tokenizers the length is
        fixed as the most common length among ``_N_PROBE`` candidates drawn
        from a private, template-specific random stream (so it does not depend
        on the caller's generator).  The result is memoised per tokenizer.
        """
        memo = self._memo
        if memo is not None and memo["tokenizer"] is tokenizer and t.index in memo["length"]:
            return memo["length"][t.index]
        probe = np.random.default_rng([20240611, t.index])
        lengths = [
            len(a) for _, _, _, a, _, ok in self._candidates(tokenizer, t, probe, prep, _N_PROBE)
            if ok
        ]
        if not lengths:
            raise RuntimeError(
                f"{t.id}: no candidate prompt satisfies the equal-length constraint; "
                "check the template and its fillers"
            )
        values, counts = np.unique(lengths, return_counts=True)
        length = int(values[np.argmax(counts)])  # ties -> the shortest
        if memo is not None and memo["tokenizer"] is tokenizer:
            memo["length"][t.index] = length
        return length

    def _sample_template(
        self, tokenizer, t: Template, n: int, rng, prep: dict, prepend_bos: bool,
        max_tries: int,
    ) -> TemplateBatch:
        T = self._reference_length(tokenizer, t, prep)
        rows, n_rejected, n_drawn = [], 0, 0
        budget = max_tries * max(n, 1)
        while len(rows) < n:
            m = n - len(rows)
            if n_drawn + m > budget:
                raise RuntimeError(
                    f"{t.id}: only {len(rows)} of {n} prompts satisfied the equal-length "
                    f"constraint after {n_drawn} draws (max_tries={max_tries})"
                )
            for d, p, pc, a, b, ok in self._candidates(tokenizer, t, rng, prep, m):
                if ok and len(a) == T:
                    rows.append((d, p, pc, a, b))
                else:
                    n_rejected += 1
            n_drawn += m
        tokens = np.array([r[3] for r in rows], dtype=np.int64).reshape(n, T)
        tokens_c = np.array([r[4] for r in rows], dtype=np.int64).reshape(n, T)
        if prepend_bos:
            bos = getattr(tokenizer, "bos_token_id", None)
            if bos is None:
                raise ValueError("prepend_bos=True but the tokenizer has no bos_token_id")
            col = np.full((n, 1), int(bos), dtype=np.int64)
            tokens = np.concatenate([col, tokens], axis=1)
            tokens_c = np.concatenate([col, tokens_c], axis=1)
        fillers = []
        for d, *_ in rows:
            meta = dict(d.clean)
            meta.update(d.meta)
            fillers.append(meta)
        return TemplateBatch(
            template_id=t.id,
            template_index=t.index,
            family=t.family,
            tokens=tokens,
            tokens_corrupt=tokens_c,
            correct=[list(r[0].correct) for r in rows],
            incorrect=[list(r[0].incorrect) for r in rows],
            prompts=[r[1] for r in rows],
            prompts_corrupt=[r[2] for r in rows],
            fillers=fillers,
            n_rejected=n_rejected,
        )

    def sample(
        self,
        tokenizer,
        template_ids: Optional[Iterable] = None,
        n_per_template: int = 32,
        rng: Union[np.random.Generator, int, None] = None,
        *,
        prepend_bos: bool = False,
        max_tries: int = 20,
    ) -> list:
        """Draw ``n_per_template`` prompts from each requested template.

        Parameters
        ----------
        tokenizer
            A HuggingFace tokenizer (``GPT2TokenizerFast.from_pretrained("gpt2")``
            for the shipped fillers).  Fillers that are not single tokens for
            this tokenizer are dropped, so other tokenizers work as long as
            enough fillers survive.
        template_ids
            Template ids (or integer indices); ``None`` means every template.
            One :class:`TemplateBatch` is returned per entry, in this order.
        n_per_template
            Number of prompts per template.  Prompts are drawn independently,
            with replacement, from the template's filler distribution.
        rng
            A :class:`numpy.random.Generator` (or an integer seed).  Sampling is
            reproducible: exactly one integer is drawn from ``rng`` per call and
            the prompts of template ``k`` come from a child stream seeded by
            that integer and ``k``.  Hence a template's prompts depend only on
            the state of ``rng`` and on ``n_per_template``, not on which other
            templates are requested in the same call.
        prepend_bos
            Prepend the tokenizer's BOS id to every row (default: no BOS, as in
            :mod:`psf.ioi`).  The screening results shipped with the repository
            were computed without BOS.
        max_tries
            Bound on redraws: at most ``max_tries * n_per_template`` candidate
            prompts are drawn per template before a ``RuntimeError`` is raised.
            A candidate is redrawn when clean and corrupted prompts differ in
            length, differ at a non-critical position, or do not have the
            template's token length.

        Returns
        -------
        list of TemplateBatch
        """
        if rng is None:
            raise TypeError("rng is required: pass a numpy Generator or an integer seed")
        rng = _as_generator(rng)
        n = int(n_per_template)
        if n < 0:
            raise ValueError("n_per_template must be non-negative")
        if template_ids is None:
            tmpls = list(self.templates)
        else:
            if isinstance(template_ids, (str, int, np.integer, Template)):
                template_ids = [template_ids]
            tmpls = [self.template(k) for k in template_ids]
        base = int(rng.integers(0, 2**62))
        prep = self._prepared(tokenizer)["prep"]
        out = []
        for t in tmpls:
            child = np.random.default_rng([base, t.index])
            out.append(
                self._sample_template(tokenizer, t, n, child, prep, prepend_bos, max_tries)
            )
        return out

    # -- screening results -------------------------------------------------------

    def screen_path(self, results_dir: Optional[str] = None) -> str:
        """Path of the screening file ``results/tasks/<name>_screen.json``."""
        return os.path.join(results_dir or _SCREEN_DIR, f"{self.name}_screen.json")

    def screened(self, min_accuracy: float = 0.75, *, results_dir: Optional[str] = None) -> list:
        """Ids of the templates that passed the GPT-2 small screen.

        Reads ``results/tasks/<name>_screen.json`` (written by
        ``scripts/screen_tasks.py``) and returns, in file order, the templates
        whose clean-prompt accuracy is at least ``min_accuracy`` and for which
        the equal-length constraint held (``length_ok``).  With the default
        threshold this is the set flagged ``"ok"`` by the screen.

        If the screening file does not exist a warning is issued and *all*
        template ids are returned.  A warning is also issued when the file was
        computed from different slots or templates than the ones loaded
        (``content_sha256``); templates that are not in the screening file are
        never returned.
        """
        path = self.screen_path(results_dir)
        if not os.path.exists(path):
            warnings.warn(
                f"{path} not found: returning all {len(self.templates)} templates of "
                f"{self.name!r} unscreened (run scripts/screen_tasks.py)",
                stacklevel=2,
            )
            return self.template_ids()
        with open(path) as f:
            screen = json.load(f)
        sha = screen.get("task_sha256")
        if sha is not None and sha != self.content_sha256:
            warnings.warn(
                f"{path} was computed from different slots or templates than {self.path}; "
                "re-run scripts/screen_tasks.py",
                stacklevel=2,
            )
        rows = screen["templates"]
        out = []
        for t in self.templates:
            r = rows.get(t.id)
            if r is None:
                continue
            if r.get("length_ok", False) and r.get("accuracy", -1.0) >= min_accuracy:
                out.append(t.id)
        return out


# ---------------------------------------------------------------------------
# the five tasks
# ---------------------------------------------------------------------------


def _single_token_table(tokenizer, fillers: Sequence[str]) -> dict:
    """``{filler: token id}`` for the fillers that are one token after a space."""
    ids = _encode_batch(tokenizer, [" " + f for f in fillers])
    return {f: x[0] for f, x in zip(fillers, ids) if len(x) == 1}


class _IOI(LMTask):
    """Indirect object identification.

    Placeholders ``{A}`` and ``{B}`` are the first and second name of the
    introduction, ``{S}`` is the repeated subject.  Per prompt, two distinct
    names (IO, S) are drawn and the order is chosen at random: ``ABBA`` puts
    the subject second (A=IO, B=S), ``BABA`` puts it first (A=S, B=IO).  The
    corrupted prompt fills A, B and S with three further distinct names (the
    "ABC" prompts of Wang et al., 2023), none of which is IO or S.
    """

    critical = ("A", "B", "S")

    def _validate_template(self, t: Template) -> None:
        f = t.fields
        if f.count("A") != 1 or f.count("B") != 1 or f.count("S") < 1:
            raise ValueError(f"{t.id}: need exactly one {{A}}, one {{B}} and at least one {{S}}")
        if not (f.index("A") < f.index("B") < f.index("S")):
            raise ValueError(f"{t.id}: placeholders must appear in the order A, B, S")
        if t.text.endswith("}"):
            raise ValueError(f"{t.id}: the frame must end with fixed text")

    def _prepare(self, tokenizer) -> dict:
        table = _single_token_table(tokenizer, self.slots["NAME"])
        names = [nm for nm in self.slots["NAME"] if nm in table]
        if len(names) < 5:
            raise RuntimeError("ioi: fewer than five single-token names for this tokenizer")
        return {"names": names, "tok": table}

    def _draw(self, t, rng, prep):
        names = prep["names"]
        # five distinct names: IO, S, and the three names of the corrupted prompt
        io, s, *c = (names[int(k)] for k in rng.choice(len(names), size=5, replace=False))
        order = "ABBA" if rng.integers(2) == 0 else "BABA"
        a, b = (io, s) if order == "ABBA" else (s, io)
        plain = self._plain(t, rng)
        clean = dict(plain, A=a, B=b, S=s)
        corrupt = dict(plain, A=c[0], B=c[1], S=c[2])
        meta = {"IO": io, "order": order, "corrupt": {"A": c[0], "B": c[1], "S": c[2]}}
        return _Draw(clean, corrupt, [prep["tok"][io]], [prep["tok"][s]], meta)


class _GreaterThan(LMTask):
    """Greater-than on years.

    A frame contains the four-digit year ``{XX}{YY}`` and ends with the century
    ``{XX}`` of a later year.  Only (XX, YY) pairs are used for which the year
    is tokenised as century + two-digit suffix, both after a space and without
    one, and for which the same holds for the corrupted year ``XX01``.
    """

    critical = ("YY",)
    reserved = ("XX", "YY")
    corrupt_suffix = "01"

    def _validate_template(self, t: Template) -> None:
        if t.text.count("{XX}{YY}") != 1 or t.fields.count("YY") != 1:
            raise ValueError(f"{t.id}: need exactly one {{XX}}{{YY}}")
        if not t.text.endswith("{XX}") or t.fields.count("XX") != 2:
            raise ValueError(f"{t.id}: the frame must end with the second {{XX}}")
        if t.text.endswith("{YY}{XX}") or t.text[t.text.rindex("{XX}") - 1].isalnum():
            raise ValueError(f"{t.id}: the final {{XX}} must not be glued to a word or number")

    def _prepare(self, tokenizer) -> dict:
        cs = self.corrupt_suffix
        sfx = [f"{y:02d}" for y in range(100)]
        cents, yys = list(self.slots["XX"]), list(self.slots["YY"])
        texts = list(sfx)
        for xx in cents:
            texts += [" " + xx, xx, " " + xx + cs, xx + cs]
            for yy in yys:
                texts += [" " + xx + yy, xx + yy]
        enc = _encode_batch(tokenizer, texts)
        if any(len(e) != 1 for e in enc[:100]) or len({e[0] for e in enc[:100]}) != 100:
            raise RuntimeError("greater_than: '00'..'99' are not 100 distinct single tokens")
        order = [e[0] for e in enc[:100]]
        suffix = dict(zip(sfx, order))
        pairs, century = [], {}
        k = 100
        for xx in cents:
            block = enc[k : k + 4 + 2 * len(yys)]
            k += 4 + 2 * len(yys)
            if len(block[0]) != 1 or len(block[1]) != 1:
                continue  # the century itself is not a single token
            sp, bare = block[0][0], block[1][0]
            if block[2] != [sp, suffix[cs]] or block[3] != [bare, suffix[cs]]:
                continue  # the corrupted year XX01 is not century + suffix
            century[xx] = (sp, bare)
            for i, yy in enumerate(yys):
                if block[4 + 2 * i] == [sp, suffix[yy]] and block[5 + 2 * i] == [bare, suffix[yy]]:
                    pairs.append((xx, yy))
        if not pairs:
            raise RuntimeError("greater_than: no year is tokenised as century + suffix")
        return {"pairs": pairs, "suffix": suffix, "order": order, "century": century}

    def valid_years(self, tokenizer) -> list:
        """The ``(XX, YY)`` pairs that can be sampled with this tokenizer."""
        return list(self._prepared(tokenizer)["prep"]["pairs"])

    def _draw(self, t, rng, prep):
        xx, yy = prep["pairs"][int(rng.integers(len(prep["pairs"])))]
        plain = self._plain(t, rng)
        y = int(yy)
        clean = dict(plain, XX=xx, YY=yy)
        corrupt = dict(plain, XX=xx, YY=self.corrupt_suffix)
        meta = {"corrupt": {"YY": self.corrupt_suffix}}
        return _Draw(clean, corrupt, prep["order"][y + 1:], prep["order"][: y + 1], meta)

    def _check(self, a, b, draw, prep):
        xx, yy = draw.clean["XX"], draw.clean["YY"]
        diff = [k for k in range(len(a)) if a[k] != b[k]]
        if len(diff) != 1:
            return False
        k = diff[0]
        return (
            a[k] == prep["suffix"][yy]
            and b[k] == prep["suffix"][self.corrupt_suffix]
            and a[-1] in prep["century"][xx]
            and k >= 1
            and a[k - 1] in prep["century"][xx]
        )


class _GenderPronoun(LMTask):
    """Gendered pronoun.

    ``{NAME}`` is filled with a male or a female first name (probability one
    half each); the corrupted prompt uses a name of the opposite gender.
    """

    critical = ("NAME",)
    pronoun = {"male": " he", "female": " she"}

    def _validate_template(self, t: Template) -> None:
        if t.fields.count("NAME") < 1:
            raise ValueError(f"{t.id}: need a {{NAME}} placeholder")
        if t.text.endswith("}"):
            raise ValueError(f"{t.id}: the frame must end with fixed text")

    def _prepare(self, tokenizer) -> dict:
        names, pron = {}, {}
        for g in ("male", "female"):
            slot = self.slots["NAME_" + g.upper()]
            table = _single_token_table(tokenizer, slot)
            names[g] = [nm for nm in slot if nm in table]
            if len(names[g]) < 2:
                raise RuntimeError(f"gender_pronoun: too few single-token {g} names")
            pron[g] = _single_token(tokenizer, self.pronoun[g])
            if pron[g] is None:
                raise RuntimeError(f"gender_pronoun: {self.pronoun[g]!r} is not a single token")
        return {"names": names, "pron": pron}

    def _draw(self, t, rng, prep):
        g, h = ("male", "female") if rng.integers(2) == 0 else ("female", "male")
        name = prep["names"][g][int(rng.integers(len(prep["names"][g])))]
        other = prep["names"][h][int(rng.integers(len(prep["names"][h])))]
        plain = self._plain(t, rng)
        meta = {"gender": g, "corrupt": {"NAME": other}}
        return _Draw(
            dict(plain, NAME=name), dict(plain, NAME=other),
            [prep["pron"][g]], [prep["pron"][h]], meta,
        )


class _SVA(LMTask):
    """Subject-verb agreement.

    A noun placeholder (``{NOUN}``, ``{PERSON}``, ``{THING}`` or ``{ANIMAL}``)
    is filled with the singular or the plural form (probability one half each)
    of a noun drawn uniformly from the role's noun classes; the corrupted
    prompt uses the other number of the same noun.  Slots come in aligned pairs
    ``<CLASS>_SG`` / ``<CLASS>_PL``.
    """

    verbs = {
        "singular": (" is", " was", " has", " does"),
        "plural": (" are", " were", " have", " do"),
    }

    @property
    def critical(self):  # every role is a noun placeholder
        return tuple(self.roles)

    def _classes(self, role: str) -> list:
        return sorted({s.rsplit("_", 1)[0] for s in self.roles[role]},
                      key=lambda c: list(self.slots).index(c + "_SG"))

    def _validate(self) -> None:
        for slot in self.slots:
            cls, _, num = slot.rpartition("_")
            if num not in ("SG", "PL") or not cls:
                raise ValueError(f"sva: slot {slot} is not of the form <CLASS>_SG / <CLASS>_PL")
            other = cls + ("_PL" if num == "SG" else "_SG")
            if other not in self.slots or len(self.slots[other]) != len(self.slots[slot]):
                raise ValueError(f"sva: slots {slot} and {other} must be aligned lists")
        for role, slots in self.roles.items():
            for cls in {s.rsplit("_", 1)[0] for s in slots}:
                if cls + "_SG" not in slots or cls + "_PL" not in slots:
                    raise ValueError(f"sva: role {role} must list both forms of class {cls}")
        super()._validate()

    def _validate_template(self, t: Template) -> None:
        if len(t.fields) != 1 or t.fields[0] not in self.roles:
            raise ValueError(f"{t.id}: need exactly one noun placeholder and no other slot")

    def _prepare(self, tokenizer) -> dict:
        nouns = {}
        for slot in self.slots:
            if not slot.endswith("_SG"):
                continue
            cls = slot[:-3]
            sg, pl = self.slots[cls + "_SG"], self.slots[cls + "_PL"]
            tsg, tpl = _single_token_table(tokenizer, sg), _single_token_table(tokenizer, pl)
            nouns[cls] = [(a, b) for a, b in zip(sg, pl) if a in tsg and b in tpl]
        pools = {}
        for role in self.roles:
            pools[role] = [(cls, p) for cls in self._classes(role) for p in nouns[cls]]
            if len(pools[role]) < 2:
                raise RuntimeError(f"sva: too few single-token nouns for role {role}")
        verbs = {}
        for num, forms in self.verbs.items():
            ids = [_single_token(tokenizer, v) for v in forms]
            if any(i is None for i in ids):
                raise RuntimeError(f"sva: a {num} verb form is not a single token")
            verbs[num] = ids
        return {"pools": pools, "verbs": verbs}

    def _draw(self, t, rng, prep):
        role = t.fields[0]
        pool = prep["pools"][role]
        cls, (sg, pl) = pool[int(rng.integers(len(pool)))]
        number, other = ("singular", "plural") if rng.integers(2) == 0 else ("plural", "singular")
        noun, twin = (sg, pl) if number == "singular" else (pl, sg)
        meta = {"number": number, "lemma": sg, "noun_class": cls, "corrupt": {role: twin}}
        return _Draw(
            {role: noun}, {role: twin},
            list(prep["verbs"][number]), list(prep["verbs"][other]), meta,
        )


class _CapitalCountry(LMTask):
    """Capital -> country.

    ``CAPITAL`` and ``COUNTRY`` are aligned slots.  A prompt mentions capital
    ``i``; the corrupted prompt mentions a different capital ``j``.  The correct
    token is the first token of country ``i`` and the incorrect token the first
    token of country ``j`` (both after a space).
    """

    critical = ("CAPITAL",)
    reserved = ("CAPITAL", "COUNTRY")

    def _validate(self) -> None:
        if len(self.slots.get("CAPITAL", [])) != len(self.slots.get("COUNTRY", [])):
            raise ValueError("capital_country: CAPITAL and COUNTRY must be aligned lists")
        super()._validate()

    def _validate_template(self, t: Template) -> None:
        if t.fields.count("CAPITAL") < 1 or "COUNTRY" in t.fields:
            raise ValueError(f"{t.id}: need {{CAPITAL}} and no {{COUNTRY}}")
        if t.text.endswith("}"):
            raise ValueError(f"{t.id}: the frame must end with fixed text")

    def _prepare(self, tokenizer) -> dict:
        caps = _single_token_table(tokenizer, self.slots["CAPITAL"])
        pairs = []
        for cap, country in zip(self.slots["CAPITAL"], self.slots["COUNTRY"]):
            if cap in caps:
                pairs.append((cap, country, _first_token(tokenizer, " " + country)))
        first = [p[2] for p in pairs]
        if len(set(first)) != len(first):
            raise RuntimeError("capital_country: two countries start with the same token")
        if len(pairs) < 2:
            raise RuntimeError("capital_country: too few single-token capitals")
        return {"pairs": pairs}

    def _draw(self, t, rng, prep):
        pairs = prep["pairs"]
        i, j = (int(x) for x in rng.choice(len(pairs), size=2, replace=False))
        plain = self._plain(t, rng)
        meta = {
            "COUNTRY": pairs[i][1],
            "corrupt": {"CAPITAL": pairs[j][0], "COUNTRY": pairs[j][1]},
        }
        return _Draw(
            dict(plain, CAPITAL=pairs[i][0]), dict(plain, CAPITAL=pairs[j][0]),
            [pairs[i][2]], [pairs[j][2]], meta,
        )


_TASK_CLASSES = {
    "ioi": _IOI,
    "greater_than": _GreaterThan,
    "gender_pronoun": _GenderPronoun,
    "sva": _SVA,
    "capital_country": _CapitalCountry,
}


def load_task(name: str, data_dir: Optional[str] = None) -> LMTask:
    """Load a task from ``data/tasks/<name>.json``.

    ``name`` is one of :data:`TASK_NAMES`.  The file is looked up relative to
    the repository root (two directories above this module) unless ``data_dir``
    is given.  The file is validated on load: required keys, unique template
    ids, unique template texts, resolvable placeholders, and the structural
    rules of the task (for instance that a greater-than frame ends with the
    century of the second year).  A ``ValueError`` is raised otherwise.
    """
    if name not in _TASK_CLASSES:
        raise ValueError(f"unknown task {name!r}; choose from {TASK_NAMES}")
    path = os.path.join(data_dir or _DATA_DIR, f"{name}.json")
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    for key in ("task", "description", "answer_rule", "slots", "templates"):
        if key not in spec:
            raise ValueError(f"{path}: missing key {key!r}")
    if spec["task"] != name:
        raise ValueError(f"{path}: task is {spec['task']!r}, expected {name!r}")
    for t in spec["templates"]:
        for key in ("id", "text", "family"):
            if not isinstance(t.get(key), str):
                raise ValueError(f"{path}: template without a string {key!r}: {t}")
    return _TASK_CLASSES[name](spec, path)


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------


def _answer_lists(batch: Any) -> tuple:
    """``(correct, incorrect)`` from a batch, a pair of lists, or several
    batches (concatenated in order)."""
    if hasattr(batch, "correct") and hasattr(batch, "incorrect"):
        return batch.correct, batch.incorrect
    if isinstance(batch, (list, tuple)) and batch and all(hasattr(b, "correct") for b in batch):
        return (
            [c for b in batch for c in b.correct],
            [c for b in batch for c in b.incorrect],
        )
    if isinstance(batch, (list, tuple)) and len(batch) == 2:
        return batch[0], batch[1]
    raise TypeError("batch must be a TemplateBatch, a list of them, or (correct, incorrect)")


def _pad(lists: Sequence[Sequence[int]]) -> tuple:
    n = len(lists)
    width = max((len(x) for x in lists), default=0)
    if width == 0 or any(len(x) == 0 for x in lists):
        raise ValueError("every answer set must be non-empty")
    ids = np.zeros((n, width), dtype=np.int64)
    mask = np.zeros((n, width), dtype=bool)
    for i, x in enumerate(lists):
        ids[i, : len(x)] = x
        mask[i, : len(x)] = True
    return ids, mask


def padded_answers(batch: Any) -> tuple:
    """Answer sets as padded arrays.

    Returns ``(correct_ids, correct_mask, incorrect_ids, incorrect_mask)``:
    int64 id arrays of shape ``(n, K)`` (padded with 0) and boolean masks that
    are true at real entries.  ``batch`` is a :class:`TemplateBatch`, a list of
    batches (rows concatenated in order) or a pair ``(correct, incorrect)`` of
    lists of id lists.
    """
    correct, incorrect = _answer_lists(batch)
    return _pad(correct) + _pad(incorrect)


def _logsumexp_np(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    x = np.where(mask, x, -np.inf)
    m = x.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))[:, 0]


def logit_diff(logits_last, batch: Any) -> np.ndarray:
    """Per-prompt score from last-position logits (numpy).

    ``logits_last`` has shape ``(n, vocab)`` (anything ``np.asarray`` accepts).
    Returns the float64 array ``logsumexp(logits[i, correct_i]) -
    logsumexp(logits[i, incorrect_i])`` of shape ``(n,)``.  When both answer
    sets are single tokens this is the ordinary logit difference; in general
    it is the log odds of the correct set against the incorrect set.  ``batch``
    is as in :func:`padded_answers`.
    """
    ci, cm, ii, im = padded_answers(batch)
    x = np.asarray(logits_last, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != ci.shape[0]:
        raise ValueError(f"logits_last has shape {x.shape}, expected ({ci.shape[0]}, vocab)")
    rows = np.arange(x.shape[0])[:, None]
    return _logsumexp_np(x[rows, ci], cm) - _logsumexp_np(x[rows, ii], im)


def logit_diff_torch(logits_last, batch: Any):
    """Per-prompt score from last-position logits (torch, vectorised).

    Same quantity as :func:`logit_diff` for a ``(n, vocab)`` tensor on any
    device; the result is a ``(n,)`` tensor on the same device with the same
    dtype, and is differentiable with respect to ``logits_last``.  The answer
    id lists are padded and masked, so no Python loop over prompts is needed.
    """
    import torch

    ci, cm, ii, im = padded_answers(batch)
    if logits_last.dim() != 2 or logits_last.shape[0] != ci.shape[0]:
        raise ValueError(
            f"logits_last has shape {tuple(logits_last.shape)}, expected ({ci.shape[0]}, vocab)"
        )
    dev = logits_last.device

    def lse(ids, mask):
        g = logits_last.gather(1, torch.as_tensor(ids, device=dev))
        g = g.masked_fill(~torch.as_tensor(mask, device=dev), float("-inf"))
        return torch.logsumexp(g, dim=1)

    return lse(ci, cm) - lse(ii, im)

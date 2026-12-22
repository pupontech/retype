"""Learned Neural Noisy-Channel Typo Scorer & Zero-FP Abstention Gate (pure NumPy).

Combines:
1. Fast vectorized SkipBigramIndex candidate retrieval (handles DL=1..4 edits),
2. Exact physical keyboard-aware weighted Damerau-Levenshtein DP alignment,
3. CharGRU LM + wordfreq + global competitor margins + morphological/split safety features,
4. Compact PyTorch-trained MLP (`models/typo_mlp_{en,he}.npz`, ~20 KB) calibrated for
   strict zero false positives on real words, names, inflections, compounds, and code.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import wordfreq

from .keyboard_align import AlignResult, MODERN_EN_SUPPLEMENT, SkipBigramIndex, keyboard_align
from .neural_lm import NeuralCharLM

_EN_MORPH_PREFIXES = (
    "un", "re", "pre", "non", "sub", "anti", "auto", "semi", "over", "under",
    "out", "mis", "dis", "inter", "super", "trans", "hyper", "micro", "macro",
    "multi", "meta", "auto", "cyber", "tele", "pseudo", "proto", "counter",
)
_EN_MORPH_SUFFIXES = (
    "ness", "less", "able", "ible", "ment", "tion", "sion", "ship", "hood",
    "like", "wise", "ward", "fold", "full", "ish", "ify", "ize", "ise",
    "ing", "ers", "est", "ist", "ism", "ity", "ous", "ive", "ful", "ly", "ed", "er", "es",
)
_HE_PROCLITICS = (
    "וה", "וב", "ול", "וכ", "ומ", "וש", "שב", "של", "שמ", "שכ", "שה", "כש", "לכ",
    "ו", "ה", "ב", "ל", "כ", "מ", "ש",
)
_EN_TECH_SUFFIXES = ("db", "js", "ts", "py", "sql", "api", "cli", "sdk", "gpu", "cpu", "llm", "mcp", "ui", "os", "io")
_EN_CODE_LEAD_PREFIXES = frozenset("acdfgkmpqrsvxeijuz")
_EN_US_UK_SUFFIX_TWINS: Tuple[Tuple[str, str], ...] = (
    ("ization", "isation"),
    ("izations", "isations"),
    ("ize", "ise"),
    ("ized", "ised"),
    ("izes", "ises"),
    ("izing", "ising"),
    ("izer", "iser"),
    ("izers", "isers"),
    ("izable", "isable"),
    ("yze", "yse"),
    ("yzed", "ysed"),
    ("yzes", "yses"),
    ("yzing", "ysing"),
)


def is_us_uk_spelling_twin(a: str, b: str) -> bool:
    """True if `a` and `b` are American/British -ize/-ise (or -yze/-yse) variants of the same stem."""
    if len(a) != len(b):
        return False
    for us_suf, uk_suf in _EN_US_UK_SUFFIX_TWINS:
        ls = len(us_suf)
        if len(a) >= ls + 4 and a[:-ls] == b[:-ls]:
            if (a.endswith(us_suf) and b.endswith(uk_suf)) or (
                a.endswith(uk_suf) and b.endswith(us_suf)
            ):
                return True
    return False


def _single_zipf(word: str, lang: str) -> float:
    z = wordfreq.zipf_frequency(word, lang)
    if lang == "en":
        sup = MODERN_EN_SUPPLEMENT.get(word, 0.0)
        if sup > z:
            return sup
    return z


def best_missing_space_split(
    word: str, lang: str, word_to_zipf: Dict[str, float]
) -> Tuple[float, str, str]:
    """Return (max min(zipf(a), zipf(b)), a, b) over all 2-word splits (a, b), or (0.0, '', '')."""
    n = len(word)
    if n < 4:
        return (0.0, "", "")
    best_z = 0.0
    best_a = ""
    best_b = ""
    for k in range(2, n - 1):
        za = word_to_zipf.get(word[:k], 0.0)
        if za <= best_z or (k == 2 and za < 4.6):
            continue
        zb = word_to_zipf.get(word[k:], 0.0)
        if (n - k) == 2 and zb < 4.6:
            continue
        m = za if za < zb else zb
        if m > best_z:
            best_z = m
            best_a = word[:k]
            best_b = word[k:]
    return (best_z, best_a, best_b)


def best_missing_space_split_zipf(word: str, lang: str, word_to_zipf: Dict[str, float]) -> float:
    """Return max over all 2-word splits (a, b) of min(zipf(a), zipf(b)), or 0.0."""
    return best_missing_space_split(word, lang, word_to_zipf)[0]


def is_valid_morph_form(
    word: str,
    layout: str,
    word_to_zipf: Dict[str, float],
    skip_code_lead_prefix: bool = False,
) -> bool:
    """True if `word` decomposes cleanly into a productive affix + real stem (or code/tech compound)."""
    n = len(word)
    if layout == "us":
        # Protect C/POSIX/tech single-letter-prefixed identifiers ('ctime', 'fstat', 'fclose',
        # 'fgets', 'epoll', 'rtime', 'vcode', 'ebook', 'iphone', 'uinput').
        if (
            not skip_code_lead_prefix
            and 5 <= n <= 8
            and word[0] in _EN_CODE_LEAD_PREFIXES
            and word_to_zipf.get(word[1:], 0.0) >= 3.8
        ):
            return True
        for pre in _EN_MORPH_PREFIXES:
            lp = len(pre)
            if n - lp >= 4 and word.startswith(pre):
                if word_to_zipf.get(word[lp:], 0.0) >= 2.6:
                    return True
        for suf in _EN_MORPH_SUFFIXES:
            ls = len(suf)
            if n - ls >= 4 and word.endswith(suf):
                stem = word[:-ls]
                if (
                    suf == "ing"
                    and n >= 7
                    and stem.endswith("e")
                    and len(stem) >= 4
                    and stem[-2] not in "aeiouy"
                    and word_to_zipf.get(word, 0.0) == 0.0
                    and word_to_zipf.get(stem, 0.0) >= 3.5
                    and word_to_zipf.get(stem[:-1] + "ing", 0.0) >= 3.8
                ):
                    continue
                if word_to_zipf.get(stem, 0.0) >= 2.6 or word_to_zipf.get(stem + "e", 0.0) >= 2.8:
                    return True
        for ts in _EN_TECH_SUFFIXES:
            lt = len(ts)
            if n - lt >= 3 and word.endswith(ts) and word_to_zipf.get(word[:-lt], 0.0) >= 2.4:
                return True
    elif layout == "il":
        for pre in _HE_PROCLITICS:
            lp = len(pre)
            if n - lp >= 3 and word.startswith(pre):
                # Do not treat an OOV double-proclitic 'מ' + high-freq 'ב'+word (e.g. 'מבאמת' =
                # 'מ'+'ב'+'אמת') as productive morphology: all 12 real Hebrew 'מב*' forms over
                # high-freq 'ב*' words ('מבחוץ', 'מבעבר', 'מבדרך', 'מביום', 'מבסדר') are already
                # attested in wordfreq, whereas OOV 'מבאמת' is an anticipatory-echo typo for 'באמת'.
                if (
                    pre == "מ"
                    and n >= 5
                    and word[1] == "ב"
                    and word_to_zipf.get(word[1:], 0.0) >= 5.0
                    and word_to_zipf.get(word[2:], 0.0) >= 4.5
                ):
                    continue
                if word_to_zipf.get(word[lp:], 0.0) >= 2.6:
                    return True
    return False


def rank_score(cand_zipf: float, al: AlignResult) -> float:
    return cand_zipf * 0.60 - al.cost * 1.55


def extract_features(
    typed: str,
    layout: str,
    c1: str,
    z1: float,
    al1: AlignResult,
    c2: Optional[str],
    z2: float,
    al2: Optional[AlignResult],
    close_cands: int,
    cur_zipf: float,
    char_lm: NeuralCharLM,
    word_to_zipf: Dict[str, float],
) -> np.ndarray:
    """Compute the 32-dimensional general feature vector for (typed -> c1)."""
    cur_lm = char_lm.mean_log_prob(typed)
    cand_lm = char_lm.mean_log_prob(c1)
    delta_lm = cand_lm - cur_lm

    len_t = float(len(typed))
    len_c = float(len(c1))
    cost_per_char = al1.cost / max(1.0, len_c)
    dl_per_char = al1.dl_ops / max(1.0, len_c)

    rs1 = rank_score(z1, al1)
    if al2 is not None and c2 is not None:
        rs2 = rank_score(z2, al2)
        cost_margin = min(6.0, al2.cost - al1.cost)
        joint_margin = min(8.0, rs1 - rs2)
        second_z = z2
    else:
        cost_margin = 6.0
        joint_margin = 8.0
        second_z = 0.0

    lang = "en" if layout == "us" else "he"
    split_z = best_missing_space_split_zipf(typed, lang, word_to_zipf)
    morph = 1.0 if is_valid_morph_form(typed, layout, word_to_zipf) else 0.0

    # Check if typed starts with a valid common prefix (length ratio / overlap)
    first_match = 1.0 if (typed and c1 and typed[0] == c1[0]) else 0.0
    last_match = 1.0 if (typed and c1 and typed[-1] == c1[-1]) else 0.0

    return np.array(
        [
            len_t,
            len_c,
            len_t - len_c,
            cur_zipf,
            z1,
            cur_lm,
            cand_lm,
            delta_lm,
            al1.cost,
            cost_per_char,
            float(al1.dl_ops),
            dl_per_char,
            float(al1.sub_adj),
            float(al1.sub_far),
            float(al1.ins_dbl_adj),
            float(al1.ins_adj),
            float(al1.ins_echo),
            float(al1.ins_far),
            float(al1.del_cnt),
            float(al1.del_dbl),
            float(al1.swap_xhand),
            float(al1.swap_shand),
            float(al1.rot3_cnt),
            float(al1.sofit_cnt),
            first_match,
            last_match,
            cost_margin,
            joint_margin,
            second_z,
            float(min(close_cands, 10)),
            split_z,
            morph,
        ],
        dtype=np.float32,
    )


FEATURE_DIM = 32


@dataclass(frozen=True)
class TypoPrediction:
    target: str
    target_zipf: float
    prob: float
    align: AlignResult
    runner_up: Optional[str]
    runner_up_zipf: float
    runner_up_align: Optional[AlignResult]
    candidates: Tuple[Tuple[str, float, AlignResult], ...]


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def _sigmoid_scalar(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 40.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -40.0))
    return z / (1.0 + z)


class NeuralTypoScorer:
    """Pure-NumPy MLP confidence scorer & zero-FP abstention gate."""

    def __init__(self, npz_path: Path) -> None:
        data = np.load(npz_path, allow_pickle=False)
        self.mean = data["feat_mean"].astype(np.float32)
        self.std = np.maximum(data["feat_std"].astype(np.float32), 1e-6)
        self.w1 = data["w1"].astype(np.float32).T
        self.b1 = data["b1"].astype(np.float32)
        self.w2 = data["w2"].astype(np.float32).T
        self.b2 = data["b2"].astype(np.float32)
        self.w3 = data["w3"].astype(np.float32).T
        self.b3 = data["b3"].astype(np.float32)
        self.threshold = float(data["threshold"][0])

    def predict_prob(self, feats: np.ndarray) -> float:
        x = (feats - self.mean) / self.std
        h = _gelu(x @ self.w1 + self.b1)
        h = _gelu(h @ self.w2 + self.b2)
        logit = float((h @ self.w3 + self.b3)[0])
        return _sigmoid_scalar(logit)

    def predict_batch(self, feats_2d: np.ndarray) -> np.ndarray:
        x = (feats_2d - self.mean) / self.std
        h = _gelu(x @ self.w1 + self.b1)
        h = _gelu(h @ self.w2 + self.b2)
        logits = (h @ self.w3 + self.b3)[:, 0]
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


class NoisyChannelTypoEngine:
    """Unified keyboard-aware retrieval + alignment + neural zero-FP abstention engine."""

    def __init__(
        self,
        layout: str,
        char_lm: NeuralCharLM,
        mlp_path: Optional[Path] = None,
    ) -> None:
        self.layout = layout
        self.lang = "en" if layout == "us" else "he"
        self.char_lm = char_lm
        self._index: Optional[SkipBigramIndex] = None
        self._index_lock = threading.Lock()
        self.scorer: Optional[NeuralTypoScorer] = (
            NeuralTypoScorer(mlp_path) if (mlp_path is not None and mlp_path.exists()) else None
        )

    @property
    def index(self) -> SkipBigramIndex:
        idx = self._index
        if idx is not None:
            return idx
        with self._index_lock:
            if self._index is None:
                self._index = SkipBigramIndex(self.layout)
            return self._index

    def warm_index_async(self) -> None:
        """Build SkipBigramIndex in a background thread so the first typo never stalls typing."""
        if self._index is not None:
            return

        def _warm() -> None:
            try:
                _ = self.index
            except Exception:
                pass

        threading.Thread(
            target=_warm,
            daemon=True,
            name=f"retype-warm-index-{self.layout}",
        ).start()

    def retrieve_and_align(
        self,
        typed: str,
        top_k: int = 16,
    ) -> List[Tuple[str, float, AlignResult]]:
        """Retrieve and keyboard-align top candidates for `typed`."""
        cands = self.index.retrieve(typed, top_k=top_k)
        if not cands:
            return []
        aligned: List[Tuple[float, str, float, AlignResult]] = []
        lay = self.layout
        for w, z in cands:
            al = keyboard_align(typed, w, lay)
            aligned.append((rank_score(z, al), w, z, al))
        aligned.sort(key=lambda x: x[0], reverse=True)
        return [(w, z, al) for _, w, z, al in aligned]

    def predict(
        self,
        typed: str,
        cur_zipf: Optional[float] = None,
        top_k: int = 16,
    ) -> Optional[TypoPrediction]:
        """Evaluate `typed` and return top candidate + calibrated probability."""
        if self.scorer is None or len(typed) < 4:
            return None
        if cur_zipf is None:
            cur_zipf = _single_zipf(typed, self.lang)
        ranked = self.retrieve_and_align(typed, top_k=top_k)
        if not ranked:
            return None
        c1, z1, al1 = ranked[0]
        if self.layout == "us":
            # Exclude a strictly worse-aligned US/UK -ize/-ise spelling twin of c1 from
            # lexical ambiguity features (e.g. 'moentiatzation' -> 'monetization' vs its
            # British spelling 'monetisation'), since both denote the same English word.
            competitors = [
                (w, z, al)
                for w, z, al in ranked[1:]
                if not (al1.cost < al.cost and is_us_uk_spelling_twin(c1, w))
            ]
        else:
            competitors = ranked[1:]
        if competitors:
            c2, z2, al2 = competitors[0]
        else:
            c2, z2, al2 = None, 0.0, None
        close_cands = sum(1 for _, _, al in competitors if al.cost <= al1.cost + 0.75)

        feats = extract_features(
            typed=typed,
            layout=self.layout,
            c1=c1,
            z1=z1,
            al1=al1,
            c2=c2,
            z2=z2,
            al2=al2,
            close_cands=close_cands,
            cur_zipf=cur_zipf,
            char_lm=self.char_lm,
            word_to_zipf=self.index.word_to_zipf,
        )
        prob = self.scorer.predict_prob(feats)
        return TypoPrediction(
            target=c1,
            target_zipf=z1,
            prob=prob,
            align=al1,
            runner_up=c2,
            runner_up_zipf=z2,
            runner_up_align=al2,
            candidates=tuple(ranked[:6]),
        )

    def suggest(
        self,
        typed: str,
        cur_zipf: Optional[float] = None,
        is_proper_prefix: bool = False,
        other_layout_zipf: float = 0.0,
    ) -> Optional[TypoPrediction]:
        """Zero-FP gated suggestion: combines deterministic safety invariants with the calibrated MLP."""
        if self.scorer is None or len(typed) < 4:
            return None
        if is_proper_prefix or other_layout_zipf >= 2.5:
            return None
        if cur_zipf is None:
            cur_zipf = _single_zipf(typed, self.lang)
        # Never rewrite real words without sentence context (allow only tiny web-noise z < 2.2
        # when target is vastly more common & natural, e.g. 'certian' z=1.55 -> 'certain' z=5.2).
        if cur_zipf >= 2.2:
            return None
        # Deterministic safety invariants: yield missing-space compounds & productive morphology
        w2z = self.index.word_to_zipf
        if best_missing_space_split_zipf(typed, self.lang, w2z) >= 3.3:
            return None
        if is_valid_morph_form(typed, self.layout, w2z):
            return None

        pred = self.predict(typed, cur_zipf=cur_zipf)
        if pred is None:
            return None
        if self.layout == "us" and is_us_uk_spelling_twin(typed, pred.target):
            return None
        if cur_zipf > 0.0 and (pred.target_zipf - cur_zipf < 2.6 or pred.align.dl_ops > 1):
            return None
        # Never accept far unexplained substitutions/insertions as sole edit on short words
        if len(typed) <= 6 and (pred.align.sub_far > 0 or pred.align.ins_far > 0):
            return None
        if pred.prob < self.scorer.threshold:
            return None
        return pred

"""Physical keyboard-aware noisy-channel alignment & fast skip-bigram candidate retrieval.

Provides a unified, language-agnostic (US QWERTY + Hebrew SI-1452) foundation for
generalized single- and multi-edit typo recovery without ad-hoc edit-pattern branches.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import wordfreq

# Curated post-2022 modern English tech/AI vocabulary absent from or severely
# under-represented in pre-2023 wordfreq snapshots (len >= 6, unambiguous,
# conservative Zipf 3.8, never overriding higher wordfreq frequencies).
# Collision-prone words (e.g. pydantic/pedantic, qwen/wen, grok/grow, bun, vite,
# mistral, cursor, claude, whisper, stable) are intentionally excluded.
MODERN_EN_SUPPLEMENT: Dict[str, float] = {
    "anthropic": 3.8,
    "chatgpt": 3.8,
    "chromadb": 3.8,
    "clickhouse": 3.8,
    "deepseek": 3.8,
    "dependabot": 3.8,
    "elevenlabs": 3.8,
    "excalidraw": 3.8,
    "fastapi": 3.8,
    "huggingface": 3.8,
    "langchain": 3.8,
    "langgraph": 3.8,
    "llamaindex": 3.8,
    "midjourney": 3.8,
    "nextjs": 3.8,
    "notebooklm": 3.8,
    "ollama": 3.8,
    "openai": 3.8,
    "openrouter": 3.8,
    "posthog": 3.8,
    "supabase": 3.8,
    "sveltekit": 3.8,
    "tailwindcss": 3.8,
    "turborepo": 3.8,
    "vercel": 3.8,
}

# Physical staggered (row, col) key coordinates per layout
KEY_POS: Dict[str, Dict[str, Tuple[int, float]]] = {
    "us": {
        ch: (r, c + r * 0.5)
        for r, row in enumerate(("qwertyuiop", "asdfghjkl;", "zxcvbnm,./"))
        for c, ch in enumerate(row)
    },
    "il": {
        ch: (r, c + r * 0.5)
        for r, row in enumerate(("/'קראטוןםפ", "שדגכעיחלךף", "זסבהנמצתץ."))
        for c, ch in enumerate(row)
    },
}

# Standard touch-typing hand assignment: 0 = left hand, 1 = right hand
KEY_HAND: Dict[str, Dict[str, int]] = {
    "us": {
        **{ch: 0 for ch in "qwertasdfgzxcvb"},
        **{ch: 1 for ch in "yuiophjkl;nm,./"},
    },
    "il": {
        **{ch: 0 for ch in "/'קראשדגכעזסבהנ"},
        **{ch: 1 for ch in "טוןםפיחלךףמצתץ."},
    },
}

_HE_SOFIT_PAIRS: Set[Tuple[str, str]] = {
    ("מ", "ם"), ("ם", "מ"),
    ("נ", "ן"), ("ן", "נ"),
    ("צ", "ץ"), ("ץ", "צ"),
    ("פ", "ף"), ("ף", "פ"),
    ("כ", "ך"), ("ך", "כ"),
}

_LANG_ALPHABET: Dict[str, str] = {
    "us": "abcdefghijklmnopqrstuvwxyz",
    "il": "אבגדהוזחטיכךלמםנןסעפףצץקרשת",
}


def key_distance(a: str, b: str, layout: str) -> float:
    """Euclidean physical key distance on the given keyboard layout (inf if unknown)."""
    if a == b:
        return 0.0
    pos = KEY_POS.get(layout)
    if pos is None:
        return 9.9
    pa = pos.get(a)
    pb = pos.get(b)
    if pa is None or pb is None:
        return 9.9
    dr = pa[0] - pb[0]
    dc = pa[1] - pb[1]
    return (dr * dr + dc * dc) ** 0.5


def _precompute_dist_table(layout: str) -> Dict[Tuple[str, str], float]:
    pos = KEY_POS.get(layout, {})
    tbl: Dict[Tuple[str, str], float] = {}
    keys = list(pos.keys())
    for a in keys:
        ra, ca = pos[a]
        for b in keys:
            rb, cb = pos[b]
            dr = ra - rb
            dc = ca - cb
            tbl[(a, b)] = (dr * dr + dc * dc) ** 0.5
    return tbl


_DIST_TABLES: Dict[str, Dict[Tuple[str, str], float]] = {
    "us": _precompute_dist_table("us"),
    "il": _precompute_dist_table("il"),
}


@dataclass(frozen=True)
class AlignResult:
    cost: float
    dl_ops: int
    sub_adj: int
    sub_far: int
    ins_dbl_adj: int
    ins_adj: int
    ins_echo: int
    ins_far: int
    del_cnt: int
    del_dbl: int
    swap_xhand: int
    swap_shand: int
    rot3_cnt: int
    sofit_cnt: int


# Backpointer operation codes for exact path breakdown
_OP_MATCH = 0
_OP_SUB_ADJ = 1
_OP_SUB_FAR = 2
_OP_SOFIT = 3
_OP_INS_DBL = 4
_OP_INS_ECHO = 5
_OP_INS_ADJ = 6
_OP_INS_FAR = 7
_OP_DEL_DBL = 8
_OP_DEL = 9
_OP_SWAP_XH = 10
_OP_SWAP_SH = 11
_OP_ROT3 = 12


def keyboard_align(typed: str, target: str, layout: str) -> AlignResult:
    """Exact keyboard-aware weighted Damerau-Levenshtein DP with 3-char cyclic rollover.

    Returns the minimum physical keystroke error cost and the exact edit breakdown
    needed to transform `target` (intended word) into `typed` (observed keystrokes).
    """
    n = len(typed)
    m = len(target)
    dist_tbl = _DIST_TABLES.get(layout, {})
    hand_tbl = KEY_HAND.get(layout, {})
    is_il = layout == "il"

    INF = 1e9
    dp = [[INF] * (m + 1) for _ in range(n + 1)]
    bp = [[0] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    # Base cases: leading omissions (target chars missing from typed)
    for j in range(1, m + 1):
        is_dbl = (j >= 2 and target[j - 1] == target[j - 2]) or (j < m and target[j - 1] == target[j])
        c = 0.48 if is_dbl else 1.12
        dp[0][j] = dp[0][j - 1] + c
        bp[0][j] = _OP_DEL_DBL if is_dbl else _OP_DEL

    # Base cases: leading insertions (extra typed chars before target[0])
    for i in range(1, n + 1):
        ch = typed[i - 1]
        if i >= 2 and ch == typed[i - 2]:
            c, op = 0.45, _OP_INS_ECHO
        elif m > 0 and dist_tbl.get((ch, target[0]), 9.9) <= 1.45:
            c, op = 0.58, _OP_INS_ADJ
        elif i == 1 and m >= 2 and ch in target[1 : min(m, 4)]:
            c, op = 0.68, _OP_INS_ECHO
        else:
            c, op = 1.55, _OP_INS_FAR
        dp[i][0] = dp[i - 1][0] + c
        bp[i][0] = op

    for i in range(1, n + 1):
        tc = typed[i - 1]
        dp_i = dp[i]
        dp_im1 = dp[i - 1]
        bp_i = bp[i]
        bp_im1 = bp[i - 1]
        for j in range(1, m + 1):
            wc = target[j - 1]

            # 1) Match / Substitution
            if tc == wc:
                best = dp_im1[j - 1]
                best_op = _OP_MATCH
            else:
                if is_il and (tc, wc) in _HE_SOFIT_PAIRS:
                    sub_c, sub_op = 0.35, _OP_SOFIT
                else:
                    d = dist_tbl.get((tc, wc), 9.9)
                    if d <= 1.05:
                        sub_c, sub_op = 0.55, _OP_SUB_ADJ
                    elif d <= 1.45:
                        sub_c, sub_op = 0.78, _OP_SUB_ADJ
                    elif d <= 2.15:
                        sub_c, sub_op = 1.40, _OP_SUB_FAR
                    else:
                        sub_c, sub_op = 2.15, _OP_SUB_FAR
                best = dp_im1[j - 1] + sub_c
                best_op = sub_op

            # 2) Insertion (extra typed char tc sitting between the physically preceding key and target[j]).
            # If the immediately preceding DP op was a transposition, the finger just pressed
            # typed[i-2] (== target[j-2]), not target[j-1] (e.g. HE 'עכישדו' -> 'עכשיו':
            # 'יש'<->'שי' swap followed by a 6ms adjacent graze 'ד' next to 'ש').
            prev_phys = (
                typed[i - 2]
                if (i >= 2 and bp_im1[j] in (_OP_SWAP_XH, _OP_SWAP_SH))
                else target[j - 1]
            )
            d_prev = dist_tbl.get((tc, prev_phys), 9.9)
            d_next = dist_tbl.get((tc, target[j]), 9.9) if j < m else 9.9
            if (
                j < m
                and prev_phys != target[j]
                and d_prev <= 1.45
                and d_next <= 1.45
                and tc != prev_phys
                and tc != target[j]
            ):
                ins_c, ins_op = 0.38, _OP_INS_DBL
            elif (i >= 2 and tc == typed[i - 2]) or tc == target[j - 1]:
                ins_c, ins_op = 0.45, _OP_INS_ECHO
            elif d_prev <= 1.45 or d_next <= 1.45:
                ins_c, ins_op = 0.58, _OP_INS_ADJ
            elif (
                (i >= 3 and tc == typed[i - 3])
                or (j >= 2 and tc == target[j - 2])
                or (j + 1 < m and tc == target[j + 1])
                or (j + 2 < m and tc == target[j + 2])
            ):
                ins_c, ins_op = 0.68, _OP_INS_ECHO
            else:
                ins_c, ins_op = 1.55, _OP_INS_FAR
            cand_ins = dp_im1[j] + ins_c
            if cand_ins < best:
                best = cand_ins
                best_op = ins_op

            # 3) Deletion / Omission (missing target[j-1])
            is_dbl = (j >= 2 and wc == target[j - 2]) or (j < m and wc == target[j])
            if is_dbl:
                del_c, del_op = 0.48, _OP_DEL_DBL
            elif 1 < j < m:
                del_c, del_op = 0.85, _OP_DEL
            else:
                del_c, del_op = 1.12, _OP_DEL
            cand_del = dp_i[j - 1] + del_c
            if cand_del < best:
                best = cand_del
                best_op = del_op

            # 4) Adjacent transposition / rollover (ab -> ba)
            if i >= 2 and j >= 2 and tc == target[j - 2] and typed[i - 2] == wc and tc != wc:
                xh = hand_tbl.get(tc, -1) != hand_tbl.get(wc, -2)
                sw_c = 0.42 if xh else 0.58
                cand_sw = dp[i - 2][j - 2] + sw_c
                if cand_sw < best:
                    best = cand_sw
                    best_op = _OP_SWAP_XH if xh else _OP_SWAP_SH

            # 5) 3-char cyclic rollover (abc -> bca or cab, e.g. 'ail' -> 'ila')
            if i >= 3 and j >= 3:
                t0, t1, t2 = typed[i - 3], typed[i - 2], tc
                w0, w1, w2 = target[j - 3], target[j - 2], wc
                if (t0 == w1 and t1 == w2 and t2 == w0) or (t0 == w2 and t1 == w0 and t2 == w1):
                    cand_r3 = dp[i - 3][j - 3] + 0.92
                    if cand_r3 < best:
                        best = cand_r3
                        best_op = _OP_ROT3

            dp_i[j] = best
            bp_i[j] = best_op

    # Backtrack optimal alignment to extract exact operation counts
    i, j = n, m
    dl_ops = 0
    sub_adj = sub_far = sofit_cnt = 0
    ins_dbl_adj = ins_adj = ins_echo = ins_far = 0
    del_cnt = del_dbl = 0
    swap_xhand = swap_shand = rot3_cnt = 0

    while i > 0 or j > 0:
        op = bp[i][j]
        if op == _OP_MATCH:
            i -= 1
            j -= 1
        elif op == _OP_SUB_ADJ:
            sub_adj += 1
            dl_ops += 1
            i -= 1
            j -= 1
        elif op == _OP_SUB_FAR:
            sub_far += 1
            dl_ops += 1
            i -= 1
            j -= 1
        elif op == _OP_SOFIT:
            sofit_cnt += 1
            dl_ops += 1
            i -= 1
            j -= 1
        elif op == _OP_INS_DBL:
            ins_dbl_adj += 1
            dl_ops += 1
            i -= 1
        elif op == _OP_INS_ECHO:
            ins_echo += 1
            dl_ops += 1
            i -= 1
        elif op == _OP_INS_ADJ:
            ins_adj += 1
            dl_ops += 1
            i -= 1
        elif op == _OP_INS_FAR:
            ins_far += 1
            dl_ops += 1
            i -= 1
        elif op == _OP_DEL_DBL:
            del_dbl += 1
            del_cnt += 1
            dl_ops += 1
            j -= 1
        elif op == _OP_DEL:
            del_cnt += 1
            dl_ops += 1
            j -= 1
        elif op == _OP_SWAP_XH:
            swap_xhand += 1
            dl_ops += 1
            i -= 2
            j -= 2
        elif op == _OP_SWAP_SH:
            swap_shand += 1
            dl_ops += 1
            i -= 2
            j -= 2
        elif op == _OP_ROT3:
            rot3_cnt += 1
            dl_ops += 2
            i -= 3
            j -= 3
        else:
            break

    return AlignResult(
        cost=round(dp[n][m], 4),
        dl_ops=dl_ops,
        sub_adj=sub_adj,
        sub_far=sub_far,
        ins_dbl_adj=ins_dbl_adj,
        ins_adj=ins_adj,
        ins_echo=ins_echo,
        ins_far=ins_far,
        del_cnt=del_cnt,
        del_dbl=del_dbl,
        swap_xhand=swap_xhand,
        swap_shand=swap_shand,
        rot3_cnt=rot3_cnt,
        sofit_cnt=sofit_cnt,
    )


def _word_skip_grams(w: str) -> Set[str]:
    """Extract order-preserving bigrams, skip-1 bigrams, and boundary markers."""
    n = len(w)
    grams: Set[str] = set()
    if n >= 1:
        grams.add("^" + w[0])
        grams.add(w[-1] + "$")
    if n >= 2:
        grams.add("^" + w[1])  # preserves recall on leading-char swap/insert (e.g. usbortiidnate -> subordinate)
        grams.add(w[-2] + "$")
        for k in range(n - 1):
            grams.add(w[k : k + 2])
    if n >= 3:
        for k in range(n - 2):
            grams.add(w[k] + w[k + 2])
    return grams


class SkipBigramIndex:
    """Fast length-bucketed skip-bigram candidate retriever over wordfreq vocabulary.

    Recovers DL=1..4 typo candidates (including leading swaps, grazes, echoes, and
    3-char rollovers) from a 45k-word vocabulary in <0.5 ms per query.
    """

    def __init__(
        self,
        layout: str,
        max_words: Optional[int] = None,
        min_zipf: Optional[float] = None,
    ) -> None:
        self.layout = layout
        self.lang = "en" if layout == "us" else "he"
        if max_words is None:
            max_words = 75000 if layout == "us" else 90000
        if min_zipf is None:
            min_zipf = 2.0 if layout == "us" else 2.2
        self.words: List[str] = []
        self.zipfs: List[float] = []
        self.word_to_zipf: Dict[str, float] = {}
        # Map (length_bucket, gram) -> int32 numpy array of word indices for fast vectorized counting
        self._postings: Dict[Tuple[int, str], np.ndarray] = {}

        valid_chars = set(_LANG_ALPHABET[layout])
        min_freq_short = 10.0 ** (min_zipf - 9.0)
        # Allow slightly rarer long words (len >= 9, e.g. 'bootstrapped' z=1.83) since long-word
        # neighborhoods are extremely sparse and high-precision.
        min_freq_long = 10.0 ** ((min_zipf - 0.25) - 9.0)
        freq_dict = wordfreq.get_frequency_dict(self.lang)
        if self.lang == "en":
            freq_dict = dict(freq_dict)
            for mw, mz in MODERN_EN_SUPPLEMENT.items():
                mf = 10.0 ** (mz - 9.0)
                if freq_dict.get(mw, 0.0) < mf:
                    freq_dict[mw] = mf
        short_filtered = [
            (freq, w)
            for w, freq in freq_dict.items()
            if freq >= min_freq_short and 2 <= len(w) <= 8 and set(w) <= valid_chars
        ]
        long_filtered = [
            (freq, w)
            for w, freq in freq_dict.items()
            if freq >= min_freq_long and 9 <= len(w) <= 22 and set(w) <= valid_chars
        ]
        if len(short_filtered) > max_words:
            short_filtered.sort(reverse=True)
            short_filtered = short_filtered[:max_words]
        if len(long_filtered) > 30000:
            long_filtered.sort(reverse=True)
            long_filtered = long_filtered[:30000]
        filtered = short_filtered + long_filtered

        raw_postings: Dict[Tuple[int, str], List[int]] = defaultdict(list)
        words = self.words
        zipfs = self.zipfs
        w2z = self.word_to_zipf
        log10 = math.log10
        for freq, w in filtered:
            z = log10(freq) + 9.0
            idx = len(words)
            words.append(w)
            zipfs.append(z)
            w2z[w] = z
            wlen = len(w)
            for g in _word_skip_grams(w):
                raw_postings[(wlen, g)].append(idx)

        self._postings = {k: np.array(v, dtype=np.int32) for k, v in raw_postings.items()}
        self._num_words = len(words)
        self._word_lens = np.array([len(w) for w in words], dtype=np.float32)
        self._word_zipfs = np.array(zipfs, dtype=np.float32)

    def retrieve(
        self,
        typed: str,
        top_k: int = 20,
        max_len_diff: Optional[int] = None,
    ) -> List[Tuple[str, float]]:
        """Return up to `top_k` candidate (word, zipf) pairs for `typed`."""
        n = len(typed)
        if n < 2:
            return []
        if max_len_diff is None:
            max_len_diff = 1 if n <= 4 else (2 if n <= 7 else 3)

        counts = np.zeros(self._num_words, dtype=np.uint8)
        grams = _word_skip_grams(typed)
        lo_len = max(2, n - max_len_diff)
        hi_len = min(22, n + max_len_diff)
        postings = self._postings

        for wl in range(lo_len, hi_len + 1):
            for g in grams:
                arr = postings.get((wl, g))
                if arr is not None:
                    counts[arr] += 1

        # Guarantee 100% recall on exact DL=1 edits for short/medium words
        exact_dl1: Set[str] = set()
        if n <= 7:
            alpha = _LANG_ALPHABET[self.layout]
            w2z = self.word_to_zipf
            for i in range(n):
                c = typed[:i] + typed[i + 1 :]
                if c in w2z:
                    exact_dl1.add(c)
            for i in range(n - 1):
                if typed[i] != typed[i + 1]:
                    c = typed[:i] + typed[i + 1] + typed[i] + typed[i + 2 :]
                    if c in w2z:
                        exact_dl1.add(c)
            for i in range(n):
                pre, post = typed[:i], typed[i + 1 :]
                for ch in alpha:
                    if ch != typed[i]:
                        c = pre + ch + post
                        if c in w2z:
                            exact_dl1.add(c)
            for i in range(n + 1):
                pre, post = typed[:i], typed[i:]
                for ch in alpha:
                    c = pre + ch + post
                    if c in w2z:
                        exact_dl1.add(c)

        exact_rot3: Set[str] = set()
        if 4 <= n <= 10:
            w2z = self.word_to_zipf
            for i in range(n - 2):
                a_r, b_r, c_r = typed[i], typed[i + 1], typed[i + 2]
                for cand in (
                    typed[:i] + b_r + c_r + a_r + typed[i + 3 :],
                    typed[:i] + c_r + a_r + b_r + typed[i + 3 :],
                ):
                    if cand != typed and cand in w2z and cand not in exact_dl1:
                        exact_rot3.add(cand)

        min_hits = 2 if n <= 5 else (3 if n <= 8 else 4)
        hit_idxs = np.flatnonzero(counts >= min_hits)
        words = self.words
        zipfs = self.zipfs

        # Reserve slots for top skip-bigram hits (DL>=2) so short words with 20+ low-zipf
        # DL=1 neighbors (e.g. 'vene' -> 'sene'/'lene'/...) never starve high-frequency
        # DL=2 targets (e.g. 'even', z=5.99, matching 8/9 skip-grams).
        dl1_ranked = sorted(
            ((self.word_to_zipf[c], c) for c in exact_dl1 if c != typed),
            reverse=True,
        )
        dl1_cap = max(top_k - 6, (top_k * 3) // 4) if top_k >= 8 else top_k
        out: List[Tuple[str, float]] = [(c, z) for z, c in dl1_ranked[:dl1_cap]]
        seen: Set[str] = {c for c, _ in out}

        if exact_rot3:
            rot3_ranked = sorted(
                ((self.word_to_zipf[c], c) for c in exact_rot3 if c not in seen),
                reverse=True,
            )
            for z, c in rot3_ranked[:4]:
                if len(out) >= top_k:
                    break
                out.append((c, z))
                seen.add(c)

        sb_scored: List[Tuple[float, str, float]] = []
        if len(hit_idxs) > 0:
            h_cnt = counts[hit_idxs].astype(np.float32)
            h_scores = (h_cnt * 2.0) / (n + self._word_lens[hit_idxs]) + self._word_zipfs[hit_idxs] * 0.08
            if len(hit_idxs) > top_k * 3:
                top_pos = np.argpartition(h_scores, -(top_k * 3))[-(top_k * 3) :]
            else:
                top_pos = np.arange(len(hit_idxs))
            for pos in top_pos:
                idx = int(hit_idxs[pos])
                w = words[idx]
                if w == typed or w in seen:
                    continue
                sb_scored.append((float(h_scores[pos]), w, zipfs[idx]))

        sb_scored.sort(key=lambda x: x[0], reverse=True)
        for _, w, z in sb_scored:
            if len(out) >= top_k:
                break
            out.append((w, z))
            seen.add(w)
        # Backfill any remaining slots with overflow DL=1 neighbors if skip-bigram hits were sparse
        if len(out) < top_k:
            for z, c in dl1_ranked[dl1_cap:]:
                if len(out) >= top_k:
                    break
                if c not in seen:
                    out.append((c, z))
                    seen.add(c)
        return out

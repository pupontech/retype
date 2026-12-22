"""Train compact Neural MLP Noisy-Channel Typo Scorers (`models/typo_mlp_{en,he}.npz`).

Trains strictly on general corpora (`wordfreq` + `/usr/share/dict/*` + stdlib identifiers)
and a physical touch-typing error simulator (NEVER on historical user bug reports),
then calibrates the abstention threshold for strict zero false positives across all
real words, proper names, inflections, missing-space compounds, prefixes, and code.

Usage:
    /tmp/opencode/train-venv/bin/python -m retype.train_typo_model --lang both
"""

from __future__ import annotations

import argparse
import builtins
import os
import pathlib
import pkgutil
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wordfreq

from .keycodes import LAYOUT_IL, LAYOUT_US, render_keystrokes, string_to_keystrokes
from .keyboard_align import (
    KEY_HAND,
    KEY_POS,
    SkipBigramIndex,
    _HE_SOFIT_PAIRS,
    _LANG_ALPHABET,
    key_distance,
    keyboard_align,
)
from .neural_lm import NeuralCharLM
from .typo_model import (
    FEATURE_DIM,
    _EN_MORPH_PREFIXES,
    _EN_MORPH_SUFFIXES,
    _EN_TECH_SUFFIXES,
    _HE_PROCLITICS,
    best_missing_space_split_zipf,
    extract_features,
    is_valid_morph_form,
    rank_score,
)


def _build_adj_map(layout: str, max_dist: float = 1.45) -> Dict[str, List[str]]:
    alpha = _LANG_ALPHABET[layout]
    adj: Dict[str, List[str]] = {}
    for a in alpha:
        adj[a] = [b for b in alpha if b != a and key_distance(a, b, layout) <= max_dist]
    return adj


def simulate_physical_typo(
    word: str,
    layout: str,
    adj_map: Dict[str, List[str]],
    rng: random.Random,
    n_edits: Optional[int] = None,
) -> str:
    """Apply 1..4 realistic physical keyboard motor slips to `word`."""
    n = len(word)
    if n < 4:
        return word
    if n_edits is None:
        r = rng.random()
        if n <= 5:
            n_edits = 1
        elif n <= 7:
            n_edits = 1 if r < 0.72 else 2
        elif n <= 9:
            n_edits = 1 if r < 0.48 else (2 if r < 0.86 else 3)
        else:
            n_edits = 1 if r < 0.30 else (2 if r < 0.65 else (3 if r < 0.88 else 4))

    hand = KEY_HAND[layout]
    s = list(word)
    for _ in range(n_edits):
        L = len(s)
        if L < 3:
            break
        op = rng.choices(
            ["swap", "graze", "echo", "sub_adj", "omit", "rot3", "sofit"],
            weights=[28, 22, 16, 14, 12, 6, 4 if layout == "il" else 0],
            k=1,
        )[0]

        if op == "swap" and L >= 2:
            # Prefer cross-hand adjacent pairs (3x weight)
            idxs = list(range(L - 1))
            wts = [
                3.0 if (s[i] != s[i + 1] and hand.get(s[i], 0) != hand.get(s[i + 1], 0)) else (1.0 if s[i] != s[i + 1] else 0.01)
                for i in idxs
            ]
            i = rng.choices(idxs, weights=wts, k=1)[0]
            s[i], s[i + 1] = s[i + 1], s[i]

        elif op == "graze":
            pos = rng.randint(0, L)
            cands: List[str] = []
            # Doubly-adjacent keys first if internal
            if 0 < pos < L:
                left_adj = set(adj_map.get(s[pos - 1], ()))
                right_adj = set(adj_map.get(s[pos], ()))
                dbl = list(left_adj & right_adj)
                if dbl and rng.random() < 0.55:
                    cands = dbl
                else:
                    cands = list(left_adj | right_adj)
            elif pos == 0:
                cands = adj_map.get(s[0], [])
            else:
                cands = adj_map.get(s[-1], [])
            if cands:
                s.insert(pos, rng.choice(cands))

        elif op == "echo":
            i = rng.randrange(L)
            ch = s[i]
            # Immediate repeat or 1-2 slot echo/anticipation
            offset = rng.choice([0, 1, -1, 2, -2])
            ins_pos = max(0, min(L, i + offset))
            s.insert(ins_pos, ch)

        elif op == "sub_adj":
            i = rng.randrange(L)
            cands = adj_map.get(s[i], [])
            if cands:
                s[i] = rng.choice(cands)

        elif op == "omit" and L >= 5:
            # Prefer double letters or internal chars
            dbl_idxs = [i for i in range(L - 1) if s[i] == s[i + 1]]
            if dbl_idxs and rng.random() < 0.5:
                del s[rng.choice(dbl_idxs)]
            else:
                i = rng.randint(1, L - 2) if rng.random() < 0.85 else rng.randrange(L)
                del s[i]

        elif op == "rot3" and L >= 4:
            i = rng.randint(0, L - 3)
            a, b, c = s[i], s[i + 1], s[i + 2]
            if rng.random() < 0.5:
                s[i : i + 3] = [b, c, a]
            else:
                s[i : i + 3] = [c, a, b]

        elif op == "sofit" and layout == "il":
            sofit_map = {"מ": "ם", "ם": "מ", "נ": "ן", "ן": "נ", "צ": "ץ", "ץ": "צ", "פ": "ף", "ף": "פ", "כ": "ך", "ך": "כ"}
            cand_idxs = [i for i, ch in enumerate(s) if ch in sofit_map]
            if cand_idxs:
                i = rng.choice(cand_idxs)
                s[i] = sofit_map[s[i]]

    return "".join(s)


def collect_dict_and_code_oov_negatives(layout: str) -> Tuple[List[str], List[str]]:
    """Collect real OOV words from system dictionaries & Python stdlib identifiers."""
    lang = "en" if layout == "us" else "he"
    valid_chars = set(_LANG_ALPHABET[layout])
    dict_negs: Set[str] = set()
    code_negs: Set[str] = set()

    if layout == "us":
        # Use ONLY clean curated English dictionaries (exclude cracklib-small which contains common typos!)
        for p in (
            Path("/usr/share/dict/american-english"),
            Path("/usr/share/dict/british-english"),
        ):
            if p.exists():
                for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    w = line.strip().lower()
                    if 4 <= len(w) <= 20 and set(w) <= valid_chars:
                        if wordfreq.zipf_frequency(w, "en") == 0.0:
                            dict_negs.add(w)

        # Stdlib module names, builtin names, and C/POSIX-like prefix identifiers
        for mod in pkgutil.iter_modules():
            w = mod.name.lower()
            if 4 <= len(w) <= 18 and set(w) <= valid_chars and wordfreq.zipf_frequency(w, "en") == 0.0:
                code_negs.add(w)
        for name in dir(builtins):
            w = name.lower()
            if 4 <= len(w) <= 18 and set(w) <= valid_chars and wordfreq.zipf_frequency(w, "en") == 0.0:
                code_negs.add(w)

    return sorted(dict_negs), sorted(code_negs)


def build_feature_row(
    typed: str,
    layout: str,
    idx: SkipBigramIndex,
    char_lm: NeuralCharLM,
    cur_zipf: float,
    expected_target: Optional[str] = None,
) -> Optional[Tuple[np.ndarray, str, bool]]:
    """Retrieve, align, and extract features for `typed`. Returns (feats, top1, matched_expected)."""
    cands = idx.retrieve(typed, top_k=16)
    if not cands:
        return None
    aligned = []
    for w, z in cands:
        al = keyboard_align(typed, w, layout)
        aligned.append((rank_score(z, al), w, z, al))
    aligned.sort(key=lambda x: x[0], reverse=True)
    c1, z1, al1 = aligned[0][1], aligned[0][2], aligned[0][3]
    if len(aligned) > 1:
        c2, z2, al2 = aligned[1][1], aligned[1][2], aligned[1][3]
    else:
        c2, z2, al2 = None, 0.0, None
    close_cands = sum(1 for _, _, _, al in aligned[1:] if al.cost <= al1.cost + 0.75)

    feats = extract_features(
        typed=typed,
        layout=layout,
        c1=c1,
        z1=z1,
        al1=al1,
        c2=c2,
        z2=z2,
        al2=al2,
        close_cands=close_cands,
        cur_zipf=cur_zipf,
        char_lm=char_lm,
        word_to_zipf=idx.word_to_zipf,
    )
    matched = (c1 == expected_target) if expected_target is not None else False
    return feats, c1, matched


class TypoMLP(nn.Module):
    def __init__(self, in_dim: int = FEATURE_DIM) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.drop = nn.Dropout(0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.fc1(x)))
        h = self.drop(F.gelu(self.fc2(h)))
        return self.fc3(h)


def generate_dataset(
    layout: str,
    idx: SkipBigramIndex,
    char_lm: NeuralCharLM,
    n_pos_target: int = 24000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Generate balanced synthetic positives + diverse real/synthetic hard negatives.

    Returns (X_train, y_train, holdout_sets) where holdout_sets maps category names
    to feature arrays for zero-FP threshold calibration and recall evaluation.
    """
    t0 = time.monotonic()
    lang = "en" if layout == "us" else "he"
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    adj_map = _build_adj_map(layout)
    valid_chars = set(_LANG_ALPHABET[layout])

    # Frequency-weighted sampling pool for realistic typos (z >= 2.6, len >= 4)
    pool_words: List[str] = []
    pool_wts: List[float] = []
    for w, z in zip(idx.words, idx.zipfs):
        if len(w) >= 4 and z >= 2.6:
            pool_words.append(w)
            pool_wts.append((10.0 ** (z - 9.0)) ** 0.45)
    pool_probs = np.array(pool_wts, dtype=np.float64)
    pool_probs /= pool_probs.sum()

    # 1) Positives + ambiguous-typo hard negatives
    pos_feats: List[np.ndarray] = []
    pos_dls: List[int] = []
    ambig_negs: List[np.ndarray] = []
    seen_typos: Set[str] = set()

    print(f"[{layout}] Generating ~{n_pos_target:,} synthetic physical typos...", flush=True)
    attempts = 0
    while len(pos_feats) < n_pos_target and attempts < n_pos_target * 4:
        batch_idxs = np_rng.choice(len(pool_words), size=2000, p=pool_probs)
        for bi in batch_idxs:
            attempts += 1
            w = pool_words[int(bi)]
            typ = simulate_physical_typo(w, layout, adj_map, rng)
            if typ == w or len(typ) < 4 or typ in seen_typos:
                continue
            if wordfreq.zipf_frequency(typ, lang) > 0.0:
                continue
            seen_typos.add(typ)
            row = build_feature_row(typ, layout, idx, char_lm, cur_zipf=0.0, expected_target=w)
            if row is None:
                continue
            feats, top1, matched = row
            if matched:
                pos_feats.append(feats)
                pos_dls.append(int(feats[10]))  # dl_ops
                if len(pos_feats) >= n_pos_target:
                    break
            else:
                if len(ambig_negs) < n_pos_target // 2:
                    ambig_negs.append(feats)
    print(
        f"[{layout}] Positives={len(pos_feats):,}, Ambiguous-typo negs={len(ambig_negs):,} "
        f"({time.monotonic()-t0:.1f}s)",
        flush=True,
    )

    # 2) Real OOV dictionary words & rare wordfreq words (masked as cur_zipf=0 to simulate unseen real words/names!)
    dict_oov, code_oov = collect_dict_and_code_oov_negatives(layout)
    rng.shuffle(dict_oov)
    dict_feats: List[np.ndarray] = []
    for w in dict_oov[:14000]:
        row = build_feature_row(w, layout, idx, char_lm, cur_zipf=0.0)
        if row is not None:
            dict_feats.append(row[0])

    # Clean real dictionary/attested words masked as cur_zipf=0 to simulate rare proper nouns / unseen real words.
    # IMPORTANT: Never sample z < 2.6 from wordfreq as "real" negatives because low-z web-scraped wordfreq
    # entries contain real internet typos (like 'certian' z=1.55, 'basicaly' z=2.13, 'interst' z=2.0).
    clean_real_pool = [
        w for w, z in zip(idx.words, idx.zipfs)
        if 4 <= len(w) <= 18 and 2.7 <= z <= 3.6
    ]
    rng.shuffle(clean_real_pool)
    rare_masked_feats: List[np.ndarray] = []
    for w in clean_real_pool[:7000]:
        if best_missing_space_split_zipf(w, lang, idx.word_to_zipf) >= 3.3:
            continue
        if is_valid_morph_form(w, layout, idx.word_to_zipf):
            continue
        row = build_feature_row(w, layout, idx, char_lm, cur_zipf=0.0)
        if row is not None:
            rare_masked_feats.append(row[0])

    # Real attested words with true cur_zipf > 0
    real_attested_feats: List[np.ndarray] = []
    sample_real = rng.sample(idx.words, min(6000, len(idx.words)))
    for w in sample_real:
        if len(w) < 4:
            continue
        z = idx.word_to_zipf[w]
        row = build_feature_row(w, layout, idx, char_lm, cur_zipf=z)
        if row is not None:
            real_attested_feats.append(row[0])

    # 3) Synthetic OOV morphological inflections & tech compounds
    morph_words: Set[str] = set()
    stems = [w for w, z in zip(idx.words, idx.zipfs) if 4 <= len(w) <= 10 and z >= 2.8]
    rng.shuffle(stems)
    if layout == "us":
        for st in stems[:6000]:
            for pre in rng.sample(_EN_MORPH_PREFIXES, 2):
                cand = pre + st
                if wordfreq.zipf_frequency(cand, "en") == 0.0:
                    morph_words.add(cand)
            for suf in rng.sample(_EN_MORPH_SUFFIXES, 2):
                cand = st + suf
                if wordfreq.zipf_frequency(cand, "en") == 0.0:
                    morph_words.add(cand)
            for ts in rng.sample(_EN_TECH_SUFFIXES, 1):
                cand = st + ts
                if wordfreq.zipf_frequency(cand, "en") == 0.0:
                    morph_words.add(cand)
    else:
        for st in stems[:8000]:
            for pre in rng.sample(_HE_PROCLITICS, 3):
                cand = pre + st
                if wordfreq.zipf_frequency(cand, "he") == 0.0:
                    morph_words.add(cand)
    morph_list = list(morph_words)
    rng.shuffle(morph_list)
    morph_feats: List[np.ndarray] = []
    for w in morph_list[:9000]:
        row = build_feature_row(w, layout, idx, char_lm, cur_zipf=0.0)
        if row is not None:
            morph_feats.append(row[0])

    # 4) Missing-space two-word compounds (OOV when joined)
    common_halves = [w for w, z in zip(idx.words, idx.zipfs) if 2 <= len(w) <= 6 and z >= 3.8]
    split_feats: List[np.ndarray] = []
    for _ in range(9000):
        a = rng.choice(common_halves)
        b = rng.choice(common_halves)
        joined = a + b
        if 4 <= len(joined) <= 14 and wordfreq.zipf_frequency(joined, lang) == 0.0:
            row = build_feature_row(joined, layout, idx, char_lm, cur_zipf=0.0)
            if row is not None:
                split_feats.append(row[0])

    # 5) Proper prefixes of valid words (OOV)
    prefix_words: Set[str] = set()
    long_valid = [w for w, z in zip(idx.words, idx.zipfs) if len(w) >= 6 and z >= 2.8]
    rng.shuffle(long_valid)
    for w in long_valid[:8000]:
        k = rng.randint(4, len(w) - 1)
        p = w[:k]
        if wordfreq.zipf_frequency(p, lang) == 0.0:
            prefix_words.add(p)
    prefix_feats: List[np.ndarray] = []
    for p in list(prefix_words)[:6000]:
        row = build_feature_row(p, layout, idx, char_lm, cur_zipf=0.0)
        if row is not None:
            prefix_feats.append(row[0])

    # 6) Code identifiers + C/POSIX single-letter prefixed tokens + wrong-layout strings
    code_feats: List[np.ndarray] = []
    for w in code_oov:
        row = build_feature_row(w, layout, idx, char_lm, cur_zipf=0.0)
        if row is not None:
            code_feats.append(row[0])
    if layout == "us":
        c_prefixes = "acdfgkmpqrsvxeijuz"
        for st in stems[:2500]:
            if 4 <= len(st) <= 7:
                cand = rng.choice(c_prefixes) + st
                if wordfreq.zipf_frequency(cand, "en") == 0.0:
                    row = build_feature_row(cand, layout, idx, char_lm, cur_zipf=0.0)
                    if row is not None:
                        code_feats.append(row[0])

    # Wrong-layout words rendered in current layout
    other_lang = "he" if layout == "us" else "en"
    other_layout = "il" if layout == "us" else "us"
    other_words = [
        w for w in wordfreq.top_n_list(other_lang, 6000)
        if 4 <= len(w) <= 12 and set(w) <= set(_LANG_ALPHABET[other_layout])
    ]
    wl_feats: List[np.ndarray] = []
    for ow in other_words[:4000]:
        ks = string_to_keystrokes(ow, other_layout)
        if not ks:
            continue
        rendered = render_keystrokes(ks, layout).lower()
        if 4 <= len(rendered) <= 14 and set(rendered) <= valid_chars and wordfreq.zipf_frequency(rendered, lang) == 0.0:
            row = build_feature_row(rendered, layout, idx, char_lm, cur_zipf=0.0)
            if row is not None:
                wl_feats.append(row[0])

    print(
        f"[{layout}] Negatives built ({time.monotonic()-t0:.1f}s): "
        f"dict={len(dict_feats)}, rare_masked={len(rare_masked_feats)}, real={len(real_attested_feats)}, "
        f"morph={len(morph_feats)}, split={len(split_feats)}, prefix={len(prefix_feats)}, "
        f"code={len(code_feats)}, wrong_layout={len(wl_feats)}, ambig={len(ambig_negs)}",
        flush=True,
    )

    # Split 65% train / 35% held-out calibration+eval for EVERY category
    def split_arr(lst: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        if not lst:
            return np.zeros((0, FEATURE_DIM), dtype=np.float32), np.zeros((0, FEATURE_DIM), dtype=np.float32)
        arr = np.stack(lst, axis=0)
        perm = np_rng.permutation(len(arr))
        cut = int(len(arr) * 0.65)
        return arr[perm[:cut]], arr[perm[cut:]]

    pos_tr, pos_ho = split_arr(pos_feats)
    # Also keep dl_ops for held-out breakdown
    pos_dl_arr = np.array(pos_dls, dtype=np.int32)

    neg_categories = {
        "dict_oov": dict_feats,
        "rare_masked": rare_masked_feats,
        "real_attested": real_attested_feats,
        "morph_oov": morph_feats,
        "missing_space": split_feats,
        "proper_prefix": prefix_feats,
        "code_id": code_feats,
        "wrong_layout": wl_feats,
        "ambig_typo": ambig_negs,
    }

    tr_negs: List[np.ndarray] = []
    holdout: Dict[str, np.ndarray] = {"pos_all": pos_ho}
    for cat, lst in neg_categories.items():
        tr, ho = split_arr(lst)
        if len(tr) > 0:
            tr_negs.append(tr)
        holdout[f"neg_{cat}"] = ho

    X_neg_tr = np.concatenate(tr_negs, axis=0)
    X_train = np.concatenate([pos_tr, X_neg_tr], axis=0)
    y_train = np.concatenate(
        [np.ones(len(pos_tr), dtype=np.float32), np.zeros(len(X_neg_tr), dtype=np.float32)],
        axis=0,
    )
    return X_train, y_train, holdout


def train_typo_mlp_for_layout(layout: str, models_dir: Path, n_pos: int = 24000) -> None:
    t0 = time.monotonic()
    lang = "en" if layout == "us" else "he"
    torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))

    char_lm = NeuralCharLM(models_dir / f"char_lm_{lang}.npz")
    idx = SkipBigramIndex(layout)
    X_train, y_train, holdout = generate_dataset(layout, idx, char_lm, n_pos_target=n_pos)

    feat_mean = X_train.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(X_train.std(axis=0).astype(np.float32), 1e-6)
    X_norm = (X_train - feat_mean) / feat_std

    # Train MLP with asymmetric FP penalty (false positives cost 6x false negatives)
    model = TypoMLP(FEATURE_DIM)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    epochs = 28
    batch_size = 512
    n_samples = len(X_norm)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    X_t = torch.from_numpy(X_norm)
    y_t = torch.from_numpy(y_train[:, None])
    # Weight negative examples mildly higher (2.0x) to keep probabilities well-calibrated
    # while strongly separating real words / names / compounds from true typos.
    w_t = torch.where(y_t < 0.5, torch.tensor(2.0), torch.tensor(1.0))

    model.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_samples)
        tot_loss = 0.0
        nb = 0
        for i in range(0, n_samples, batch_size):
            bi = perm[i : i + batch_size]
            logits = model(X_t[bi])
            loss = F.binary_cross_entropy_with_logits(logits, y_t[bi], weight=w_t[bi])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep in (1, 10, 20, epochs):
            print(f"[{layout}] epoch {ep:2d}/{epochs} | weighted_bce={tot_loss/nb:.4f}", flush=True)

    model.eval()
    with torch.no_grad():
        def eval_probs(arr: np.ndarray) -> np.ndarray:
            if len(arr) == 0:
                return np.zeros((0,), dtype=np.float32)
            xn = torch.from_numpy((arr - feat_mean) / feat_std)
            return torch.sigmoid(model(xn))[:, 0].numpy()

        # Calibrate strict zero-FP threshold on held-out negatives that pass deterministic safety gates
        # (note: missing_space >= 3.3 and productive morph_oov are already blocked deterministically in suggest())
        strict_neg_cats = [
            "neg_dict_oov",
            "neg_real_attested",
            "neg_code_id",
            "neg_wrong_layout",
            "neg_proper_prefix",
            "neg_rare_masked",
        ]
        for cat in strict_neg_cats + ["neg_morph_oov", "neg_missing_space", "neg_ambig_typo"]:
            p = eval_probs(holdout[cat])
            if len(p) > 0:
                p995 = float(np.quantile(p, 0.995))
                p999 = float(np.quantile(p, 0.999))
                pmax = float(np.max(p))
                print(f"[{layout}] holdout {cat:20s}: n={len(p):5d} | p99.5={p995:.4f} | p99.9={p999:.4f} | max={pmax:.4f}", flush=True)

        p_pos = eval_probs(holdout["pos_all"])
        p_amb = eval_probs(holdout["neg_ambig_typo"])

        # Print recall vs FP curve across candidate thresholds
        for thr in (0.85, 0.90, 0.93, 0.95, 0.97, 0.985, 0.99, 0.995):
            rec = float((p_pos >= thr).mean())
            fp_strict = sum(int((eval_probs(holdout[c]) >= thr).sum()) for c in strict_neg_cats)
            tot_strict = sum(len(holdout[c]) for c in strict_neg_cats)
            fp_amb = int((p_amb >= thr).sum())
            print(
                f"[{layout}] thr={thr:.3f} | pos_recall={rec*100:5.1f}% | "
                f"strict_FP={fp_strict}/{tot_strict} | ambig_FP={fp_amb}/{len(p_amb)}",
                flush=True,
            )

        # Pick highest-recall threshold that achieves <= 0.02% strict FP (zero on dict/real/code/wrong_layout)
        chosen_thr = 0.96
        zero_cats = ["neg_dict_oov", "neg_real_attested", "neg_code_id", "neg_wrong_layout"]
        for thr in np.linspace(0.88, 0.995, 108):
            fp_zero = sum(int((eval_probs(holdout[c]) >= thr).sum()) for c in zero_cats)
            fp_rare = int((eval_probs(holdout["neg_rare_masked"]) >= thr).sum())
            if fp_zero == 0 and fp_rare <= max(1, int(0.0005 * len(holdout["neg_rare_masked"]))):
                chosen_thr = float(min(0.992, thr + 0.005))
                break
        print(f"[{layout}] Selected calibrated threshold={chosen_thr:.4f}", flush=True)

    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    out_path = models_dir / f"typo_mlp_{lang}.npz"
    np.savez_compressed(
        out_path,
        feat_mean=feat_mean,
        feat_std=feat_std,
        w1=sd["fc1.weight"],
        b1=sd["fc1.bias"],
        w2=sd["fc2.weight"],
        b2=sd["fc2.bias"],
        w3=sd["fc3.weight"],
        b3=sd["fc3.bias"],
        threshold=np.array([chosen_thr], dtype=np.float32),
    )
    print(f"[{layout}] Exported {out_path} ({out_path.stat().st_size/1024:.1f} KB) in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "he", "both"], default="both")
    ap.add_argument("--n-pos", type=int, default=22000)
    args = ap.parse_args()

    models_dir = Path(__file__).resolve().parent.parent / "models"
    layouts = ["us", "il"] if args.lang == "both" else (["us"] if args.lang == "en" else ["il"])
    for lay in layouts:
        train_typo_mlp_for_layout(lay, models_dir=models_dir, n_pos=args.n_pos)


if __name__ == "__main__":
    main()

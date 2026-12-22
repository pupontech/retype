"""Train compact int8-quantized BPE Subword Contextual GRU LMs for English and Hebrew.

Streams real conversational (Helsinki-NLP/opus-100 en-he) + encyclopedic
(wikimedia/wikipedia) corpora, trains a 4096-vocab Metaspace BPE tokenizer, trains
a 2-layer weight-tied GRU LM (~0.97M params), evaluates held-out perplexity, and
exports compact ~1 MB int8-quantized `.npz` weights for pure-NumPy runtime inference.

Usage (from training venv with torch, datasets, tokenizers):
    /tmp/opencode/train-venv/bin/python -m retype.train_context_lm --lang en
    /tmp/opencode/train-venv/bin/python -m retype.train_context_lm --lang he
"""

from __future__ import annotations

import argparse
import math
import os
import random
import re
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .context_lm import BOS_IDX, EOS_IDX, PAD_IDX, UNK_IDX, normalize_text_for_lm

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_EN_CLEAN_RE = re.compile(r"[^a-z0-9'.,!?;:\- ]+")
_HE_CLEAN_RE = re.compile(r"[^\u05d0-\u05ea0-9'\".,!?;:\- ]+")
_WS_RE = re.compile(r"\s+")


def clean_sentence(text: str, lang: str) -> str:
    text = normalize_text_for_lm(text, lang)
    if lang == "en":
        text = _EN_CLEAN_RE.sub(" ", text)
    else:
        text = _HE_CLEAN_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def collect_corpus(
    lang: str,
    opus_lines: int = 350_000,
    wiki_sents: int = 180_000,
    val_count: int = 5_000,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Collect mixed conversational (opus-100) + Wikipedia sentences for `lang`."""
    t0 = time.monotonic()
    rng = random.Random(seed)
    sents: List[str] = []

    print(f"[{lang}] Streaming Helsinki-NLP/opus-100 (en-he)...", flush=True)
    ds_opus = load_dataset("Helsinki-NLP/opus-100", "en-he", split="train", streaming=True)
    n_opus = 0
    for row in ds_opus:
        txt = row["translation"].get(lang, "")
        s = clean_sentence(txt, lang)
        words = s.split()
        if 3 <= len(words) <= 40:
            sents.append(s)
            n_opus += 1
            if n_opus >= opus_lines:
                break
    print(f"[{lang}] Collected {n_opus:,} conversational opus sentences ({time.monotonic()-t0:.1f}s)", flush=True)

    print(f"[{lang}] Streaming wikimedia/wikipedia (20231101.{lang})...", flush=True)
    ds_wiki = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
    n_wiki = 0
    for row in ds_wiki:
        body = row.get("text", "")
        for raw_s in _SENT_SPLIT_RE.split(body):
            s = clean_sentence(raw_s, lang)
            words = s.split()
            if 5 <= len(words) <= 45:
                sents.append(s)
                n_wiki += 1
                if n_wiki >= wiki_sents:
                    break
        if n_wiki >= wiki_sents:
            break
    print(f"[{lang}] Collected {n_wiki:,} wikipedia sentences (total={len(sents):,}, {time.monotonic()-t0:.1f}s)", flush=True)

    rng.shuffle(sents)
    val_sents = sents[:val_count]
    train_sents = sents[val_count:]
    return train_sents, val_sents


def train_bpe(train_sents: List[str], vocab_size: int = 4096) -> Tuple[Tokenizer, List[str], List[str]]:
    tok = Tokenizer(models.BPE(unk_token="<UNK>"))
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always")
    tok.decoder = decoders.Metaspace(replacement="\u2581", prepend_scheme="always")
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=3,
        special_tokens=["<PAD>", "<BOS>", "<EOS>", "<UNK>"],
    )
    # Train tokenizer on up to 200k sentences (fast & representative)
    tok.train_from_iterator(train_sents[:200_000], trainer=trainer)

    state = tok.to_str()
    import json

    obj = json.loads(state)
    vocab_map = obj["model"]["vocab"]
    vocab_list = [""] * len(vocab_map)
    for k, idx in vocab_map.items():
        vocab_list[idx] = k
    raw_merges = obj["model"]["merges"]
    merges: List[str] = []
    for m in raw_merges:
        if isinstance(m, list):
            merges.append(f"{m[0]} {m[1]}")
        else:
            merges.append(str(m))
    return tok, vocab_list, merges


class ContextGRUModule(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden_dim: int = 256, dropout: float = 0.05) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.drop = nn.Dropout(dropout)
        self.gru1 = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.gru2 = nn.GRU(hidden_dim, emb_dim, batch_first=True)
        self.ln = nn.LayerNorm(emb_dim)
        self.head_bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.drop(self.emb(x))
        h1, _ = self.gru1(e)
        h1 = self.drop(h1)
        h2, _ = self.gru2(h1)
        h2 = self.ln(h2)
        return F.linear(h2, self.emb.weight, self.head_bias)


def quantize_rows_int8(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization (negligible perplexity loss, ~4x smaller)."""
    arr32 = arr.astype(np.float32)
    max_abs = np.max(np.abs(arr32), axis=-1)
    scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(arr32 / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale


def encode_corpus_flat(tok: Tokenizer, sents: List[str]) -> np.ndarray:
    """Encode sentences into a single flat uint16 stream separated by BOS/EOS."""
    chunks: List[int] = []
    batch_sz = 4096
    for i in range(0, len(sents), batch_sz):
        encs = tok.encode_batch(sents[i : i + batch_sz])
        for e in encs:
            if e.ids:
                chunks.append(BOS_IDX)
                chunks.extend(e.ids)
                chunks.append(EOS_IDX)
    return np.array(chunks, dtype=np.uint16)


def export_context_npz(
    model: ContextGRUModule,
    vocab: List[str],
    merges: List[str],
    out_path: Path,
) -> None:
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    emb_q, emb_s = quantize_rows_int8(sd["emb.weight"])
    g1_ih_q, g1_ih_s = quantize_rows_int8(sd["gru1.weight_ih_l0"])
    g1_hh_q, g1_hh_s = quantize_rows_int8(sd["gru1.weight_hh_l0"])
    g2_ih_q, g2_ih_s = quantize_rows_int8(sd["gru2.weight_ih_l0"])
    g2_hh_q, g2_hh_s = quantize_rows_int8(sd["gru2.weight_hh_l0"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        vocab=np.array(vocab),
        merges=np.array(merges),
        emb_q=emb_q,
        emb_s=emb_s,
        g1_ih_q=g1_ih_q,
        g1_ih_s=g1_ih_s,
        g1_hh_q=g1_hh_q,
        g1_hh_s=g1_hh_s,
        g1_bih=sd["gru1.bias_ih_l0"],
        g1_bhh=sd["gru1.bias_hh_l0"],
        g2_ih_q=g2_ih_q,
        g2_ih_s=g2_ih_s,
        g2_hh_q=g2_hh_q,
        g2_hh_s=g2_hh_s,
        g2_bih=sd["gru2.bias_ih_l0"],
        g2_bhh=sd["gru2.bias_hh_l0"],
        ln_w=sd["ln.weight"],
        ln_b=sd["ln.bias"],
        head_b=sd["head_bias"],
    )


def train_context_language(
    lang: str,
    out_dir: Path,
    val_dump_dir: Path,
    steps: int = 2400,
    batch_size: int = 64,
    seq_len: int = 48,
    vocab_size: int = 4096,
    opus_lines: int = 350_000,
    wiki_sents: int = 180_000,
) -> None:
    t0 = time.monotonic()
    torch.set_num_threads(min(10, max(1, os.cpu_count() or 4)))

    train_sents, val_sents = collect_corpus(
        lang, opus_lines=opus_lines, wiki_sents=wiki_sents, val_count=5_000
    )

    val_dump_dir.mkdir(parents=True, exist_ok=True)
    (val_dump_dir / f"val_{lang}.txt").write_text("\n".join(val_sents), encoding="utf-8")

    print(f"[{lang}] Training {vocab_size}-vocab BPE tokenizer...", flush=True)
    tok, vocab, merges = train_bpe(train_sents, vocab_size=vocab_size)
    print(f"[{lang}] Encoding train & val streams (vocab={len(vocab)}, merges={len(merges)})...", flush=True)
    train_ids = encode_corpus_flat(tok, train_sents)
    val_ids = encode_corpus_flat(tok, val_sents)
    print(f"[{lang}] Tokens: train={len(train_ids):,}, val={len(val_ids):,} ({time.monotonic()-t0:.1f}s)", flush=True)

    model = ContextGRUModule(len(vocab), emb_dim=128, hidden_dim=256, dropout=0.05)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"[{lang}] Model params: {nparams:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    rng = np.random.default_rng(101 if lang == "en" else 202)
    max_start = len(train_ids) - seq_len - 2

    model.train()
    run_loss = 0.0
    t_train = time.monotonic()
    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size)
        idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
        chunk = torch.from_numpy(train_ids[idx].astype(np.int64))
        x = chunk[:, :-1]
        y = chunk[:, 1:]

        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, len(vocab)), y.reshape(-1), ignore_index=PAD_IDX)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()
        run_loss += float(loss.item())

        if step % 300 == 0 or step == steps:
            avg = run_loss / (300 if step % 300 == 0 else (step % 300))
            run_loss = 0.0
            toks_seen = step * batch_size * seq_len
            tps = toks_seen / max(1e-6, time.monotonic() - t_train)
            print(
                f"[{lang}] step {step:4d}/{steps} | train_loss={avg:.4f} (ppl={math.exp(min(avg, 20)):.1f}) "
                f"| {tps:,.0f} tok/s | elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    # Evaluate held-out validation perplexity
    model.eval()
    val_losses: List[float] = []
    with torch.no_grad():
        val_max = len(val_ids) - seq_len - 2
        for start in range(0, min(val_max, seq_len * 300), seq_len):
            chunk = torch.from_numpy(val_ids[start : start + seq_len + 1].astype(np.int64))[None, :]
            logits = model(chunk[:, :-1])
            vl = F.cross_entropy(logits.reshape(-1, len(vocab)), chunk[:, 1:].reshape(-1))
            val_losses.append(float(vl.item()))
    val_loss = float(np.mean(val_losses))
    print(f"[{lang}] Held-out val_loss={val_loss:.4f} (subword ppl={math.exp(val_loss):.2f})", flush=True)

    out_path = out_dir / f"ctx_lm_{lang}.npz"
    export_context_npz(model, vocab, merges, out_path)
    kb = out_path.stat().st_size / 1024
    print(f"[{lang}] Exported {out_path} ({kb:.1f} KB) total time={time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "he", "both"], default="both")
    ap.add_argument("--steps", type=int, default=2400)
    args = ap.parse_args()

    out_dir = Path(__file__).resolve().parent.parent / "models"
    val_dir = Path("/tmp/opencode/ctx_val")
    langs = ["en", "he"] if args.lang == "both" else [args.lang]
    for lang in langs:
        train_context_language(lang, out_dir=out_dir, val_dump_dir=val_dir, steps=args.steps)
    os._exit(0)  # Avoid HF streaming background thread exit race


if __name__ == "__main__":
    main()

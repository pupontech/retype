#!/usr/bin/env python3
"""Export Python wordfreq EN/HE frequency tables into compact binary files for Rust."""

from __future__ import annotations

import gzip
import math
import struct
import sys
from pathlib import Path

import wordfreq

MAGIC = b"RTWF"
VERSION = 1


def export_lang(lang: str, out_path: Path) -> None:
    freq_dict = wordfreq.get_frequency_dict(lang)
    # Sort descending by frequency so top_n_list(n) is simply the first n entries.
    items = sorted(freq_dict.items(), key=lambda kv: (-kv[1], kv[0]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wb", compresslevel=9) as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", VERSION, len(items)))
        for word, freq in items:
            if freq <= 0.0:
                z_u16 = 0
            else:
                z = max(0.0, min(9.999, math.log10(freq) + 9.0))
                z_u16 = int(round(z * 1000.0))
            wb = word.encode("utf-8")
            f.write(struct.pack("<HH", z_u16, len(wb)))
            f.write(wb)
    print(f"Exported {lang}: {len(items):,} words -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    for lang in ("en", "he"):
        export_lang(lang, models_dir / f"wordfreq_{lang}.bin.gz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

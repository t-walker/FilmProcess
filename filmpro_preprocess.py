#!/usr/bin/env python3
"""
Pre-clean film negatives for FilmLab — neutralize the orange mask up front.
=========================================================================
FilmLab's software inversion commonly leaves a red cast. Empirically FilmLab
honors its INPUT, so we can remove the cast at its physical source: the orange
integral mask. This tool "white-balances off the film base" on the RAW negative
(automating the manual Lightroom step), then writes a mask-neutralized 16-bit
TIFF that FilmLab inverts from a much cleaner start.

It is ROLL-LOCKED: one set of base-neutralizing gains is measured across the
whole roll and applied to every frame, so the roll stays consistent.

Safe by default: DRY RUN unless you pass --apply.

Examples
--------
    # See the measured film base + gains (no files written):
    python3 filmpro_preprocess.py ~/Pictures/2026-06-17

    # Write pre-cleaned 16-bit TIFFs (default: <folder>/preclean):
    python3 filmpro_preprocess.py ~/Pictures/2026-06-17 --apply

    # Then open the 'preclean' folder in FilmLab and convert as usual.
"""

import os
import argparse

import numpy as np

import filmpro_core as fp


def main():
    ap = argparse.ArgumentParser(
        description="Neutralize the film base on raw negatives before FilmLab.")
    ap.add_argument("folder", nargs="?", default=".",
                    help="Folder containing raw negatives (NEF, CR2, ARW, ...).")
    ap.add_argument("--out", default=None,
                    help="Output folder (default: <folder>/preclean).")
    ap.add_argument("--pct", type=float, default=99.5,
                    help="Film-base percentile (default 99.5).")
    ap.add_argument("--suffix", default="_preclean",
                    help="Filename suffix for outputs (default _preclean).")
    ap.add_argument("--apply", action="store_true",
                    help="Actually write TIFFs (otherwise dry-run).")
    args = ap.parse_args()

    if not fp._HAS_RAWPY:
        print("rawpy is not installed.  Install it with:  pip install rawpy")
        return

    folder = os.path.expanduser(args.folder)
    paths = fp.list_raw(folder)
    if not paths:
        print(f"No raw files found in {folder}")
        return
    out_dir = args.out or os.path.join(folder, "preclean")

    print(f"Folder    : {folder}")
    print(f"Raw files : {len(paths)}")

    def cb(done, total):
        print(f"\r  measuring film base  {done}/{total}", end="", flush=True)

    base = fp.estimate_roll_base(paths, pct=args.pct, progress=cb)
    print()
    gains = fp.base_gains(base)
    np.set_printoptions(precision=3, suppress=True)
    print(f"film base (linear R/G/B) : {base}")
    print(f"neutralizing gains R/G/B : {gains}")

    if not args.apply:
        print(f"\nDRY RUN — would write {len(paths)} pre-cleaned 16-bit TIFF(s) "
              f"to:\n  {out_dir}\nRe-run with --apply to write them.")
        return

    def cb2(done, total):
        print(f"\r  writing TIFFs  {done}/{total}", end="", flush=True)

    _, outs = fp.preprocess_negative(paths, out_dir, roll_base=base,
                                     pct=args.pct, suffix=args.suffix,
                                     progress=cb2)
    print()
    print(f"Wrote {len(outs)} pre-cleaned 16-bit TIFF(s) to:\n  {out_dir}")
    print("Open that folder in FilmLab and convert as usual — the red cast "
          "should be much reduced.")


if __name__ == "__main__":
    main()

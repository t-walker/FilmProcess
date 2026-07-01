"""
Lock a consistent white balance across a roll of FilmLab .fprc sidecars.
=======================================================================
FilmLab's per-frame *auto* color balance makes a roll jump around and, for this
CineStill 50D set, leaves a warm/red cast. This tool overwrites the effective
colour-balance filters (`magentaFilter` / `yellowFilter`) on every matching
frame with ONE locked value, so a re-export from FilmLab is roll-consistent.

It only touches frames whose film profile short-name matches `--film`
(default C50D), leaves per-frame `exposure` alone (that legitimately varies by
scene), and leaves `autoAdjustments` untouched so FilmLab treats the new values
as a manual override instead of re-running auto.

Safe by default: it's a DRY RUN unless you pass `--apply`, and `--apply` backs
up every sidecar first.

Examples
--------
    # See what would change (no writes):
    python3 fix_fprc_wb.py

    # Apply locked WB (magenta = roll median, yellow = 0.62):
    python3 fix_fprc_wb.py --apply --magenta median --yellow 0.62
"""

import os
import glob
import shutil
import argparse
import datetime as dt

import cbor2


def load_fprc(path):
    with open(path, "rb") as f:
        return cbor2.load(f)


def process_props(doc):
    return doc["properties"]["processorProperties"]["process"]["properties"]


def film_shortname(doc):
    return process_props(doc)["filmProfile"]["properties"]["shortName"]


def collect(folder, film):
    """Return [(path, doc, props)] for sidecars whose film matches `film`."""
    rows = []
    for p in sorted(glob.glob(os.path.join(folder, "*.fprc"))):
        try:
            doc = load_fprc(p)
            props = process_props(doc)
            if film_shortname(doc) == film:
                rows.append((p, doc, props))
        except Exception as e:  # noqa: BLE001
            print(f"  ! skip {os.path.basename(p)}: {e}")
    return rows


def median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def resolve_target(spec, values):
    """`spec` is a float string or the word 'median'."""
    if str(spec).lower() == "median":
        return median(values)
    return float(spec)


def main():
    ap = argparse.ArgumentParser(description="Lock consistent WB across FilmLab .fprc sidecars.")
    ap.add_argument("folder", nargs="?",
                    default=os.path.expanduser("~/Pictures/2026-06-17"),
                    help="Folder containing .fprc sidecars (default: ~/Pictures/2026-06-17)")
    ap.add_argument("--film", default="C50D",
                    help="Only edit frames on this film profile short-name (default C50D)")
    ap.add_argument("--magenta", default="median",
                    help="Locked magentaFilter value, or 'median' (default median)")
    ap.add_argument("--yellow", default="median",
                    help="Locked yellowFilter value, or 'median' (default median)")
    ap.add_argument("--apply", action="store_true",
                    help="Actually write changes (otherwise dry-run)")
    args = ap.parse_args()

    rows = collect(args.folder, args.film)
    if not rows:
        print(f"No '{args.film}' sidecars found in {args.folder}")
        return

    mags = [pr["magentaFilter"] for _, _, pr in rows]
    yels = [pr["yellowFilter"] for _, _, pr in rows]
    tgt_m = resolve_target(args.magenta, mags)
    tgt_y = resolve_target(args.yellow, yels)

    print(f"Folder : {args.folder}")
    print(f"Film   : {args.film}  ({len(rows)} frames)")
    print(f"magentaFilter  current med {median(mags):+.3f}  ->  locked {tgt_m:+.3f}")
    print(f"yellowFilter   current med {median(yels):+.3f}  ->  locked {tgt_y:+.3f}")
    print(f"exposure       left per-frame (unchanged)\n")

    print(f"{'frame':16} {'magenta old->new':>22} {'yellow old->new':>22}")
    for p, _, pr in rows:
        name = os.path.basename(p)
        print(f"{name:16} {pr['magentaFilter']:+8.3f} -> {tgt_m:+8.3f}   "
              f"{pr['yellowFilter']:+8.3f} -> {tgt_y:+8.3f}")

    if not args.apply:
        print("\nDRY RUN — no files written. Re-run with --apply to commit.")
        return

    backup = os.path.join(
        args.folder, "fprc_backup_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    os.makedirs(backup, exist_ok=True)
    for p in glob.glob(os.path.join(args.folder, "*.fprc")):
        shutil.copy2(p, os.path.join(backup, os.path.basename(p)))
    print(f"\nBacked up all sidecars to: {backup}")

    for p, doc, pr in rows:
        pr["magentaFilter"] = float(tgt_m)
        pr["yellowFilter"] = float(tgt_y)
        with open(p, "wb") as f:
            cbor2.dump(doc, f)
    print(f"Updated {len(rows)} sidecar(s). Re-export these frames in FilmLab to apply.")


if __name__ == "__main__":
    main()

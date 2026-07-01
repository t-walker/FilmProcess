"""
FilmLab Batch Lab-Look Cleanup
==============================
A roll-consistent cleanup/grade pass for images ALREADY converted in FilmLab
(or any negative converter). It does NOT re-invert. It:

  1. Analyses the whole roll ONCE and derives a single locked transform:
       * luminance black/white points (median across the roll) -> consistent
         contrast/exposure, applied equally to all channels (no colour shift).
       * white-balance gains from near-neutral pixels (median across the roll)
         -> removes the residual cast that FilmLab's per-frame auto leaves,
         the SAME way for every frame (this is what kills the "jumpy roll").
  2. Applies that locked transform to every frame.
  3. Adds a film "lab look": a gentle filmic S-curve with lifted (matte) blacks
     and a highlight shoulder, plus luminance-weighted split-toning
     (cyan/teal shadows + warm highlights) that emulates the Fuji Frontier /
     Noritsu character. A small magenta-shadow guard prevents the classic
     software-inversion magenta.

This is the "calibrate once per roll, apply to all" principle used by minilab
scanners and Negative Lab Pro's roll analysis.

The processing functions are import-safe and unit-testable.

CLI:
    python filmlab_batch.py <input_folder> [--out FOLDER]
                            [--look frontier|noritsu|neutral]
                            [--contrast 1.4] [--black-lift 0.04]
"""

import os
import glob
import argparse
import numpy as np
from PIL import Image

ANALYSIS_MAX = 700          # downsample edge for the roll-analysis pass
EXTS = ("*.tif", "*.tiff", "*.jpg", "*.jpeg", "*.png")


# ---------------------------------------------------------------------------
# Colour space helpers (work in linear light for levels + white balance)
# ---------------------------------------------------------------------------
def srgb_to_linear(x):
    a = 0.055
    return np.where(x <= 0.04045, x / 12.92, ((x + a) / (1 + a)) ** 2.4)


def linear_to_srgb(x):
    a = 0.055
    x = np.clip(x, 0.0, None)
    return np.where(x <= 0.0031308, x * 12.92, (1 + a) * np.power(x, 1 / 2.4) - a)


def load_rgb(path, max_side=None):
    im = Image.open(path).convert("RGB")
    if max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side))
    return np.asarray(im, dtype=np.float32) / 255.0


LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def luminance(a):
    return a @ LUMA


# ---------------------------------------------------------------------------
# Look presets
# ---------------------------------------------------------------------------
# split-tone vectors are tiny additive RGB nudges (display-referred).
LOOKS = {
    "neutral": dict(
        shadow_tint=np.array([0.0, 0.0, 0.0], np.float32),
        highlight_tint=np.array([0.0, 0.0, 0.0], np.float32),
        saturation=1.0, contrast=1.25, black_lift=0.02,
    ),
    "frontier": dict(
        # warm, punchy: strong teal shadows + warm highlights/skin (the Fuji look)
        shadow_tint=np.array([-0.014, 0.012, 0.026], np.float32),
        highlight_tint=np.array([0.030, 0.010, -0.028], np.float32),
        saturation=1.10, contrast=1.55, black_lift=0.050,
    ),
    "noritsu": dict(
        # cooler, cleaner, more neutral than Frontier
        shadow_tint=np.array([-0.004, 0.004, 0.010], np.float32),
        highlight_tint=np.array([0.006, 0.004, -0.004], np.float32),
        saturation=1.05, contrast=1.40, black_lift=0.028,
    ),
}


# ---------------------------------------------------------------------------
# Roll analysis (compute the locked transform ONCE)
# ---------------------------------------------------------------------------
def _neutral_illuminant(a_lin):
    """Estimate the illuminant from near-neutral, mid-tone pixels (linear)."""
    mx = a_lin.max(-1)
    mn = a_lin.min(-1)
    L = luminance(a_lin)
    sat = (mx - mn) / (mx + 1e-6)
    m = (sat < 0.12) & (L > 0.05) & (L < 0.95)
    if m.sum() < 200:                       # relax if too few neutral pixels
        m = (sat < 0.22) & (L > 0.03) & (L < 0.97)
    if m.sum() < 50:                        # fall back to gray-world
        return a_lin.reshape(-1, 3).mean(0)
    return a_lin[m].mean(0)


def compute_roll_transform(paths):
    """Aggregate a single locked transform from the whole roll."""
    lins = []
    for p in paths:
        try:
            lins.append(srgb_to_linear(load_rgb(p, ANALYSIS_MAX)))
        except Exception:
            continue
    if not lins:
        raise RuntimeError("No readable images found for roll analysis.")
    return transform_from_linears(lins)


def transform_from_linears(lins):
    """Build a locked transform from a list of linear-light frames."""
    blacks, whites, illums = [], [], []
    for lin in lins:
        L = luminance(lin)
        blacks.append(np.percentile(L, 0.5))
        whites.append(np.percentile(L, 99.5))
        illums.append(_neutral_illuminant(lin))
    black = float(np.median(blacks))
    white = float(np.median(whites))
    illum = np.median(np.stack(illums), axis=0)
    gains = illum[1] / np.maximum(illum, 1e-6)      # normalise to green (preserve exposure)
    gains = np.clip(gains, 0.6, 1.6).astype(np.float32)
    return {"black": black, "white": max(white, black + 1e-3), "wb_gains": gains}


def transform_from_srgb(a_srgb):
    """Convenience: derive a transform from a single sRGB frame (for previews)."""
    return transform_from_linears([srgb_to_linear(a_srgb)])


# ---------------------------------------------------------------------------
# Per-frame pipeline (apply the locked transform + look)
# ---------------------------------------------------------------------------
def _tone_curve(x, contrast, black_lift):
    """Filmic S-curve (tanh) with lifted matte blacks and a soft shoulder."""
    k = contrast
    s = 0.5 + 0.5 * np.tanh(k * (x - 0.5)) / np.tanh(k * 0.5)
    return black_lift + (1.0 - black_lift) * s


def _apply_saturation(rgb, amount):
    if amount == 1.0:
        return rgb
    L = luminance(rgb)[..., None]
    return np.clip(L + (rgb - L) * amount, 0, 1)


def _split_tone(rgb, shadow_tint, highlight_tint):
    """Luminance-weighted shadow/highlight tinting (Frontier-style)."""
    L = luminance(rgb)[..., None]
    ws = np.clip(1.0 - L / 0.5, 0.0, 1.0)        # shadows
    wh = np.clip((L - 0.5) / 0.5, 0.0, 1.0)      # highlights
    return np.clip(rgb + ws * shadow_tint + wh * highlight_tint, 0, 1)


def _magenta_guard(rgb, strength=0.5, reach=0.55):
    """Mild shadow magenta->neutral guard (green up, red/blue down in shadows)."""
    L = luminance(rgb)
    w = np.clip(1.0 - L / reach, 0.0, 1.0) ** 1.3
    mag = ((rgb[..., 0] + rgb[..., 2]) / 2 - rgb[..., 1])   # >0 means magenta
    d = (strength * w * np.clip(mag, 0, None)).astype(np.float32)
    out = rgb.copy()
    out[..., 1] += d
    out[..., 0] -= d * 0.5
    out[..., 2] -= d * 0.5
    return np.clip(out, 0, 1)


def apply_pipeline(a_srgb, transform, look):
    """Full cleanup+look pipeline for one frame (sRGB in, sRGB out, [0,1])."""
    cfg = LOOKS[look]
    lin = srgb_to_linear(a_srgb)

    # 1. Luminance levels (equal per channel -> contrast/exposure, NO colour shift)
    b, w = transform["black"], transform["white"]
    lin = np.clip((lin - b) / (w - b), 0.0, 1.0)

    # 2. White balance from roll-locked neutral-pixel gains (in linear)
    lin = np.clip(lin * transform["wb_gains"], 0.0, 1.0)

    # 3. Back to display-referred for the look
    disp = np.clip(linear_to_srgb(lin), 0.0, 1.0)

    # 4. Magenta-shadow guard (before adding the deliberate cyan tint)
    disp = _magenta_guard(disp)

    # 5. Filmic tone curve (lifted blacks + shoulder)
    disp = _tone_curve(disp, cfg["contrast"], cfg["black_lift"])

    # 6. Split-tone look + saturation
    disp = _split_tone(disp, cfg["shadow_tint"], cfg["highlight_tint"])
    disp = _apply_saturation(disp, cfg["saturation"])
    return np.clip(disp, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Folder driver
# ---------------------------------------------------------------------------
def list_images(folder):
    files = []
    for e in EXTS:
        files += glob.glob(os.path.join(folder, e))
    # de-dupe (case-insensitive globs on Windows) and sort numerically if possible
    files = sorted(set(files), key=lambda p: os.path.basename(p).lower())
    return files


def process_folder(folder, out_dir=None, look="frontier", progress_cb=None):
    files = list_images(folder)
    if not files:
        raise RuntimeError(f"No images found in {folder}")
    if out_dir is None:
        out_dir = os.path.join(folder, f"lab-look-{look}")
    os.makedirs(out_dir, exist_ok=True)

    if progress_cb:
        progress_cb(0, len(files), "Analysing roll…")
    transform = compute_roll_transform(files)

    outputs = []
    for i, p in enumerate(files, 1):
        try:
            a = load_rgb(p)                  # full resolution
        except Exception as e:
            if progress_cb:
                progress_cb(i, len(files), f"SKIP (unreadable): {os.path.basename(p)}")
            continue
        out = apply_pipeline(a, transform, look)
        base = os.path.splitext(os.path.basename(p))[0]
        dst = os.path.join(out_dir, base + ".jpg")
        Image.fromarray((out * 255).astype("uint8")).save(dst, "JPEG", quality=92)
        outputs.append(dst)
        if progress_cb:
            progress_cb(i, len(files), os.path.basename(p))
    return out_dir, outputs, transform


def main():
    ap = argparse.ArgumentParser(description="Batch lab-look cleanup for converted film scans.")
    ap.add_argument("folder", help="Folder of converted images (TIFF/JPEG/PNG)")
    ap.add_argument("--out", default=None, help="Output folder")
    ap.add_argument("--look", default="frontier", choices=list(LOOKS.keys()))
    args = ap.parse_args()

    def cb(i, n, msg):
        print(f"[{i}/{n}] {msg}")

    out_dir, outs, t = process_folder(args.folder, args.out, args.look, cb)
    print(f"\nDone. {len(outs)} files -> {out_dir}")
    print(f"Roll transform: black={t['black']:.3f} white={t['white']:.3f} "
          f"wb_gains={t['wb_gains'].round(3).tolist()}")


if __name__ == "__main__":
    main()

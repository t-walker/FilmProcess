"""
FilmPro Color — processing engine
=================================
Backend-agnostic color engine that turns already-inverted, "too red" film scans
into uniform, professional, roll-consistent color.

Core technique (the professional / minilab approach, validated on a real roll):
PER-CHANNEL 2-POINT NEUTRALIZATION, ROLL-LOCKED.
  1. Aggregate shadow (~low-luminance) and highlight (~high-luminance) pixels
     across the WHOLE selected roll.
  2. For each channel, map that channel's shadow & highlight anchors onto common
     neutral targets:  out_c = a_c * in_c + b_c.
  3. This removes the warm-shadow / cool-highlight CROSSOVER (the classic
     software-inversion "too red" look), not just a flat cast. One correction
     for the whole roll => frame-to-frame consistency.

Optional professional finishing (after neutralize): strength blend, global
warmth/tint trim, a gentle filmic tone curve (contrast + matte blacks), a
saturation trim, and an optional Frontier/Noritsu-style split-tone "look".

Everything here is GUI-independent and unit-testable. NumPy by default; an
optional PyTorch-MPS fast path is used automatically if torch is installed
(Apple Silicon GPU), otherwise it transparently falls back to NumPy.
"""

from __future__ import annotations

import os
import glob
from dataclasses import dataclass, field, asdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------
# Optional GPU backend (PyTorch MPS on Apple Silicon). Never required.
# --------------------------------------------------------------------------
try:  # pragma: no cover - exercised only when torch is installed
    import torch
    import torch.nn.functional as _F

    _HAS_TORCH = True
    if torch.backends.mps.is_available():
        _TORCH_DEVICE = "mps"
    elif torch.cuda.is_available():
        _TORCH_DEVICE = "cuda"
    else:
        _TORCH_DEVICE = None
except Exception:  # torch not installed
    _HAS_TORCH = False
    _TORCH_DEVICE = None


# --------------------------------------------------------------------------
# Optional 16-bit TIFF I/O (tifffile). PIL cannot read/write 48-bit RGB, so we
# use tifffile when available to preserve full bit depth through the pipeline.
# Falls back transparently to 8-bit PIL if tifffile is missing.
# --------------------------------------------------------------------------
try:
    import tifffile as _tifffile
    _HAS_TIFFFILE = True
except Exception:
    _HAS_TIFFFILE = False


# --------------------------------------------------------------------------
# Optional raw decoding (rawpy/libraw) for the pre-FilmLab pre-processor.
# --------------------------------------------------------------------------
try:
    import rawpy as _rawpy
    _HAS_RAWPY = True
except Exception:
    _HAS_RAWPY = False

RAW_EXTS = (".nef", ".nrw", ".cr2", ".cr3", ".arw", ".raf", ".rw2", ".dng",
            ".orf", ".pef", ".srw", ".raw", ".rwl", ".iiq", ".3fr")


def gpu_available() -> bool:
    return _HAS_TORCH and _TORCH_DEVICE is not None


def backend_name() -> str:
    if gpu_available():
        return f"GPU ({_TORCH_DEVICE})"
    return "CPU (numpy)"


IMAGE_EXTS = ("*.tif", "*.tiff", "*.jpg", "*.jpeg", "*.png")
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# Frontier / Noritsu style presets, tuned from community research (Negative Lab
# Pro preset descriptions, Richard Photo Lab). Tints are additive RGB nudges.
#   Frontier = warm & punchy: WARM (not teal) shadows, warm-amber highlights,
#             lusher saturation, strong midtone contrast, peachy skin.
#   Noritsu  = cleaner & flatter: classic GREEN lifted shadows, neutral
#             highlights, more shadow lift, medium saturation/contrast.
LOOKS = {
    "none": dict(shadow_tint=(0, 0, 0), highlight_tint=(0, 0, 0),
                 saturation=1.0, contrast=0.0, black_lift=0.0),
    "neutral": dict(shadow_tint=(0, 0, 0), highlight_tint=(0, 0, 0),
                    saturation=1.03, contrast=0.16, black_lift=0.015),
    "frontier": dict(shadow_tint=(0.010, 0.002, -0.008),
                     highlight_tint=(0.022, 0.008, -0.026),
                     saturation=1.12, contrast=0.34, black_lift=0.045),
    "noritsu": dict(shadow_tint=(0.004, 0.014, -0.010),
                    highlight_tint=(0.000, 0.002, 0.004),
                    saturation=1.05, contrast=0.22, black_lift=0.058),
}

# Film-stock emulation presets. Applied as a GENTLE nudge AFTER neutralization
# (the base is already ~neutral), scaled by Params.film_amount (0..1). Numbers
# are informed estimates from color-science research + film-community consensus
# (not manufacturer-published) and are meant to be tuned by eye. Each:
#   warmth (-1..1, + warmer), tint (-1..1, + green / - magenta),
#   saturation (multiplier), contrast (-0.15..0.15 bidirectional),
#   black_lift (0..0.1 matte blacks), shadow_tint / highlight_tint ([r,g,b]).
FILM_STOCKS = {
    "Kodak Gold 200": dict(warmth=0.18, tint=-0.03, saturation=1.06,
        contrast=0.03, black_lift=0.012,
        shadow_tint=(0.020, 0.010, -0.020), highlight_tint=(0.018, 0.012, -0.022)),
    "Kodak ColorPlus 200": dict(warmth=0.15, tint=-0.02, saturation=1.02,
        contrast=0.01, black_lift=0.022,
        shadow_tint=(0.012, 0.016, -0.020), highlight_tint=(0.020, 0.012, -0.020)),
    "Kodak UltraMax 400": dict(warmth=0.08, tint=0.01, saturation=1.10,
        contrast=0.05, black_lift=0.0,
        shadow_tint=(0.0, 0.0, 0.010), highlight_tint=(0.012, 0.0, -0.012)),
    "Kodak Pro Image 100": dict(warmth=0.10, tint=0.0, saturation=1.05,
        contrast=0.02, black_lift=0.010,
        shadow_tint=(0.010, 0.0, -0.010), highlight_tint=(0.015, 0.005, -0.010)),
    "Kodak Portra 160": dict(warmth=0.05, tint=-0.01, saturation=0.92,
        contrast=-0.03, black_lift=0.018,
        shadow_tint=(0.0, 0.0, 0.0), highlight_tint=(0.010, 0.006, -0.006)),
    "Kodak Portra 400": dict(warmth=0.08, tint=0.0, saturation=0.90,
        contrast=-0.02, black_lift=0.020,
        shadow_tint=(0.010, 0.0, -0.010), highlight_tint=(0.015, 0.008, -0.012)),
    "Kodak Portra 800": dict(warmth=0.10, tint=0.02, saturation=0.95,
        contrast=0.02, black_lift=0.015,
        shadow_tint=(0.015, 0.0, -0.010), highlight_tint=(0.015, 0.005, -0.012)),
    "Kodak Ektar 100": dict(warmth=-0.03, tint=0.01, saturation=1.18,
        contrast=0.06, black_lift=0.0,
        shadow_tint=(-0.010, 0.0, 0.020), highlight_tint=(-0.006, 0.0, 0.012)),
    "CineStill 50D": dict(warmth=0.03, tint=0.0, saturation=1.02,
        contrast=0.01, black_lift=0.012,
        shadow_tint=(0.0, 0.0, 0.0), highlight_tint=(0.020, 0.005, -0.005)),
    "CineStill 400D": dict(warmth=0.06, tint=0.0, saturation=1.00,
        contrast=0.0, black_lift=0.020,
        shadow_tint=(0.010, 0.0, -0.005), highlight_tint=(0.025, 0.008, -0.005)),
    "CineStill 800T": dict(warmth=-0.12, tint=0.02, saturation=1.00,
        contrast=0.03, black_lift=0.020,
        shadow_tint=(-0.020, 0.0, 0.040), highlight_tint=(0.030, 0.0, -0.010)),
    "Harman Phoenix 200": dict(warmth=0.06, tint=-0.02, saturation=1.15,
        contrast=0.10, black_lift=0.0,
        shadow_tint=(-0.020, 0.020, 0.010), highlight_tint=(0.030, 0.005, -0.020)),
    "Harman Phoenix II": dict(warmth=0.05, tint=-0.01, saturation=1.10,
        contrast=0.06, black_lift=0.010,
        shadow_tint=(-0.010, 0.015, 0.0), highlight_tint=(0.020, 0.005, -0.015)),
}

# Grouping for the UI dropdown (novice-friendly, by use-case).
FILM_STOCK_GROUPS = [
    ("Everyday warm", ["Kodak Gold 200", "Kodak ColorPlus 200",
                       "Kodak UltraMax 400", "Kodak Pro Image 100"]),
    ("Portrait / natural skin", ["Kodak Portra 160", "Kodak Portra 400",
                                 "Kodak Portra 800"]),
    ("Vivid & clean", ["Kodak Ektar 100"]),
    ("Cinematic", ["CineStill 50D", "CineStill 400D", "CineStill 800T"]),
    ("Experimental", ["Harman Phoenix 200", "Harman Phoenix II"]),
]


# --------------------------------------------------------------------------
# Image IO
# --------------------------------------------------------------------------
def list_images(folder: str) -> list[str]:
    files: list[str] = []
    for e in IMAGE_EXTS:
        files += glob.glob(os.path.join(folder, e))
    return sorted({p for p in files}, key=lambda p: os.path.basename(p).lower())


def _read_tiff_float(path: str):
    """Read a TIFF as float32 RGB in [0,1] preserving bit depth (8/16/32-bit).

    Returns None if tifffile is unavailable or the file can't be read this way,
    so the caller can fall back to PIL.
    """
    if not _HAS_TIFFFILE:
        return None
    try:
        a = np.asarray(_tifffile.imread(path))
    except Exception:
        return None
    if a.ndim == 2:                      # grayscale -> RGB
        a = np.stack([a] * 3, axis=-1)
    if a.ndim != 3 or a.shape[-1] < 3:
        return None
    a = a[..., :3]                       # drop alpha if present
    if a.dtype == np.uint8:
        scale = 255.0
    elif a.dtype == np.uint16:
        scale = 65535.0
    elif a.dtype in (np.uint32, np.int32):
        scale = float(np.iinfo(a.dtype).max)
    else:                                # float TIFF, assume already ~[0,1]
        f = a.astype(np.float32)
        return np.clip(f if f.max() <= 1.5 else f / max(f.max(), 1e-6), 0.0, 1.0)
    return (a.astype(np.float32) / scale)


def load_rgb(path: str, max_side: int | None = None) -> np.ndarray:
    """Load an image as float32 RGB in [0, 1]; optionally downsample.

    Full-resolution loads (``max_side`` is None, i.e. the export path) preserve
    the source bit depth for 16-bit TIFFs via tifffile. Downsampled loads
    (analysis/preview) use the fast 8-bit PIL path, where precision is moot.
    """
    if max_side is None:
        ext = os.path.splitext(path)[1].lower()
        if ext in (".tif", ".tiff"):
            arr = _read_tiff_float(path)
            if arr is not None:
                return np.ascontiguousarray(arr, dtype=np.float32)
    im = Image.open(path).convert("RGB")
    if max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side))
    return np.asarray(im, dtype=np.float32) / 255.0


def save_rgb(path: str, arr: np.ndarray, quality: int = 95,
             bits: int = 16) -> None:
    """Save float RGB [0,1] to disk.

    TIFFs are written 16-bit by default (``bits=16``) via tifffile to preserve
    headroom for archival masters; JPEG/PNG are 8-bit (JPEG has no 16-bit).
    Falls back to 8-bit if tifffile is unavailable.
    """
    arr = np.clip(arr, 0.0, 1.0)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        out = (arr * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(out).save(path, "JPEG", quality=quality)
    elif ext in (".tif", ".tiff"):
        if bits >= 16 and _HAS_TIFFFILE:
            out = (arr * 65535.0 + 0.5).astype(np.uint16)
            _tifffile.imwrite(path, out, photometric="rgb")
        else:
            out = (arr * 255.0 + 0.5).astype(np.uint8)
            Image.fromarray(out).save(path, "TIFF")
    else:
        out = (arr * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(out).save(path)


def luminance(a: np.ndarray) -> np.ndarray:
    return a @ LUMA


def _srgb_to_linear(x):
    """sRGB (0..1) -> linear light. Color/gain corrections are only physically
    correct in linear light; doing them in gamma-encoded sRGB twists hues
    (especially in shadows)."""
    if _is_torch(x):
        xc = torch.clamp(x, min=0.0)
        return torch.where(x <= 0.04045, x / 12.92, ((xc + 0.055) / 1.055) ** 2.4)
    x = np.asarray(x, np.float32)
    xc = np.clip(x, 0.0, None)
    return np.where(x <= 0.04045, x / 12.92,
                    ((xc + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _linear_to_srgb(x):
    """Linear light -> sRGB (0..1)."""
    if _is_torch(x):
        xc = torch.clamp(x, min=0.0)
        return torch.where(xc <= 0.0031308, xc * 12.92,
                           1.055 * xc ** (1.0 / 2.4) - 0.055)
    x = np.clip(np.asarray(x, np.float32), 0.0, None)
    return np.where(x <= 0.0031308, x * 12.92,
                    1.055 * x ** (1.0 / 2.4) - 0.055).astype(np.float32)


# --------------------------------------------------------------------------
# Roll analysis -> per-channel 2-point correction
# --------------------------------------------------------------------------
@dataclass
class RollCorrection:
    """Per-channel tonal neutralization.

    Each channel maps through a quadratic  out_c = A_c*x^2 + B_c*x + C_c  fitted
    through three roll anchors (shadow / mid / highlight) so all three tonal
    bands become neutral. If a channel's quadratic is not monotonic on [0,1] it
    falls back to a 2-point affine (A_c = 0) for safety.
    """
    coeffs: np.ndarray          # shape (3, 3): per channel [A, B, C]
    shadow_anchor: np.ndarray   # measured roll shadow R/G/B (0..1)
    mid_anchor: np.ndarray
    highlight_anchor: np.ndarray
    n_frames: int = 0

    def as_dict(self) -> dict:
        return {
            "coeffs": self.coeffs.round(4).tolist(),
            "shadow_anchor": (self.shadow_anchor * 255).round(1).tolist(),
            "mid_anchor": (self.mid_anchor * 255).round(1).tolist(),
            "highlight_anchor": (self.highlight_anchor * 255).round(1).tolist(),
            "n_frames": self.n_frames,
        }


def _frame_anchors(path, max_side, pcts, sat_thresh):
    """Per-channel sums for shadow / mid / highlight bands of one frame.

    Measured in LINEAR light and restricted to LOW-SATURATION (near-neutral)
    pixels, so saturated scene colors (a red car, brick, foliage) can neither
    bias the roll's neutral estimate nor get crushed by the resulting
    correction. Bands are split by linear luminance percentiles; within each
    band only pixels with chroma below `sat_thresh` contribute. If a band has
    too few neutral pixels, it falls back to using all pixels in that band."""
    a = load_rgb(path, max_side)
    flat = _srgb_to_linear(a).reshape(-1, 3)
    L = flat @ LUMA
    mx = flat.max(1)
    mn = flat.min(1)
    sat = (mx - mn) / (mx + 1e-6)
    lowsat = sat < sat_thresh
    lo, m1, m2, hi = np.percentile(L, pcts)
    bands = (L <= lo, (L >= m1) & (L <= m2), L >= hi)
    out = []
    for b in bands:
        m = b & lowsat
        if int(m.sum()) < 50:          # too few neutrals here -> use the band
            m = b
        out.append((flat[m].sum(0), int(m.sum())))
    return out


def _fit_channel(xs, ys):
    """Quadratic through 3 points; fall back to affine (A=0) if not monotonic."""
    X = np.array(xs, np.float64)
    A = np.vstack([X ** 2, X, np.ones(3)]).T
    try:
        a, b, c = np.linalg.solve(A, np.array(ys, np.float64))
    except np.linalg.LinAlgError:
        a, b, c = 0.0, 1.0, 0.0
    # monotonic increasing on [0,1]?  derivative 2a*x + b > 0
    xt = np.linspace(0, 1, 64)
    if a != 0 and np.any(2 * a * xt + b <= 0):
        # fall back to a 2-point affine through shadow & highlight anchors
        x0, x2 = xs[0], xs[2]
        y0, y2 = ys[0], ys[2]
        b = (y2 - y0) / max(x2 - x0, 1e-3)
        a = 0.0
        c = y0 - b * x0
    return np.array([a, b, c], np.float32)


def _neutral_target(
    anchor: np.ndarray,
    neutral_strength: float,
    warm_floor: float,
    warm_ceil: float,
    green_clamp: bool,
) -> np.ndarray:
    """Target color for one tonal band: a gentle, warm-clamped neutralization.

    `anchor` is the band's measured mean R/G/B. A *full* neutralization maps it
    to its luminance on every channel (pure gray), which overshoots — pulling
    already-clean frames cool/green (e.g. the 400D roll) or, combined with
    finishing, toward cream whites (the Gold roll). Instead we:

      1. move each channel only `neutral_strength` of the way to gray (a trim,
         not a full re-balance), then
      2. clamp the resulting red-vs-blue balance into a small *warm-neutral
         band* [warm_floor, warm_ceil] (fractions of the band luminance) so
         neutrals/highlights always sit slightly warm of gray — never cool,
         never cream, and
      3. optionally clamp green so neutrals never carry a green cast.
    """
    L = float(luminance(anchor))
    tgt = (anchor + float(neutral_strength) * (L - anchor)).astype(np.float32)
    m = 0.5 * (tgt[0] + tgt[2])
    rb = float(tgt[0] - tgt[2])
    lo_b, hi_b = 2.0 * float(warm_floor) * L, 2.0 * float(warm_ceil) * L
    rb = min(max(rb, lo_b), hi_b)
    tgt[0] = m + 0.5 * rb
    tgt[2] = m - 0.5 * rb
    if green_clamp:
        avg = 0.5 * (tgt[0] + tgt[2])
        if tgt[1] > avg:
            tgt[1] = avg
    return tgt


def analyze_roll(
    paths: list[str],
    max_side: int = 500,
    pcts=(15.0, 40.0, 60.0, 85.0),
    max_workers: int = 8,
    progress=None,
    neutral_strength: float = 0.85,
    warm_floor: float = 0.015,
    warm_ceil: float = 0.05,
    green_clamp: bool = True,
    sat_thresh: float = 0.15,
) -> RollCorrection:
    """Compute one roll-locked per-channel tonal neutralization for `paths`.

    The neutralization is a *gentle residual trim* toward a warm-neutral white
    point rather than a full re-balance to pure gray:

      * ``neutral_strength`` (0..1) — fraction of the measured cast to remove.
        1.0 drives neutrals fully to gray (the old behaviour); lower leaves film
        character intact while still killing the heavy software-inversion cast.
      * ``warm_floor`` / ``warm_ceil`` — the warm-neutral band (as a fraction of
        each band's luminance) that the red-vs-blue balance is clamped into, so
        whites can never drift cool/green or run away into cream.
      * ``green_clamp`` — keep neutrals from carrying a green cast.
      * ``sat_thresh`` — only pixels with chroma below this contribute to the
        neutral estimate, in LINEAR light, so genuine saturated colors are
        neither used to measure the cast nor crushed by its removal.
    """
    if not paths:
        raise ValueError("No images supplied for roll analysis.")

    sums = [np.zeros(3, np.float64) for _ in range(3)]
    counts = [0, 0, 0]
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_frame_anchors, p, max_side, pcts, sat_thresh)
                for p in paths]
        for fut in futs:
            try:
                bands = fut.result()
            except Exception:
                done += 1
                if progress:
                    progress(done, len(paths))
                continue
            for i, (s, n) in enumerate(bands):
                sums[i] += s
                counts[i] += n
            done += 1
            if progress:
                progress(done, len(paths))

    if min(counts) == 0:
        raise RuntimeError("Could not measure tonal anchors across the roll.")

    lo = (sums[0] / counts[0]).astype(np.float32)
    mid = (sums[1] / counts[1]).astype(np.float32)
    hi = (sums[2] / counts[2]).astype(np.float32)
    # Per-band warm-neutral targets (gentle trim + clamped warm band) instead of
    # a pure-gray luminance target — kills the cast without overshooting cool or
    # cream. See _neutral_target for the rationale.
    t_lo = _neutral_target(lo, neutral_strength, warm_floor, warm_ceil, green_clamp)
    t_mid = _neutral_target(mid, neutral_strength, warm_floor, warm_ceil, green_clamp)
    t_hi = _neutral_target(hi, neutral_strength, warm_floor, warm_ceil, green_clamp)
    coeffs = np.stack([
        _fit_channel([lo[c], mid[c], hi[c]], [t_lo[c], t_mid[c], t_hi[c]])
        for c in range(3)
    ])
    return RollCorrection(coeffs, lo, mid, hi, n_frames=len(paths))


def _apply_correction(x, coeffs):
    """Apply per-channel quadratic; x is (...,3) numpy or torch."""
    if _is_torch(x):
        a = torch.tensor(coeffs[:, 0], device=x.device, dtype=x.dtype)
        b = torch.tensor(coeffs[:, 1], device=x.device, dtype=x.dtype)
        c = torch.tensor(coeffs[:, 2], device=x.device, dtype=x.dtype)
        return a * x * x + b * x + c
    a, b, c = coeffs[:, 0], coeffs[:, 1], coeffs[:, 2]
    return a * x * x + b * x + c


# --------------------------------------------------------------------------
# Adjustment parameters
# --------------------------------------------------------------------------
@dataclass
class Params:
    strength: float = 1.0       # 0..1 blend of the neutralization
    warmth: float = 0.0         # -1..1  (+ warmer / red, - cooler / blue)
    tint: float = 0.0           # -1..1  (+ green, - magenta)
    exposure: float = 0.0       # -1..1  brightness in stops*~0.5
    contrast: float = 0.0       # 0..1   extra filmic contrast (on top of look)
    fade: float = 0.0           # 0..1   "Lab Fade" — matte/lifted blacks
    glow: float = 0.0           # 0..1   "Lab Glow" — soft highlight rolloff / off-white
    saturation: float = 1.0     # multiplier
    look: str = "none"
    film_stock: str = "none"    # key into FILM_STOCKS, or "none"
    film_amount: float = 0.6    # 0..1 intensity of the film-stock nudge
    halation: float = 0.0       # 0..1 red-orange highlight bloom (CineStill/Harman)

    def copy(self) -> "Params":
        return Params(**asdict(self))


# --------------------------------------------------------------------------
# Pixel pipeline (works on numpy; optional torch tensor for GPU)
# --------------------------------------------------------------------------
def _filmic_curve(x, contrast: float, black_lift: float):
    """tanh S-curve with lifted matte blacks. contrast ~ 0..0.6."""
    if contrast <= 0 and black_lift <= 0:
        return x
    k = 1.0 + 6.0 * max(contrast, 0.0)
    if _is_torch(x):
        s = 0.5 + 0.5 * torch.tanh(k * (x - 0.5)) / torch.tanh(torch.tensor(k * 0.5))
    else:
        s = 0.5 + 0.5 * np.tanh(k * (x - 0.5)) / np.tanh(k * 0.5)
    return black_lift + (1.0 - black_lift) * s


def _contrast_curve(x, c: float):
    """Bidirectional contrast about the 0.5 pivot, keeping black/white points.

    c > 0  -> tanh S-curve (more contrast).
    c < 0  -> inverse-S (flatter midtones / lower contrast).
    """
    if abs(c) < 1e-4:
        return x
    k = 1.0 + 6.0 * abs(c)
    if _is_torch(x):
        T = torch.tanh(torch.tensor(k * 0.5, device=x.device, dtype=x.dtype))
        if c > 0:
            return 0.5 + 0.5 * torch.tanh(k * (x - 0.5)) / T
        u = torch.clamp(2.0 * T * (x - 0.5), -0.999, 0.999)
        return 0.5 + torch.atanh(u) / k
    T = np.tanh(k * 0.5)
    if c > 0:
        return 0.5 + 0.5 * np.tanh(k * (x - 0.5)) / T
    u = np.clip(2.0 * T * (x - 0.5), -0.999, 0.999)
    return 0.5 + np.arctanh(u) / k


def _is_torch(x) -> bool:
    return _HAS_TORCH and isinstance(x, torch.Tensor)


def _luma(x):
    if _is_torch(x):
        w = torch.tensor([0.2126, 0.7152, 0.0722], device=x.device, dtype=x.dtype)
        return (x * w).sum(-1, keepdim=True)
    return (x @ LUMA)[..., None]


def _clip01(x):
    if _is_torch(x):
        return torch.clamp(x, 0.0, 1.0)
    return np.clip(x, 0.0, 1.0)


def _box2d(a: np.ndarray, r: int) -> np.ndarray:
    """Separable box blur of a 2D array via cumulative sums (fast, O(n))."""
    k = 2 * r + 1
    ap = np.pad(a, ((r, r), (0, 0)), mode="edge")
    cs = np.cumsum(ap, axis=0)
    cs = np.vstack([np.zeros((1, a.shape[1]), cs.dtype), cs])
    a = (cs[k:k + a.shape[0]] - cs[0:a.shape[0]]) / k
    ap = np.pad(a, ((0, 0), (r, r)), mode="edge")
    cs = np.cumsum(ap, axis=1)
    cs = np.hstack([np.zeros((a.shape[0], 1), cs.dtype), cs])
    a = (cs[:, k:k + a.shape[1]] - cs[:, 0:a.shape[1]]) / k
    return a


def _blur_channel(m, radius: int):
    """Blur a 2D mask (numpy or torch). Two box passes ≈ Gaussian (numpy);
    separable Gaussian conv on GPU (torch)."""
    radius = int(max(1, radius))
    if _is_torch(m):  # pragma: no cover - GPU only
        k = 2 * radius + 1
        ker_h = torch.ones(1, 1, 1, k, device=m.device, dtype=m.dtype) / k
        ker_v = torch.ones(1, 1, k, 1, device=m.device, dtype=m.dtype) / k
        x = m.view(1, 1, *m.shape)
        for _ in range(2):                      # 2 box passes ≈ Gaussian
            x = _F.conv2d(_F.pad(x, (0, 0, radius, radius), mode="replicate"), ker_v)
            x = _F.conv2d(_F.pad(x, (radius, radius, 0, 0), mode="replicate"), ker_h)
        return x.view(*m.shape)
    a = np.asarray(m, np.float32)
    return _box2d(_box2d(a, radius), radius)


def process(arr: np.ndarray, corr: RollCorrection | None, p: Params,
            use_gpu: bool | None = None) -> np.ndarray:
    """Apply correction + adjustments. Returns float32 RGB in [0,1] (numpy).

    Tries the optional GPU path when available and transparently falls back to
    NumPy if anything in the GPU path fails, so exports never break.
    """
    try:
        return _process_impl(arr, corr, p, use_gpu)
    except Exception:  # pragma: no cover - GPU path safety net
        if (use_gpu is None or use_gpu) and gpu_available():
            return _process_impl(arr, corr, p, use_gpu=False)
        raise


def _process_impl(arr: np.ndarray, corr: RollCorrection | None, p: Params,
                  use_gpu: bool | None = None) -> np.ndarray:
    on_gpu = (use_gpu if use_gpu is not None else gpu_available()) and gpu_available()
    if on_gpu:  # pragma: no cover
        x = torch.from_numpy(np.ascontiguousarray(arr)).to(_TORCH_DEVICE).float()
    else:
        x = arr.astype(np.float32, copy=True)

    # 1. Roll neutralization — per-channel quadratic applied in LINEAR light
    #    (the correction was fit on linear, low-saturation neutrals), blended
    #    by strength back in the working space.
    if corr is not None and p.strength > 0:
        neu_lin = _clip01(_apply_correction(_srgb_to_linear(x), corr.coeffs))
        neu = _clip01(_linear_to_srgb(neu_lin))
        s = float(p.strength)
        x = x * (1.0 - s) + neu * s

    # Film-stock emulation: fold its parameters into the existing stages,
    # scaled by film_amount, so it behaves like a gentle, layered nudge that
    # reuses the warmth-clamp, curve, split-tone and saturation machinery.
    stock = FILM_STOCKS.get(p.film_stock)
    amt = float(p.film_amount) if stock else 0.0
    s_warmth = amt * stock["warmth"] if stock else 0.0
    s_tint = amt * stock["tint"] if stock else 0.0
    s_contrast = amt * stock["contrast"] if stock else 0.0
    s_fade = amt * stock["black_lift"] / 0.16 if stock else 0.0
    s_st = np.array(stock["shadow_tint"], np.float32) * amt if stock else None
    s_ht = np.array(stock["highlight_tint"], np.float32) * amt if stock else None
    s_sat = (1.0 + amt * (stock["saturation"] - 1.0)) if stock else 1.0

    # 2. Exposure (display-referred, gentle).
    if p.exposure:
        x = x * (2.0 ** (p.exposure * 0.7))

    # 3. Global warmth / tint trim (multiplicative around neutral), with a
    #    highlight rolloff so the white point stays anchored: full effect in
    #    shadows/mids, attenuated toward neutral as luminance approaches white,
    #    so warming can't cream the highlights (nor cooling tint them).
    eff_warmth = p.warmth + s_warmth
    eff_tint = p.tint + s_tint
    if eff_warmth or eff_tint:
        gr = 1.0 + 0.18 * eff_warmth
        gb = 1.0 - 0.18 * eff_warmth
        gg = 1.0 + 0.14 * eff_tint
        knee, floor = 0.70, 0.15
        if _is_torch(x):
            g = torch.tensor([gr, gg, gb], device=x.device, dtype=x.dtype)
            L = _luma(x)
            t = torch.clamp((L - knee) / (1.0 - knee), 0.0, 1.0)
            att = 1.0 - (1.0 - floor) * (t * t * (3.0 - 2.0 * t))
        else:
            g = np.array([gr, gg, gb], np.float32)
            L = _luma(x)
            t = np.clip((L - knee) / (1.0 - knee), 0.0, 1.0)
            att = 1.0 - (1.0 - floor) * (t * t * (3.0 - 2.0 * t))
        x = x * (1.0 + (g - 1.0) * att)

    x = _clip01(x)

    # 4. Filmic tone curve: the look's baked character, then the user's
    #    bidirectional contrast (negative reduces contrast).
    look = LOOKS.get(p.look, LOOKS["none"])
    x = _clip01(_filmic_curve(x, float(look["contrast"]), float(look["black_lift"])))
    eff_contrast = p.contrast + s_contrast
    if eff_contrast:
        x = _clip01(_contrast_curve(x, float(eff_contrast)))

    # 4b. Lab Fade — lift the black point (matte shadows). Concentrated in the
    # shadows via (1-x)^p so mids/highlights stay put; whites stay anchored.
    eff_fade = p.fade + s_fade
    if eff_fade:
        f = float(eff_fade) * 0.16
        if _is_torch(x):
            x = x + f * torch.clamp(1.0 - x, 0.0, 1.0) ** 2.5
        else:
            x = x + f * np.clip(1.0 - x, 0.0, 1.0) ** 2.5
        x = _clip01(x)

    # 4c. Lab Glow — soft highlight rolloff: pull the white point down to an
    # off-white and compress highlights. Concentrated in highlights via x^p;
    # blacks stay anchored at 0.
    if p.glow:
        gv = float(p.glow) * 0.14
        if _is_torch(x):
            x = x - gv * torch.clamp(x, 0.0, 1.0) ** 2.5
        else:
            x = x - gv * np.clip(x, 0.0, 1.0) ** 2.5
        x = _clip01(x)

    # 5. Split-tone (luminance-weighted shadow/highlight tint): look + stock.
    st = np.array(look["shadow_tint"], np.float32)
    ht = np.array(look["highlight_tint"], np.float32)
    if s_st is not None:
        st = st + s_st
        ht = ht + s_ht
    if np.any(st) or np.any(ht):
        L = _luma(x)
        if _is_torch(x):
            ws = torch.clamp(1.0 - L / 0.5, 0.0, 1.0)
            wh = torch.clamp((L - 0.5) / 0.5, 0.0, 1.0)
            st_t = torch.tensor(st.tolist(), device=x.device, dtype=x.dtype)
            ht_t = torch.tensor(ht.tolist(), device=x.device, dtype=x.dtype)
            x = x + ws * st_t + wh * ht_t
        else:
            ws = np.clip(1.0 - L / 0.5, 0.0, 1.0)
            wh = np.clip((L - 0.5) / 0.5, 0.0, 1.0)
            x = x + ws * st + wh * ht
        x = _clip01(x)

    # 6. Saturation (look * stock * user).
    sat = float(look["saturation"]) * s_sat * float(p.saturation)
    if abs(sat - 1.0) > 1e-3:
        L = _luma(x)
        x = _clip01(L + (x - L) * sat)

    # 7. Halation — the CineStill/Harman red-orange glow that blooms out of
    #    bright highlights (remjet removed -> light reflects off the base and
    #    re-exposes the red layer). Threshold highlights, blur, tint red-orange,
    #    screen-blend back. Radius scales with image size for resolution
    #    independence.
    if p.halation:
        L = _luma(x)
        thr = 0.72
        if _is_torch(x):  # pragma: no cover - GPU only
            mask = (torch.clamp((L[..., 0] - thr) / (1.0 - thr), 0.0, 1.0)) ** 1.5
            rad = max(2, int(0.012 * max(mask.shape)))
            bloom = _blur_channel(mask, rad)[..., None]
            tint = torch.tensor([1.0, 0.35, 0.12], device=x.device, dtype=x.dtype)
            glow = bloom * tint * (float(p.halation) * 0.7)
        else:
            mask = np.clip((L[..., 0] - thr) / (1.0 - thr), 0.0, 1.0) ** 1.5
            rad = max(2, int(0.012 * max(mask.shape)))
            bloom = _blur_channel(mask, rad)[..., None]
            tint = np.array([1.0, 0.35, 0.12], np.float32)
            glow = bloom * tint * (float(p.halation) * 0.7)
        x = _clip01(1.0 - (1.0 - x) * (1.0 - glow))

    if on_gpu:  # pragma: no cover
        return x.detach().to("cpu").numpy().astype(np.float32)
    return x.astype(np.float32)


# --------------------------------------------------------------------------
# Guided auto-correct — preference-driven, novice-friendly tuning
# --------------------------------------------------------------------------
# Bounds for the parameters the guided search is allowed to move.
GUIDED_BOUNDS = {
    "warmth": (-1.0, 1.0), "tint": (-1.0, 1.0), "exposure": (-1.0, 1.0),
    "contrast": (-0.15, 0.15), "saturation": (0.6, 1.4),
}

# Two interpretable latent axes (directions in parameter space). Searching a
# 1-2D latent space — not the full param set — is what lets a novice converge
# in a handful of "which looks better?" clicks.
_GUIDED_AXES = {
    0: {"warmth": 0.8, "tint": 0.2},                       # warm <-> cool
    1: {"contrast": 0.5, "saturation": 0.4, "exposure": 0.1},  # punchy <-> flat
}
_GUIDED_AXIS_NAMES = {0: "warmth", 1: "contrast / punch"}


def _gray_world_seed(p: "Params", img: np.ndarray) -> "Params":
    """Nudge warmth/tint from the image's residual cast (robust gray-world).

    Uses median channel stats over low-saturation pixels so saturated subjects
    don't bias the estimate, then leans warmth/tint toward neutral. Gentle and
    clamped — it just gives the search a better starting point than zero."""
    a = img.reshape(-1, 3)
    mx = a.max(1)
    mn = a.min(1)
    sat = (mx - mn) / (mx + 1e-6)
    sel = a[sat < 0.15]
    if len(sel) < 64:
        sel = a
    med = np.median(sel, axis=0)
    gray = float(med.mean())
    q = p.copy()
    q.warmth = float(np.clip(q.warmth + (gray - med[0]) * 2.0, -0.5, 0.5))
    q.tint = float(np.clip(q.tint + (gray - med[1]) * 1.5, -0.4, 0.4))
    return q


class GuidedCorrect:
    """Preference-driven 'pick the better of two' tuner.

    Seeds from a base Params (e.g. with a film stock chosen) plus a gray-world
    cast nudge, then refines along 1-2 latent style axes via a dueling
    line-search: each round shows A (current best) vs B (a step along the
    active axis); the user picks the better one. Step grows on agreement,
    reverses+shrinks on disagreement; axes alternate as each converges.
    Converges in ~4-7 picks. Pure NumPy, no dependencies."""

    def __init__(self, base: "Params", img: np.ndarray,
                 max_rounds: int = 6, step: float = 0.3, tol: float = 0.08):
        self.p = _gray_world_seed(base, img)
        self.axis = 0
        self.delta = {0: float(step), 1: float(step)}
        self.rounds = 0
        self.max_rounds = int(max_rounds)
        self.tol = float(tol)

    def _nudge(self, base: "Params", axis: int, d: float) -> "Params":
        q = base.copy()
        for k, w in _GUIDED_AXES[axis].items():
            lo, hi = GUIDED_BOUNDS[k]
            setattr(q, k, float(np.clip(getattr(q, k) + d * w, lo, hi)))
        return q

    def propose_pair(self) -> tuple["Params", "Params"]:
        """(A, B): A = current best, B = a step along the active axis."""
        return self.p, self._nudge(self.p, self.axis, self.delta[self.axis])

    def axis_name(self) -> str:
        return _GUIDED_AXIS_NAMES[self.axis]

    def feedback(self, chose_B: bool) -> None:
        self.rounds += 1
        a = self.axis
        if chose_B:
            self.p = self._nudge(self.p, a, self.delta[a])
            self.delta[a] *= 1.25                         # keep going, grow a bit
        else:
            self.delta[a] *= -0.5                         # overshot: reverse+shrink
        self.delta[a] = float(np.clip(self.delta[a], -0.6, 0.6))
        # Round-robin to the other axis (unless it has already converged), so
        # both warmth and punch get explored within the click budget.
        other = a ^ 1
        if abs(self.delta[other]) >= self.tol:
            self.axis = other

    def done(self, accepted: bool = False) -> bool:
        converged = all(abs(self.delta[a]) < self.tol for a in (0, 1))
        return accepted or converged or self.rounds >= self.max_rounds

    def result(self) -> "Params":
        return self.p


# --------------------------------------------------------------------------
# Batch export (multi-threaded)
# --------------------------------------------------------------------------
def process_file(path: str, out_dir: str, corr: RollCorrection, p: Params,
                 out_ext: str = ".jpg", quality: int = 95,
                 suffix: str = "") -> str:
    arr = load_rgb(path)
    out = process(arr, corr, p)
    base = os.path.splitext(os.path.basename(path))[0] + suffix
    dst = os.path.join(out_dir, base + out_ext)
    save_rgb(dst, out, quality=quality)
    return dst


def export_batch(paths: list[str], out_dir: str, corr: RollCorrection,
                 params, out_ext: str = ".jpg", quality: int = 95,
                 max_workers: int = 6, progress=None) -> list[str]:
    """Export `paths` with correction `corr`.

    `params` may be a single Params (applied to all) or a callable
    path -> Params (per-image overrides for the fine-tune stage).
    """
    os.makedirs(out_dir, exist_ok=True)
    if callable(params):
        params_for = params
    else:
        params_for = lambda _p: params  # noqa: E731

    def _one(path):
        return process_file(path, out_dir, corr, params_for(path), out_ext, quality)

    results: list[str] = []
    done = 0
    if gpu_available():  # pragma: no cover - GPU is fastest serial (one device)
        for path in paths:
            results.append(_one(path))
            done += 1
            if progress:
                progress(done, len(paths), os.path.basename(path))
        return results
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_one, path): path for path in paths}
        for fut in futs:
            path = futs[fut]
            try:
                results.append(fut.result())
            except Exception as e:  # noqa: BLE001
                results.append(f"ERROR {os.path.basename(path)}: {e}")
            done += 1
            if progress:
                progress(done, len(paths), os.path.basename(path))
    return results


# --------------------------------------------------------------------------
# Pre-FilmLab pre-processor — neutralize the orange film-base/mask on the RAW
# negative and write a 16-bit TIFF for FilmLab to invert from a cleaner start.
#
# Rationale (validated empirically): FilmLab honors the input, so removing the
# orange mask's per-channel imbalance BEFORE inversion reduces the red cast at
# its physical source. We "white-balance off the film base": estimate the base
# (the clearest = brightest negative pixels) per channel, roll-locked, and apply
# per-channel gains so the base becomes neutral — exactly the manual Lightroom
# "WB off the base" step, automated. Output stays a (now neutral) negative;
# FilmLab does the inversion.
# --------------------------------------------------------------------------
def list_raw(folder: str) -> list[str]:
    out: list[str] = []
    for f in os.listdir(folder):
        if os.path.splitext(f)[1].lower() in RAW_EXTS:
            out.append(os.path.join(folder, f))
    return sorted(out, key=lambda p: os.path.basename(p).lower())


def _render_raw_linear(path: str, half_size: bool = False) -> np.ndarray:
    """Decode a raw file to float32 linear RGB in [0,1], no auto-bright, no WB
    (we apply our own base-neutralizing gains). Requires rawpy."""
    if not _HAS_RAWPY:
        raise RuntimeError("rawpy is required for raw pre-processing "
                           "(`pip install rawpy`).")
    with _rawpy.imread(path) as raw:
        rgb = raw.postprocess(
            use_camera_wb=False, use_auto_wb=False, user_wb=[1.0, 1.0, 1.0, 1.0],
            no_auto_bright=True, output_bps=16, gamma=(1, 1),
            output_color=_rawpy.ColorSpace.sRGB, half_size=half_size,
        )
    return rgb.astype(np.float32) / 65535.0


def estimate_roll_base(paths: list[str], pct: float = 99.5,
                       progress=None) -> np.ndarray:
    """Per-channel film-base estimate, roll-locked. For each frame the base is
    the high percentile per channel (the clearest negative = bare film base);
    the roll base is the median across frames for consistency."""
    bases = []
    for i, p in enumerate(paths):
        lin = _render_raw_linear(p, half_size=True)
        bases.append(np.percentile(lin.reshape(-1, 3), pct, axis=0))
        if progress:
            progress(i + 1, len(paths))
    return np.median(np.asarray(bases, np.float32), axis=0).astype(np.float32)


def base_gains(roll_base: np.ndarray) -> np.ndarray:
    """Per-channel gains that neutralize the film base while preserving overall
    brightness (normalize each channel to the base's mean level)."""
    roll_base = np.asarray(roll_base, np.float32)
    return (float(roll_base.mean()) / np.maximum(roll_base, 1e-6)).astype(np.float32)


def preprocess_negative(paths: list[str], out_dir: str,
                        roll_base: np.ndarray | None = None, pct: float = 99.5,
                        suffix: str = "_preclean", progress=None):
    """Write mask-neutralized 16-bit TIFF negatives for FilmLab.

    Returns (gains, [output_paths]). Roll-locked: one set of base-neutralizing
    gains is computed once (or supplied) and applied to every frame so the whole
    roll stays consistent.
    """
    os.makedirs(out_dir, exist_ok=True)
    if roll_base is None:
        roll_base = estimate_roll_base(paths, pct=pct)
    gains = base_gains(roll_base)
    outputs: list[str] = []
    for i, p in enumerate(paths):
        lin = _render_raw_linear(p, half_size=False)
        lin = np.clip(lin * gains, 0.0, 1.0)
        srgb = _linear_to_srgb(lin)
        dst = os.path.join(out_dir,
                           os.path.splitext(os.path.basename(p))[0] + suffix + ".tiff")
        save_rgb(dst, srgb)            # 16-bit via tifffile
        outputs.append(dst)
        if progress:
            progress(i + 1, len(paths))
    return gains, outputs

# FilmPro Color

A desktop app that turns already-converted film scans that look **"too red"** into
uniform, professional, roll-consistent color — a finishing step you run *after*
FilmLab (or any converter) on the exported TIFFs/JPEGs. No FilmLab round-trip.

## Why it works
Software-inverted color negatives commonly have a **tonal crossover**: warm/red
shadows and mid-tones, slightly cool highlights. A single white-balance slider
can't fix that. FilmPro uses the professional minilab technique:

**Per-channel, 2-point neutralization, locked across the whole roll.**
It measures the roll's shadow and highlight anchors, then maps each channel
(R, G, B) so both ends are neutral — removing the crossover — and applies the
*same* correction to every frame for consistency.

Validated on a 35-frame CineStill 50D roll:

| Band | Before (R−G) | After (R−G) |
|------|------|------|
| Shadows | +18.3 | +1.1 |
| Mids | +7.0 | +2.3 |
| Highlights | −8.0 | −0.1 |

## Run it
```bash
python3 filmpro_app.py
```

## Workflow
1. **Open folder…** of exported scans (TIFF/JPEG/PNG).
2. **Tick the frames that belong to one roll** (same film + same scan light).
   Untick anything shot on a different stock — analyze each stock separately.
3. **Analyze Roll ▶** — finds one neutralization for the whole roll.
4. Watch the live before/after preview (hold *"Hold to compare"*). Trim if you like:
   - **Strength** – how strongly to apply the neutralization (start 100%).
   - **Warmth / Tint** – global fine-tune.
   - **Exposure / Contrast / Saturation** – taste.
   - **Film Stock** – emulate a specific stock (Kodak / CineStill / Harman),
     scaled by the **Film amount** slider. Applied as a gentle nudge on top of
     the neutral base.
   - **Halation** – the CineStill / Harman red-orange glow that blooms out of
     bright highlights.
   - **✨ Auto-Correct (guided)** – can't decide? Click it and just pick the
     better of two previews a few times; it converges to a look you like.
   - **Lab look** – optional Frontier / Noritsu / Neutral character.
5. **Export Selected…** → pick an output folder. Multithreaded batch write.

## Pre-clean for FilmLab (optional, upstream)
Fix the red cast at its source — the orange film mask — *before* FilmLab:

    python3 filmpro_preprocess.py ~/Pictures/<roll>          # dry-run (shows gains)
    python3 filmpro_preprocess.py ~/Pictures/<roll> --apply  # write 16-bit TIFFs

This roll-locks a "white-balance off the film base" on the RAW negatives and
writes mask-neutralized 16-bit TIFFs to `<roll>/preclean`. Open that folder in
FilmLab and convert as usual — FilmLab honors the cleaner input, so far less red
remains. Requires `pip install rawpy`.

## Performance
- CPU (NumPy) by default — analyze ~2s/roll, ~0.8s per 30 MP frame, batch is
  multithreaded across cores.
- If you install PyTorch (`pip install torch`), it automatically uses the
  Apple-Silicon GPU (MPS). Not required.

## Bit depth
- Processing is done in float; **TIFF exports are written 16-bit** to preserve
  headroom for archival masters (JPEG stays 8-bit for delivery).
- 16-bit TIFF read/write needs `tifffile` (`pip install tifffile`). Without it,
  TIFF I/O transparently falls back to 8-bit via Pillow.
- For best quality, export **16-bit TIFF from FilmLab** so every downstream
  stretch (neutralization, curves) has full precision.

## Files
- `filmpro_core.py` – processing engine (analyze + correct + export). GUI-free, testable.
- `filmpro_app.py` – PySide6 UI.

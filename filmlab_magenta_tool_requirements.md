# FilmLab Shadow-Magenta Corrector — Requirements

Reverse-engineered from `filmlab_magenta_tool.py`.

## 1. Overview

A small cross-platform desktop application for cleaning up camera-scanned film
conversions (e.g. FilmLab output). Its primary purpose is to correct the
"magenta-in-the-shadows" cast common to software negative inversions, while
also offering an optional roll-consistent "lab look" grade via the companion
`filmlab_batch` module.

The application separates **image-processing logic** (pure, GUI-independent,
unit-testable functions) from the **Tkinter GUI**, so the processing functions
can be imported and tested without launching the interface.

## 2. Goals

- Make the shadow-magenta problem visually obvious to the user.
- Provide an interactive, tone-weighted correction that fixes shadows without
  affecting highlights (skies, snow, white subjects).
- Allow saving a corrected full-resolution image.
- Offer an optional, roll-locked "lab look" preview and batch process.

## 3. Dependencies

| Dependency | Purpose |
|---|---|
| `numpy` | Array-based image math (float32 RGB in `[0, 1]`). |
| `Pillow` (`PIL`) | Image load/save and `ImageTk` PhotoImage bridge. |
| `matplotlib` | Rendering preview + histograms (Agg backend only). |
| `tkinter` (`ttk`, `filedialog`, `messagebox`) | GUI. |
| `filmlab_batch` (local module) | Lab-look pipeline, look presets, folder batch processing. |

### 3.1 Platform / rendering constraint

- Matplotlib **MUST** use the non-interactive `Agg` backend (`matplotlib.use("Agg")`).
- Figures are rendered to an in-memory PNG buffer and displayed in a plain
  `tk.Label` as a PhotoImage. TkAgg embedding **MUST NOT** be used. This avoids
  macOS Tcl/Tk 8.5 rendering issues and keeps the tool platform/Tk-version agnostic.

## 4. Configuration constants

| Constant | Value | Meaning |
|---|---|---|
| `PREVIEW_MAX` | `1100` | Longest edge (px) of the working preview downsample. |
| `HIST_BINS` | `48` | Number of histogram bins per channel. |
| `LUMA` | `[0.2126, 0.7152, 0.0722]` | Rec.709 luminance weights (float32). |

## 5. Image-Processing Requirements (GUI-independent)

These functions must remain importable and unit-testable without a GUI.

### 5.1 `load_rgb(path, max_side=None)`
- Open any image and convert to RGB.
- Optionally downsample so the longest edge ≤ `max_side` (uses `thumbnail`).
- Return a float32 array in `[0, 1]` (divide by 255).

### 5.2 `luminance(a)`
- Return Rec.709 luminance of an `H×W×3` array as `a @ LUMA`.

### 5.3 `shadow_weight(a, reach, gamma=1.3)`
- Compute a per-pixel weight that is `1.0` in the deepest shadows and fades to
  `0.0` by luminance `reach`.
- `w = clip(1 - L / max(reach, 1e-3), 0, 1)`, then `w ** gamma`.

### 5.4 `apply_magenta_correction(a, strength, reach)`
- Tone-weighted green/magenta tint correction concentrated in shadows.
- If `strength == 0.0`, return the input unchanged.
- `delta = strength * shadow_weight(a, reach)`.
- Apply, **luminance-preserving**:
  - Green channel: `+delta` (adds green / removes magenta).
  - Red channel: `-delta * 0.5`.
  - Blue channel: `-delta * 0.5`.
- `strength > 0` removes magenta; `strength < 0` adds magenta.
- Highlights untouched (weight fades to 0 by `reach`).
- Clip output to `[0, 1]`.

### 5.5 `band_masks(a)`
- Return boolean masks by luminance:
  - `Shadows`: `L < 0.33`
  - `Mids`: `0.33 ≤ L < 0.66`
  - `Highlights`: `L ≥ 0.66`

### 5.6 `band_means(a)`
- For each tonal band, return `(R, G, B, magenta)` in 0–255 scale where
  `magenta = (R + B) / 2 - G`.
- If a band has no pixels, return `(0, 0, 0, 0)` for it.

## 6. GUI Requirements

### 6.1 Window
- Title: "FilmLab Shadow-Magenta Corrector".
- Initial size: `1180x860`.
- On launch: build UI, raise/lift window to front.

### 6.2 Left panel — file browser
- "Open folder…" button → directory chooser.
- Label "TIFF files:".
- Listbox (width 30, height 30, single export selection) listing only
  `*.tif` and `*.tiff` files in the chosen folder, sorted case-insensitively.
- Selecting an entry loads that frame as a downsampled preview (`PREVIEW_MAX`)
  and refreshes the view.
- On selection error, show an error dialog ("Load error").

### 6.3 Right panel — preview + controls
- Dark (`#1a1a1a`) image `Label` displaying the rendered figure.
- The figure (`_build_preview_figure`) contains:
  - Top: the (corrected, optionally look-graded) image, axes off.
  - Bottom: three subplots — Shadows / Mids / Highlights — each plotting the
    R/G/B histograms (`HIST_BINS` bins over range `[0, 1]`) for pixels in that
    band, drawn in red/green/blue. X-ticks `[0, 0.5, 1]`, no Y-ticks.

#### Controls
- **Strength slider** "Shadows: Magenta → Green": range `-0.15`…`0.30`,
  resolution `0.005`, default `0.0`. Updates view live.
- **Reach slider** "Shadow reach": range `0.3`…`0.95`, resolution `0.01`,
  default `0.6`. Updates view live.
- **Reset** button: strength → `0.0`, reach → `0.6`, refresh view.
- **Save corrected** button: see §6.5.

### 6.4 View update (`update_view`)
- No-op if no preview loaded.
- Apply `apply_magenta_correction` to the preview using current strength/reach.
- If "Apply look to preview" is enabled, derive a single-frame transform via
  `batch.transform_from_srgb` and run `batch.apply_pipeline` with the selected
  look; else display the corrected base.
- Render figure → PhotoImage → set on the image label. **MUST keep a reference**
  to the PhotoImage (`self._photo`) to prevent garbage collection.
- Update the status line with: filename, shadow R/G/B (0–255), shadow magenta
  `(R+B)/2 - G` (target ~0), current strength, reach, and look note.

### 6.5 Save corrected (`save`)
- No-op if no current frame.
- Reload the image at **full resolution** and apply the same correction.
- Write a JPEG (quality 95) into a `corrected/` subfolder of the source folder,
  named `<original-basename>.jpg`. Create the folder if needed.
- Update status and show a confirmation dialog; show an error dialog on failure.

### 6.6 Batch "lab-look" row
- LabelFrame: "Batch lab-look (roll-locked, no per-photo editing)".
- **Look** OptionMenu: default `"frontier"`, options from `batch.LOOKS.keys()`
  (`neutral`, `frontier`, `noritsu`). Changing it refreshes the view.
- **"Apply look to preview"** checkbox: default on; toggles look in preview.
- **"Process whole folder → lab look"** button: see §6.7.
- **"Compare looks"** button: see §6.8.
- Status label for batch progress.

### 6.7 Run batch (`run_batch`)
- Requires an open folder (else info dialog).
- Disable the batch button while running.
- Run `batch.process_folder(folder, look, progress_cb)` on a **daemon worker
  thread**; marshal UI updates back to the main thread via `self.after(0, …)`.
- Progress callback updates the batch status label `[i/n] msg`.
- On completion: re-enable button, show count, info dialog with output dir.
- On error: re-enable button, status "Error", error dialog.

### 6.8 Compare looks (`open_compare`)
- Requires a loaded frame (else info dialog).
- Build a 2×2 figure: Original (FilmLab), Neutral, Frontier, Noritsu — each via
  `batch.apply_pipeline` (Original is the unmodified preview).
- Display in a new `Toplevel` window (`1100x820`); keep PhotoImage reference alive.

## 7. Companion module: `filmlab_batch` (referenced behavior)

The magenta tool relies on these `filmlab_batch` contracts:

- `LOOKS`: dict of look presets (`neutral`, `frontier`, `noritsu`), each with
  `shadow_tint`, `highlight_tint`, `saturation`, `contrast`, `black_lift`.
- `transform_from_srgb(a)`: derive a locked transform (black/white points +
  white-balance gains) from a single sRGB frame for preview use.
- `apply_pipeline(a_srgb, transform, look)`: full cleanup + look pipeline
  (luminance levels → roll-locked WB → magenta-shadow guard → filmic tone curve
  → split-tone + saturation), sRGB in/out in `[0, 1]`.
- `process_folder(folder, look, progress_cb)`: roll-locked batch over all
  images, writing graded JPEGs to a `lab-look-<look>/` subfolder; returns
  `(out_dir, outputs, transform)`.

## 8. Entry point

- `main()` constructs `App` and runs `mainloop()`.
- Run directly: `python filmlab_magenta_tool.py`.

## 9. Non-functional requirements

- Image-processing functions must be pure and side-effect free (besides I/O in
  `load_rgb`) so they can be unit-tested headless.
- All correction math operates on float32 arrays in `[0, 1]`; outputs clipped.
- Corrections must be luminance-preserving in the shadow region.
- Long-running batch work must not block the GUI thread.
- The tool must not re-invert negatives — it only corrects/grades already-converted images.

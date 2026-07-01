"""
FilmLab Shadow-Magenta Corrector — Gradio edition
=================================================
A browser-based replacement for the tkinter GUI (filmlab_magenta_tool.py),
built because macOS' deprecated system Tk 8.5 renders blank windows.

Same image processing as before; only the UI changed. Run with:

    python3 filmlab_gradio.py

then open the printed http://127.0.0.1:7860 URL. Because the server runs
locally it can read TIFFs straight from a folder on disk — just paste the
folder path, pick a frame, move the sliders, and save.

Features
--------
* Browse a local folder and pick any TIFF/JPEG/PNG frame.
* Live preview with RGB histograms split into Shadows / Mids / Highlights.
* "Shadows: Magenta -> Green" strength + "Shadow reach" sliders.
* Optional roll-locked "lab look" (frontier / noritsu / neutral) preview.
* Save corrected full-resolution JPEG into a corrected/ subfolder.
* Compare all looks side by side.
* Batch-process the whole folder to a chosen lab look.
"""

import os
import glob

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

import gradio as gr

import filmlab_batch as batch


PREVIEW_MAX = 1100
HIST_BINS = 48
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
IMAGE_EXTS = ("*.tif", "*.tiff", "*.jpg", "*.jpeg", "*.png")


# ---------------------------------------------------------------------------
# Image processing (identical math to the original tkinter tool)
# ---------------------------------------------------------------------------
def load_rgb(path, max_side=None):
    """Load an image as a float32 RGB array in [0, 1]. Optionally downsample."""
    im = Image.open(path).convert("RGB")
    if max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side))
    return np.asarray(im, dtype=np.float32) / 255.0


def luminance(a):
    """Rec.709 luminance of an HxWx3 array in [0, 1]."""
    return a @ LUMA


def shadow_weight(a, reach, gamma=1.3):
    """Per-pixel weight that is 1 in the deepest shadows and fades to 0 by `reach`."""
    L = luminance(a)
    w = np.clip(1.0 - L / max(reach, 1e-3), 0.0, 1.0)
    return np.power(w, gamma)


def apply_magenta_correction(a, strength, reach):
    """Tone-weighted green/magenta tint correction concentrated in the shadows."""
    if strength == 0.0:
        return a
    w = shadow_weight(a, reach)
    delta = (strength * w).astype(np.float32)
    out = a.copy()
    out[..., 1] = out[..., 1] + delta            # green up  (remove magenta)
    out[..., 0] = out[..., 0] - delta * 0.5      # red down
    out[..., 2] = out[..., 2] - delta * 0.5      # blue down
    return np.clip(out, 0.0, 1.0)


def band_masks(a):
    """Boolean masks for Shadows / Mids / Highlights by luminance."""
    L = luminance(a)
    return {
        "Shadows": L < 0.33,
        "Mids": (L >= 0.33) & (L < 0.66),
        "Highlights": L >= 0.66,
    }


def band_means(a):
    """Mean R/G/B per tonal band plus the magenta amount (R+B)/2 - G."""
    out = {}
    for name, m in band_masks(a).items():
        if m.sum() > 0:
            r = float(a[..., 0][m].mean() * 255)
            g = float(a[..., 1][m].mean() * 255)
            b = float(a[..., 2][m].mean() * 255)
            out[name] = (r, g, b, (r + b) / 2 - g)
        else:
            out[name] = (0.0, 0.0, 0.0, 0.0)
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def build_preview_figure(display):
    """Figure with the image on top and per-band RGB histograms below."""
    fig = Figure(figsize=(9, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[3.0, 1.5])

    ax_img = fig.add_subplot(gs[0, :])
    ax_img.imshow(display)
    ax_img.axis("off")

    masks = band_masks(display)
    centers = (np.arange(HIST_BINS) + 0.5) / HIST_BINS
    for col, band in enumerate(("Shadows", "Mids", "Highlights")):
        ax = fig.add_subplot(gs[1, col])
        m = masks[band]
        for ch, color in ((0, "red"), (1, "green"), (2, "blue")):
            vals = display[..., ch][m]
            if vals.size:
                h, _ = np.histogram(vals, bins=HIST_BINS, range=(0, 1))
                ax.plot(centers, h, color=color, linewidth=1.1)
        ax.set_title(band, fontsize=9)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([])
    return fig


def build_compare_figure(preview, title):
    """2x2 grid of the frame under each look."""
    transform = batch.transform_from_srgb(preview)
    panels = [
        ("Original (FilmLab)", preview),
        ("Neutral", batch.apply_pipeline(preview, transform, "neutral")),
        ("Frontier", batch.apply_pipeline(preview, transform, "frontier")),
        ("Noritsu", batch.apply_pipeline(preview, transform, "noritsu")),
    ]
    fig = Figure(figsize=(10.5, 7.8), constrained_layout=True)
    fig.suptitle(title, fontsize=11)
    for idx, (label, img) in enumerate(panels):
        ax = fig.add_subplot(2, 2, idx + 1)
        ax.imshow(img)
        ax.set_title(label, fontsize=11)
        ax.axis("off")
    return fig


# ---------------------------------------------------------------------------
# UI callbacks
# ---------------------------------------------------------------------------
def list_images(folder):
    folder = os.path.expanduser((folder or "").strip())
    if not folder or not os.path.isdir(folder):
        return []
    files = []
    for e in IMAGE_EXTS:
        files += glob.glob(os.path.join(folder, e))
    return sorted({os.path.basename(p) for p in files}, key=str.lower)


def on_load_folder(folder):
    names = list_images(folder)
    if not names:
        return (
            gr.update(choices=[], value=None),
            f"No images found in: {folder}",
        )
    return (
        gr.update(choices=names, value=names[0]),
        f"{len(names)} image(s) found. Showing: {names[0]}",
    )


def _compose(preview, strength, reach, look, apply_look):
    """Apply magenta correction (+ optional lab look) to a preview array."""
    base = apply_magenta_correction(preview, float(strength), float(reach))
    if apply_look:
        transform = batch.transform_from_srgb(base)
        display = batch.apply_pipeline(base, transform, look)
        note = f"look={look}"
    else:
        display = base
        note = "look=off"
    return base, display, note


def render(folder, filename, strength, reach, look, apply_look, preview_state):
    if not filename or not folder:
        return None, "Pick a folder and a frame to begin.", preview_state

    path = os.path.join(os.path.expanduser(folder.strip()), filename)
    # Reload from disk only when the selected file changed.
    if (
        preview_state is None
        or preview_state.get("path") != path
        or preview_state.get("array") is None
    ):
        try:
            arr = load_rgb(path, PREVIEW_MAX)
        except Exception as e:  # noqa: BLE001
            return None, f"Could not open {filename}: {e}", preview_state
        preview_state = {"path": path, "array": arr}

    arr = preview_state["array"]
    base, display, note = _compose(arr, strength, reach, look, apply_look)
    fig = build_preview_figure(display)

    sh = band_means(base)["Shadows"]
    status = (
        f"{filename}  |  Shadows R/G/B = {sh[0]:.0f}/{sh[1]:.0f}/{sh[2]:.0f}  "
        f"magenta (R+B)/2 - G = {sh[3]:+.1f} (target ~0)  |  "
        f"strength={float(strength):.3f} reach={float(reach):.2f}  |  {note}"
    )
    return fig, status, preview_state


def on_compare(folder, filename, preview_state):
    if not preview_state or preview_state.get("array") is None:
        return None, "Select a frame first."
    fig = build_compare_figure(preview_state["array"], f"Look comparison — {filename}")
    return fig, f"Look comparison for {filename}"


def on_save(folder, filename, strength, reach):
    if not filename or not folder:
        return "Pick a folder and a frame first."
    folder = os.path.expanduser(folder.strip())
    path = os.path.join(folder, filename)
    try:
        full = load_rgb(path)  # full resolution
        corrected = apply_magenta_correction(full, float(strength), float(reach))
        out_dir = os.path.join(folder, "corrected")
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.splitext(filename)[0]
        out_path = os.path.join(out_dir, base + ".jpg")
        Image.fromarray((corrected * 255).astype("uint8")).save(
            out_path, "JPEG", quality=95
        )
        return f"Saved: {out_path}"
    except Exception as e:  # noqa: BLE001
        return f"Save error: {e}"


def on_batch(folder, look, progress=gr.Progress()):
    if not folder:
        return "Open a folder first."
    folder = os.path.expanduser(folder.strip())

    def cb(i, n, msg):
        progress((i, n), desc=msg)

    try:
        out_dir, outs, t = batch.process_folder(folder, look=look, progress_cb=cb)
    except Exception as e:  # noqa: BLE001
        return f"Batch error: {e}"
    return (
        f"Done: {len(outs)} files written to {out_dir}\n"
        f"Roll transform: black={t['black']:.3f} white={t['white']:.3f} "
        f"wb_gains={t['wb_gains'].round(3).tolist()}"
    )


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
def build_app():
    with gr.Blocks(title="FilmLab Shadow-Magenta Corrector") as demo:
        gr.Markdown("## FilmLab Shadow-Magenta Corrector")
        preview_state = gr.State(value=None)

        with gr.Row():
            with gr.Column(scale=1):
                folder = gr.Textbox(
                    label="Folder of scans",
                    placeholder="/Users/you/Pictures/roll-01",
                )
                load_btn = gr.Button("Load folder", variant="primary")
                frame = gr.Dropdown(label="Frame", choices=[], interactive=True)

                strength = gr.Slider(
                    -0.15, 0.30, value=0.0, step=0.005,
                    label="Shadows: Magenta → Green",
                )
                reach = gr.Slider(
                    0.3, 0.95, value=0.6, step=0.01, label="Shadow reach",
                )
                look = gr.Dropdown(
                    list(batch.LOOKS.keys()), value="frontier", label="Lab look",
                )
                apply_look = gr.Checkbox(value=True, label="Apply look to preview")

                with gr.Row():
                    reset_btn = gr.Button("Reset")
                    save_btn = gr.Button("Save corrected")
                with gr.Row():
                    compare_btn = gr.Button("Compare looks")
                    batch_btn = gr.Button("Process whole folder → lab look")

            with gr.Column(scale=3):
                plot = gr.Plot(label="Preview + histograms")
                status = gr.Textbox(
                    label="Status", value="Load a folder of scans to begin.",
                    interactive=False,
                )

        render_inputs = [folder, frame, strength, reach, look, apply_look, preview_state]
        render_outputs = [plot, status, preview_state]

        load_btn.click(on_load_folder, [folder], [frame, status])

        # Any control change re-renders the preview.
        frame.change(render, render_inputs, render_outputs)
        for ctrl in (strength, reach, look, apply_look):
            ctrl.change(render, render_inputs, render_outputs)

        def reset():
            return 0.0, 0.6
        reset_btn.click(reset, None, [strength, reach]).then(
            render, render_inputs, render_outputs
        )

        save_btn.click(on_save, [folder, frame, strength, reach], [status])
        compare_btn.click(on_compare, [folder, frame, preview_state], [plot, status])
        batch_btn.click(on_batch, [folder, look], [status])

    return demo


def main():
    build_app().launch(inbrowser=True)


if __name__ == "__main__":
    main()

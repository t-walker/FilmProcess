"""
FilmLab Shadow-Magenta Corrector
=================================
A small desktop tool for camera-scanned film conversions (e.g. FilmLab output).

Features
--------
* Open a directory and list every TIFF (.tif/.tiff) in it.
* Preview the selected frame with a live, downsampled view.
* Show RGB histograms split into three tonal bands: Shadows, Mids, Highlights.
  This makes the magenta-in-shadows problem obvious: the green curve sits to the
  left of (lower than) red/blue in the Shadows panel.
* A "Shadows: Magenta -> Green" slider that applies a *tone-weighted* tint
  correction concentrated in the shadows. It adds green and removes a little
  red+blue, fading out toward the highlights so it will not green your skies,
  snow, or white subjects.
* A "Shadow reach" slider controls how far up the tonal range the correction
  extends.
* "Save corrected" applies the same correction at FULL resolution and writes a
  JPEG into a `corrected/` subfolder.

The image-processing functions are written so they can be imported and unit
tested without launching the GUI.
"""

import io
import os
import glob
import threading
import numpy as np
from PIL import Image, ImageTk

import filmlab_batch as batch

# Use the non-interactive Agg backend — renders to a buffer, no Tk embedding.
# This avoids all macOS Tcl/Tk 8.5 rendering issues.
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

import tkinter as tk
from tkinter import ttk, filedialog, messagebox


PREVIEW_MAX = 1100          # longest edge of the working preview, in pixels
HIST_BINS = 48
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


# ---------------------------------------------------------------------------
# Image processing (GUI-independent, unit-testable)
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
    """Tone-weighted green/magenta tint correction concentrated in the shadows.

    strength > 0 removes magenta (adds green); strength < 0 adds magenta.
    The shift is luminance-preserving: green goes up, red+blue come down equally.
    Highlights are left untouched because the weight fades to 0 by `reach`.
    """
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
    """Return boolean masks for Shadows / Mids / Highlights by luminance."""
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
# GUI helpers
# ---------------------------------------------------------------------------
def _fig_to_photoimage(fig):
    """Render a matplotlib Figure to a Tk-compatible PhotoImage via PNG buffer."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=96, bbox_inches="tight")
    buf.seek(0)
    return ImageTk.PhotoImage(Image.open(buf))


def _build_preview_figure(display):
    """Create a Figure with the image on top and band histograms below."""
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


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("FilmLab Shadow-Magenta Corrector")
        self.geometry("1180x860")

        self.folder = None
        self.current_path = None
        self.preview = None     # cached downsampled float RGB array
        self._photo = None      # keep PhotoImage alive (prevent GC)

        self._build_ui()
        self.update_idletasks()
        self.lift()

    # -- layout --------------------------------------------------------------
    def _build_ui(self):
        # Left panel: folder + file list
        left = ttk.Frame(self, padding=8)
        left.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Button(left, text="Open folder…", command=self.open_folder).pack(fill=tk.X)
        ttk.Label(left, text="TIFF files:").pack(anchor=tk.W, pady=(8, 2))

        self.listbox = tk.Listbox(left, width=30, height=30, exportselection=False)
        self.listbox.pack(fill=tk.Y, expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)

        # Right panel: image label + controls
        right = ttk.Frame(self, padding=8)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Plain Label — displays a PhotoImage rendered by matplotlib Agg.
        # Avoids TkAgg entirely, works on any platform/Tk version.
        self.img_label = tk.Label(right, bg="#1a1a1a", anchor=tk.CENTER)
        self.img_label.pack(fill=tk.BOTH, expand=True)

        controls = ttk.Frame(right, padding=(0, 8))
        controls.pack(fill=tk.X)

        # Strength slider
        ttk.Label(controls, text="Shadows: Magenta \u2192 Green").grid(row=0, column=0, sticky=tk.W)
        self.strength = tk.DoubleVar(value=0.0)
        tk.Scale(
            controls, from_=-0.15, to=0.30, resolution=0.005,
            orient=tk.HORIZONTAL, length=420, variable=self.strength,
            command=lambda *_: self.update_view(),
        ).grid(row=0, column=1, sticky=tk.EW, padx=8)

        # Reach slider
        ttk.Label(controls, text="Shadow reach").grid(row=1, column=0, sticky=tk.W)
        self.reach = tk.DoubleVar(value=0.6)
        tk.Scale(
            controls, from_=0.3, to=0.95, resolution=0.01,
            orient=tk.HORIZONTAL, length=420, variable=self.reach,
            command=lambda *_: self.update_view(),
        ).grid(row=1, column=1, sticky=tk.EW, padx=8)

        btns = ttk.Frame(controls)
        btns.grid(row=0, column=2, rowspan=2, padx=8)
        ttk.Button(btns, text="Reset", command=self.reset).pack(fill=tk.X, pady=2)
        ttk.Button(btns, text="Save corrected", command=self.save).pack(fill=tk.X, pady=2)

        controls.columnconfigure(1, weight=1)

        # Batch lab-look row
        batchrow = ttk.LabelFrame(right, text="Batch lab-look (roll-locked, no per-photo editing)", padding=6)
        batchrow.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(batchrow, text="Look:").pack(side=tk.LEFT)
        self.look = tk.StringVar(value="frontier")
        ttk.OptionMenu(
            batchrow, self.look, "frontier", *batch.LOOKS.keys(),
            command=lambda *_: self.update_view(),
        ).pack(side=tk.LEFT, padx=6)
        self.preview_look = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            batchrow, text="Apply look to preview", variable=self.preview_look,
            command=self.update_view,
        ).pack(side=tk.LEFT, padx=6)
        self.batch_btn = ttk.Button(
            batchrow, text="Process whole folder \u2192 lab look", command=self.run_batch
        )
        self.batch_btn.pack(side=tk.LEFT, padx=6)
        ttk.Button(batchrow, text="Compare looks", command=self.open_compare).pack(side=tk.LEFT, padx=6)
        self.batch_status = ttk.Label(batchrow, text="")
        self.batch_status.pack(side=tk.LEFT, padx=6)

        self.status = ttk.Label(right, text="Open a folder of TIFF scans to begin.", anchor=tk.W)
        self.status.pack(fill=tk.X, pady=(4, 0))

    # -- actions -------------------------------------------------------------
    def open_folder(self):
        folder = filedialog.askdirectory(title="Choose a folder of TIFF scans")
        if not folder:
            return
        self.folder = folder
        files = sorted(
            [os.path.basename(p) for p in glob.glob(os.path.join(folder, "*.tif"))]
            + [os.path.basename(p) for p in glob.glob(os.path.join(folder, "*.tiff"))],
            key=str.lower,
        )
        self.listbox.delete(0, tk.END)
        for f in files:
            self.listbox.insert(tk.END, f)
        if files:
            self.status.config(text=f"{len(files)} TIFF file(s) in {folder}")
            self.listbox.selection_set(0)
            self.on_select()
        else:
            self.status.config(text=f"No TIFF files found in {folder}")

    def on_select(self, *_):
        sel = self.listbox.curselection()
        if not sel:
            return
        name = self.listbox.get(sel[0])
        self.current_path = os.path.join(self.folder, name)
        try:
            self.preview = load_rgb(self.current_path, PREVIEW_MAX)
        except Exception as e:
            messagebox.showerror("Load error", f"Could not open {name}:\n{e}")
            return
        self.update_view()

    def reset(self):
        self.strength.set(0.0)
        self.reach.set(0.6)
        self.update_view()

    def update_view(self, *_):
        if self.preview is None:
            return
        base = apply_magenta_correction(
            self.preview, float(self.strength.get()), float(self.reach.get())
        )
        if self.preview_look.get():
            transform = batch.transform_from_srgb(base)
            display = batch.apply_pipeline(base, transform, self.look.get())
            look_note = f"look={self.look.get()}"
        else:
            display = base
            look_note = "look=off"

        fig = _build_preview_figure(display)
        self._photo = _fig_to_photoimage(fig)
        fig.clear()
        self.img_label.config(image=self._photo)

        means = band_means(base)
        sh = means["Shadows"]
        self.status.config(
            text=(
                f"{os.path.basename(self.current_path)}   |   "
                f"Shadows R/G/B = {sh[0]:.0f}/{sh[1]:.0f}/{sh[2]:.0f}   "
                f"magenta (R+B)/2 - G = {sh[3]:+.1f}   "
                f"(target ~0)   |   strength={self.strength.get():.3f} "
                f"reach={self.reach.get():.2f}   |   {look_note}"
            )
        )

    def open_compare(self):
        """Show the current frame under each look (Original / Neutral / Frontier / Noritsu)."""
        if self.preview is None:
            messagebox.showinfo("No image", "Select a frame first.")
            return
        a = self.preview
        transform = batch.transform_from_srgb(a)
        panels = [
            ("Original (FilmLab)", a),
            ("Neutral", batch.apply_pipeline(a, transform, "neutral")),
            ("Frontier", batch.apply_pipeline(a, transform, "frontier")),
            ("Noritsu", batch.apply_pipeline(a, transform, "noritsu")),
        ]
        fig = Figure(figsize=(10.5, 7.8), constrained_layout=True)
        for idx, (title, img) in enumerate(panels):
            ax = fig.add_subplot(2, 2, idx + 1)
            ax.imshow(img)
            ax.set_title(title, fontsize=11)
            ax.axis("off")

        win = tk.Toplevel(self)
        win.title(f"Look comparison \u2014 {os.path.basename(self.current_path)}")
        win.geometry("1100x820")
        photo = _fig_to_photoimage(fig)
        fig.clear()
        lbl = tk.Label(win, image=photo)
        lbl.image = photo  # keep reference alive
        lbl.pack(fill=tk.BOTH, expand=True)

    def run_batch(self):
        """Roll-locked lab-look pass over every image in the current folder."""
        if not self.folder:
            messagebox.showinfo("No folder", "Open a folder first.")
            return
        look = self.look.get()
        self.batch_btn.config(state=tk.DISABLED)

        def progress(i, n, msg):
            self.after(0, lambda: self.batch_status.config(text=f"[{i}/{n}] {msg}"))

        def worker():
            try:
                out_dir, outs, _ = batch.process_folder(self.folder, look=look, progress_cb=progress)
                self.after(0, lambda: self._batch_done(out_dir, len(outs)))
            except Exception as e:
                self.after(0, lambda: self._batch_error(e))

        threading.Thread(target=worker, daemon=True).start()

    def _batch_done(self, out_dir, n):
        self.batch_btn.config(state=tk.NORMAL)
        self.batch_status.config(text=f"Done: {n} files")
        messagebox.showinfo("Batch complete", f"{n} files written to:\n{out_dir}")

    def _batch_error(self, e):
        self.batch_btn.config(state=tk.NORMAL)
        self.batch_status.config(text="Error")
        messagebox.showerror("Batch error", str(e))

    def save(self):
        if self.current_path is None:
            return
        try:
            full = load_rgb(self.current_path)
            corrected = apply_magenta_correction(
                full, float(self.strength.get()), float(self.reach.get())
            )
            out_dir = os.path.join(self.folder, "corrected")
            os.makedirs(out_dir, exist_ok=True)
            base = os.path.splitext(os.path.basename(self.current_path))[0]
            out_path = os.path.join(out_dir, base + ".jpg")
            Image.fromarray((corrected * 255).astype("uint8")).save(out_path, "JPEG", quality=95)
            self.status.config(text=f"Saved: {out_path}")
            messagebox.showinfo("Saved", f"Corrected image written to:\n{out_path}")
        except Exception as e:
            messagebox.showerror("Save error", str(e))


def main():
    App().mainloop()


if __name__ == "__main__":
    main()

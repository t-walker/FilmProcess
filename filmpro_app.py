"""
FilmPro Color — staged desktop UI (PySide6)
===========================================
A 3-stage workflow to batch-correct already-converted film scans that look
"too red" into uniform, professional, roll-consistent color.

  Stage 1 — Select:     open a folder, tick the frames that form one roll.
  Stage 2 — Gallery:    analyze the roll, apply ONE overall look to all frames,
                        see the whole roll update live in a thumbnail gallery.
  Stage 3 — Fine-tune:  adjust individual frames (overrides on top of the roll
                        look), then export.

CPU (NumPy) by default; optional Apple-Silicon GPU via PyTorch if installed.

    python3 filmpro_app.py
"""

from __future__ import annotations

import os
import sys
import traceback

import numpy as np
from PIL import Image

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, Signal, QObject, QRunnable, QThreadPool, QTimer

import filmpro_core as fp

GALLERY_THUMB = 240          # raw thumbnail size cached for gallery/filmstrip
PREVIEW_MAX = 1400           # working preview size for the fine-tune stage


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def numpy_to_qimage(arr: np.ndarray) -> QtGui.QImage:
    a = np.ascontiguousarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))
    h, w, _ = a.shape
    return QtGui.QImage(a.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()


def numpy_to_pixmap(arr: np.ndarray) -> QtGui.QPixmap:
    return QtGui.QPixmap.fromImage(numpy_to_qimage(arr))


def make_histogram_image(arr: np.ndarray, w=256, h=84) -> QtGui.QImage:
    img = QtGui.QImage(w, h, QtGui.QImage.Format_RGB888)
    img.fill(QtGui.QColor(24, 24, 24))
    pnt = QtGui.QPainter(img)
    bins = 128
    centers = np.linspace(0, 1, bins)
    hists = [np.histogram(arr[..., c], bins=bins, range=(0, 1))[0] for c in range(3)]
    peak = max(1, max(int(h.max()) for h in hists))
    cols = [QtGui.QColor(230, 70, 70), QtGui.QColor(70, 210, 90), QtGui.QColor(80, 130, 240)]
    for ch, hh in enumerate(hists):
        pen = QtGui.QPen(cols[ch]); pen.setWidth(1); pnt.setPen(pen)
        pts = [QtCore.QPoint(int(centers[i] * (w - 1)),
                             int(h - 1 - (hh[i] / peak) * (h - 4))) for i in range(bins)]
        pnt.drawPolyline(QtGui.QPolygon(pts))
    pnt.end()
    return img


# --------------------------------------------------------------------------
# Threading
# --------------------------------------------------------------------------
class WorkerSignals(QObject):
    finished = Signal(object)
    progress = Signal(int, int, str)
    error = Signal(str)


class Worker(QRunnable):
    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args = fn, args
        self.signals = WorkerSignals()

    @QtCore.Slot()
    def run(self):
        try:
            result = self.fn(*self.args, _signals=self.signals)
        except Exception as e:  # noqa: BLE001
            try:
                self.signals.error.emit(f"{e}\n{traceback.format_exc()}")
            except RuntimeError:
                pass
        else:
            try:
                self.signals.finished.emit(result)
            except RuntimeError:
                pass


class ThumbSignals(QObject):
    thumb = Signal(str, object)     # (path, ndarray small RGB)
    done = Signal()


class ArrayThumbLoader(QRunnable):
    """Loads small RAW thumbnail arrays so they can be re-processed live."""
    def __init__(self, paths, size=GALLERY_THUMB):
        super().__init__()
        self.paths, self.size = paths, size
        self.signals = ThumbSignals()
        self._cancel = False

    def cancel(self):
        self._cancel = True

    @QtCore.Slot()
    def run(self):
        for p in self.paths:
            if self._cancel:
                return
            try:
                im = Image.open(p).convert("RGB")
                im.thumbnail((self.size, self.size))
                arr = np.asarray(im, dtype=np.float32) / 255.0
            except Exception:
                continue
            try:
                self.signals.thumb.emit(p, arr)
            except RuntimeError:
                return
        try:
            self.signals.done.emit()
        except RuntimeError:
            pass


def _analyze_job(paths, _signals=None):
    def cb(done, total):
        if _signals:
            _signals.progress.emit(done, total, "Analyzing roll…")
    return fp.analyze_roll(paths, max_side=500, max_workers=10, progress=cb)


def _export_job(paths, out_dir, corr, params_for, out_ext, quality, _signals=None):
    def cb(done, total, name):
        if _signals:
            _signals.progress.emit(done, total, name)
    return fp.export_batch(paths, out_dir, corr, params_for, out_ext=out_ext,
                           quality=quality, progress=cb)


# --------------------------------------------------------------------------
# Slider row
# --------------------------------------------------------------------------
class Slider(QtWidgets.QWidget):
    changed = Signal()

    def __init__(self, label, lo, hi, value, step=0.01, fmt="{:+.2f}"):
        super().__init__()
        self.lo, self.hi, self.step, self.fmt = lo, hi, step, fmt
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.name = QtWidgets.QLabel(label)
        self.name.setMinimumWidth(78)
        self.s = QtWidgets.QSlider(Qt.Horizontal)
        self.s.setMinimum(0)
        self.s.setMaximum(int(round((hi - lo) / step)))
        self.s.setValue(int(round((value - lo) / step)))
        self.val = QtWidgets.QLabel()
        self.val.setMinimumWidth(46)
        self.val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.name)
        lay.addWidget(self.s, 1)
        lay.addWidget(self.val)
        self.s.valueChanged.connect(self._on)
        self._update_label()

    def value(self) -> float:
        return self.lo + self.s.value() * self.step

    def set_value(self, v: float):
        self.s.blockSignals(True)
        self.s.setValue(int(round((v - self.lo) / self.step)))
        self.s.blockSignals(False)
        self._update_label()

    def _update_label(self):
        self.val.setText(self.fmt.format(self.value()))

    def _on(self):
        self._update_label()
        self.changed.emit()


class GuidedDialog(QtWidgets.QDialog):
    """Guided auto-correct: 'pick the better of two' until it looks right.

    Renders two candidates (A = current best, B = a small step) on the preview
    image and asks the novice which they prefer; a few clicks converge to a
    pleasing look. Backed by fp.GuidedCorrect (pure-NumPy dueling search)."""

    def __init__(self, parent, base_arr, corr, base_params):
        super().__init__(parent)
        self.setWindowTitle("Guided Auto-Correct")
        self.base_arr = base_arr
        self.corr = corr
        seed_img = fp.process(base_arr, corr, base_params)
        self.gc = fp.GuidedCorrect(base_params, seed_img)
        self._result = None

        v = QtWidgets.QVBoxLayout(self)
        self.hint = QtWidgets.QLabel(); self.hint.setAlignment(Qt.AlignCenter)
        self.hint.setStyleSheet("font-weight:bold; font-size:13px;")
        v.addWidget(self.hint)
        sub = QtWidgets.QLabel("Pick whichever you like better. Click \u201cLooks "
                               "good\u201d anytime to keep it.")
        sub.setAlignment(Qt.AlignCenter); sub.setStyleSheet("color:#888;")
        v.addWidget(sub)
        row = QtWidgets.QHBoxLayout()
        self.lblA = QtWidgets.QLabel(); self.lblB = QtWidgets.QLabel()
        for lbl in (self.lblA, self.lblB):
            lbl.setAlignment(Qt.AlignCenter); lbl.setMinimumSize(360, 360)
        row.addWidget(self.lblA); row.addWidget(self.lblB)
        v.addLayout(row)
        btns = QtWidgets.QHBoxLayout()
        self.btnA = QtWidgets.QPushButton("\u25c0  Left looks better")
        self.btnB = QtWidgets.QPushButton("Right looks better  \u25b6")
        self.btnOk = QtWidgets.QPushButton("\U0001f44d Looks good \u2014 use it")
        self.btnCancel = QtWidgets.QPushButton("Cancel")
        self.btnA.clicked.connect(lambda: self._choose(False))
        self.btnB.clicked.connect(lambda: self._choose(True))
        self.btnOk.clicked.connect(self._finish)
        self.btnCancel.clicked.connect(self.reject)
        for b in (self.btnA, self.btnB, self.btnOk, self.btnCancel):
            btns.addWidget(b)
        v.addLayout(btns)
        self._show_round()

    def _render(self, p):
        out = fp.process(self.base_arr, self.corr, p)
        return numpy_to_pixmap(out).scaled(360, 360, Qt.KeepAspectRatio,
                                           Qt.SmoothTransformation)

    def _show_round(self):
        if self.gc.done():
            self._finish(); return
        self.A, self.B = self.gc.propose_pair()
        self.lblA.setPixmap(self._render(self.A))
        self.lblB.setPixmap(self._render(self.B))
        self.hint.setText(f"Round {self.gc.rounds + 1} \u00b7 tuning "
                          f"{self.gc.axis_name()} \u2014 which looks better?")

    def _choose(self, chose_B):
        self.gc.feedback(chose_B)
        self._show_round()

    def _finish(self):
        self._result = self.gc.result()
        self.accept()

    def result_params(self):
        return self._result


# --------------------------------------------------------------------------
# Main window — staged wizard
# --------------------------------------------------------------------------
STAGES = ["1 · Select", "2 · Gallery & Look", "3 · Fine-tune & Export"]


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FilmPro Color")
        self.resize(1380, 900)
        self.pool = QThreadPool.globalInstance()

        # shared state
        self.folder = None
        self.all_paths: list[str] = []
        self.selected: list[str] = []
        self.corr = None
        self.roll_params = fp.Params(look="neutral")
        self.overrides: dict[str, fp.Params] = {}
        self.thumb_arrays: dict[str, np.ndarray] = {}
        self.preview_cache: dict[str, np.ndarray] = {}
        self.current_path = None
        self.show_before = False
        self._thumb_loader = None
        self._workers = set()

        self._build_ui()
        self._preview_timer = QTimer(self); self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(35); self._preview_timer.timeout.connect(self._render_preview)
        self._gallery_timer = QTimer(self); self._gallery_timer.setSingleShot(True)
        self._gallery_timer.setInterval(120); self._gallery_timer.timeout.connect(self._refresh_gallery)
        self.go_to_stage(0)

    # ----- effective params -------------------------------------------------
    def _eff(self, path) -> fp.Params:
        return self.overrides.get(path, self.roll_params)

    # ----- film-stock dropdown helpers --------------------------------------
    def _make_stock_combo(self) -> QtWidgets.QComboBox:
        cb = QtWidgets.QComboBox()
        cb.addItem("None", "none")
        for group, names in fp.FILM_STOCK_GROUPS:
            cb.insertSeparator(cb.count())
            cb.addItem(f"\u2014 {group} \u2014", None)
            cb.model().item(cb.count() - 1).setEnabled(False)
            for n in names:
                cb.addItem("    " + n, n)
        return cb

    def _stock_value(self, cb: QtWidgets.QComboBox) -> str:
        d = cb.currentData()
        return d if d else "none"

    def _set_stock(self, cb: QtWidgets.QComboBox, name: str) -> None:
        for i in range(cb.count()):
            if cb.itemData(i) == name:
                cb.setCurrentIndex(i); return
        cb.setCurrentIndex(0)

    def _auto_correct(self):
        if self.current_path is None or self.corr is None:
            return
        base = self.preview_cache.get(self.current_path)
        if base is None:
            return
        dlg = GuidedDialog(self, base, self.corr, self._eff(self.current_path))
        if dlg.exec() and dlg.result_params() is not None:
            self.overrides[self.current_path] = dlg.result_params()
            self._load_sliders_from_params(dlg.result_params())
            self._update_override_label()
            self._render_preview()
            self._set_filmstrip_icon(self.current_path)

    # ----- worker helper ----------------------------------------------------
    def _start(self, fn, *args, on_finished=None, on_progress=None):
        w = Worker(fn, *args)
        self._workers.add(w)
        if on_finished:
            w.signals.finished.connect(on_finished)
        if on_progress:
            w.signals.progress.connect(on_progress)
        w.signals.finished.connect(lambda *_: self._workers.discard(w))
        w.signals.error.connect(self._on_error)
        w.signals.error.connect(lambda *_: self._workers.discard(w))
        self.pool.start(w)

    # ----- UI scaffold ------------------------------------------------------
    def _build_ui(self):
        central = QtWidgets.QWidget(); self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        head = QtWidgets.QHBoxLayout()
        self.step_lbls = []
        for i, name in enumerate(STAGES):
            l = QtWidgets.QLabel(name)
            l.setStyleSheet("padding:6px 12px; border-radius:4px; color:#888;")
            head.addWidget(l); self.step_lbls.append(l)
            if i < len(STAGES) - 1:
                arr = QtWidgets.QLabel("→"); arr.setStyleSheet("color:#555;"); head.addWidget(arr)
        head.addStretch(1)
        self.backend_lbl = QtWidgets.QLabel("⚙ " + fp.backend_name())
        self.backend_lbl.setStyleSheet("color:#7c7;")
        head.addWidget(self.backend_lbl)
        root.addLayout(head)

        self.stack = QtWidgets.QStackedWidget()
        root.addWidget(self.stack, 1)
        self.stack.addWidget(self._build_stage1())
        self.stack.addWidget(self._build_stage2())
        self.stack.addWidget(self._build_stage3())

        foot = QtWidgets.QHBoxLayout()
        self.back_btn = QtWidgets.QPushButton("← Back")
        self.back_btn.clicked.connect(self._back)
        self.next_btn = QtWidgets.QPushButton("Next →")
        self.next_btn.setStyleSheet("font-weight:bold; padding:6px 16px;")
        self.next_btn.clicked.connect(self._next)
        self.progress = QtWidgets.QProgressBar(); self.progress.setVisible(False)
        self.progress.setMaximumWidth(240)
        self.status = QtWidgets.QLabel(""); self.status.setStyleSheet("color:#9c9;")
        foot.addWidget(self.back_btn)
        foot.addWidget(self.next_btn)
        foot.addWidget(self.progress)
        foot.addWidget(self.status, 1)
        root.addLayout(foot)

    # ---- Stage 1: select ---------------------------------------------------
    def _build_stage1(self):
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w)
        bar = QtWidgets.QHBoxLayout()
        self.open_btn = QtWidgets.QPushButton("Open folder…")
        self.open_btn.clicked.connect(self.open_folder)
        self.folder_lbl = QtWidgets.QLabel("No folder open"); self.folder_lbl.setStyleSheet("color:#aaa;")
        self.all_btn = QtWidgets.QPushButton("Select all")
        self.none_btn = QtWidgets.QPushButton("Select none")
        self.all_btn.clicked.connect(lambda: self._set_all_checked(True))
        self.none_btn.clicked.connect(lambda: self._set_all_checked(False))
        bar.addWidget(self.open_btn); bar.addWidget(self.folder_lbl, 1)
        bar.addWidget(self.all_btn); bar.addWidget(self.none_btn)
        v.addLayout(bar)
        v.addWidget(QtWidgets.QLabel("Tick the frames that belong to ONE roll "
                                     "(same film + same scan light):"))
        self.select_list = QtWidgets.QListWidget()
        self.select_list.setViewMode(QtWidgets.QListView.IconMode)
        self.select_list.setIconSize(QtCore.QSize(150, 150))
        self.select_list.setResizeMode(QtWidgets.QListView.Adjust)
        self.select_list.setMovement(QtWidgets.QListView.Static)
        self.select_list.setSpacing(8)
        self.select_list.itemChanged.connect(lambda *_: self._update_select_count())
        v.addWidget(self.select_list, 1)
        self.select_count = QtWidgets.QLabel("")
        v.addWidget(self.select_count)
        return w

    # ---- Stage 2: gallery + overall look -----------------------------------
    def _build_stage2(self):
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w)
        body = QtWidgets.QHBoxLayout(); v.addLayout(body, 1)

        # Gallery on the left.
        self.gallery = QtWidgets.QListWidget()
        self.gallery.setViewMode(QtWidgets.QListView.IconMode)
        self.gallery.setIconSize(QtCore.QSize(190, 190))
        self.gallery.setResizeMode(QtWidgets.QListView.Adjust)
        self.gallery.setMovement(QtWidgets.QListView.Static)
        self.gallery.setSpacing(8)
        self.gallery.itemDoubleClicked.connect(self._gallery_double)
        body.addWidget(self.gallery, 1)

        # Roll controls on the right — vertical, full-width sliders.
        panel = QtWidgets.QVBoxLayout()
        panel.addWidget(QtWidgets.QLabel("Overall look"))
        self.g_look = QtWidgets.QComboBox(); self.g_look.addItems(list(fp.LOOKS.keys()))
        self.g_look.setCurrentText("neutral")
        self.g_look.currentTextChanged.connect(self._roll_changed)
        panel.addWidget(self.g_look)
        panel.addWidget(QtWidgets.QLabel("Film stock"))
        self.g_stock = self._make_stock_combo()
        self.g_stock.currentIndexChanged.connect(self._roll_changed)
        panel.addWidget(self.g_stock)
        self.g_stock_amt = Slider("Film amount", 0, 1, 0.6, 0.01, "{:.0%}")
        self.g_strength = Slider("Strength", 0, 1, 1.0, 0.01, "{:.0%}")
        self.g_warmth = Slider("Warmth", -1, 1, 0.0)
        self.g_contrast = Slider("Contrast", -0.15, 0.15, 0.0, 0.01, "{:+.0%}")
        self.g_fade = Slider("Lab Fade", 0, 1, 0.0, 0.01, "{:.0%}")
        self.g_glow = Slider("Lab Glow", 0, 1, 0.0, 0.01, "{:.0%}")
        self.g_sat = Slider("Saturation", 0, 2, 1.0, 0.01, "{:.2f}")
        self.g_halation = Slider("Halation", 0, 1, 0.0, 0.01, "{:.0%}")
        for s in (self.g_stock_amt, self.g_strength, self.g_warmth, self.g_contrast,
                  self.g_fade, self.g_glow, self.g_sat, self.g_halation):
            s.changed.connect(self._roll_changed)
            panel.addWidget(s)
        panel.addStretch(1)
        hint = QtWidgets.QLabel("The look applies to the whole roll. "
                                "Double-click a frame to fine-tune it next.")
        hint.setWordWrap(True); hint.setStyleSheet("color:#888;")
        panel.addWidget(hint)
        pw = QtWidgets.QWidget(); pw.setLayout(panel); pw.setFixedWidth(300)
        body.addWidget(pw)
        return w

    # ---- Stage 3: per-image fine-tune --------------------------------------
    def _build_stage3(self):
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w)
        body = QtWidgets.QHBoxLayout(); v.addLayout(body, 1)

        left = QtWidgets.QVBoxLayout()
        self.preview = QtWidgets.QLabel("Select a frame")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(520, 460)
        self.preview.setStyleSheet("background:#161616; color:#666;")
        left.addWidget(self.preview, 1)
        prow = QtWidgets.QHBoxLayout()
        self.before_btn = QtWidgets.QPushButton("Hold to compare (original)")
        self.before_btn.pressed.connect(lambda: self._set_before(True))
        self.before_btn.released.connect(lambda: self._set_before(False))
        prow.addWidget(self.before_btn); prow.addStretch(1)
        self.hist = QtWidgets.QLabel(); self.hist.setFixedSize(256, 84)
        self.hist.setStyleSheet("background:#181818;")
        prow.addWidget(self.hist)
        left.addLayout(prow)
        body.addLayout(left, 1)

        right = QtWidgets.QVBoxLayout()
        self.img_lbl = QtWidgets.QLabel("—"); self.img_lbl.setStyleSheet("font-weight:bold;")
        right.addWidget(self.img_lbl)
        self.override_lbl = QtWidgets.QLabel("using roll look")
        self.override_lbl.setStyleSheet("color:#888; font-size:11px;")
        right.addWidget(self.override_lbl)
        self.i_strength = Slider("Strength", 0, 1, 1.0, 0.01, "{:.0%}")
        self.i_warmth = Slider("Warmth", -1, 1, 0.0)
        self.i_tint = Slider("Tint", -1, 1, 0.0)
        self.i_exposure = Slider("Exposure", -1, 1, 0.0)
        self.i_contrast = Slider("Contrast", -0.15, 0.15, 0.0, 0.01, "{:+.0%}")
        self.i_fade = Slider("Lab Fade", 0, 1, 0.0, 0.01, "{:.0%}")
        self.i_glow = Slider("Lab Glow", 0, 1, 0.0, 0.01, "{:.0%}")
        self.i_sat = Slider("Saturation", 0, 2, 1.0, 0.01, "{:.2f}")
        self.i_halation = Slider("Halation", 0, 1, 0.0, 0.01, "{:.0%}")
        self.i_stock_amt = Slider("Film amount", 0, 1, 0.6, 0.01, "{:.0%}")
        for s in (self.i_strength, self.i_warmth, self.i_tint, self.i_exposure,
                  self.i_contrast, self.i_fade, self.i_glow, self.i_sat,
                  self.i_halation, self.i_stock_amt):
            s.changed.connect(self._image_changed); right.addWidget(s)
        sr = QtWidgets.QHBoxLayout()
        sr.addWidget(QtWidgets.QLabel("Film stock"))
        self.i_stock = self._make_stock_combo()
        self.i_stock.currentIndexChanged.connect(self._image_changed)
        sr.addWidget(self.i_stock, 1)
        right.addLayout(sr)
        lr = QtWidgets.QHBoxLayout()
        lr.addWidget(QtWidgets.QLabel("Look"))
        self.i_look = QtWidgets.QComboBox(); self.i_look.addItems(list(fp.LOOKS.keys()))
        self.i_look.currentTextChanged.connect(self._image_changed)
        lr.addWidget(self.i_look, 1)
        right.addLayout(lr)
        self.auto_btn = QtWidgets.QPushButton("\u2728 Auto-Correct (guided)\u2026")
        self.auto_btn.clicked.connect(self._auto_correct)
        right.addWidget(self.auto_btn)
        self.reset_img_btn = QtWidgets.QPushButton("Reset this frame to roll look")
        self.reset_img_btn.clicked.connect(self._reset_image)
        right.addWidget(self.reset_img_btn)
        right.addStretch(1)
        right.addWidget(self._hr())
        er = QtWidgets.QHBoxLayout()
        er.addWidget(QtWidgets.QLabel("Format"))
        self.fmt = QtWidgets.QComboBox(); self.fmt.addItems(["JPEG (.jpg)", "TIFF (.tiff)", "PNG (.png)"])
        er.addWidget(self.fmt, 1)
        right.addLayout(er)
        self.export_btn = QtWidgets.QPushButton("Export Roll…")
        self.export_btn.setStyleSheet("font-weight:bold; padding:8px;")
        self.export_btn.clicked.connect(self.export_selected)
        right.addWidget(self.export_btn)
        holder = QtWidgets.QWidget(); holder.setLayout(right); holder.setMaximumWidth(330)
        body.addWidget(holder)

        self.filmstrip = QtWidgets.QListWidget()
        self.filmstrip.setViewMode(QtWidgets.QListView.IconMode)
        self.filmstrip.setIconSize(QtCore.QSize(96, 96))
        self.filmstrip.setFixedHeight(132)
        self.filmstrip.setFlow(QtWidgets.QListView.LeftToRight)
        self.filmstrip.setWrapping(False)
        self.filmstrip.setMovement(QtWidgets.QListView.Static)
        self.filmstrip.currentItemChanged.connect(self._filmstrip_select)
        v.addWidget(self.filmstrip)
        return w

    def _hr(self):
        line = QtWidgets.QFrame(); line.setFrameShape(QtWidgets.QFrame.HLine)
        line.setStyleSheet("color:#444;"); return line

    # ----- navigation -------------------------------------------------------
    def go_to_stage(self, i):
        self.stack.setCurrentIndex(i)
        for j, l in enumerate(self.step_lbls):
            if j == i:
                l.setStyleSheet("padding:6px 12px; border-radius:4px; background:#5a82c8; color:white;")
            else:
                l.setStyleSheet("padding:6px 12px; border-radius:4px; color:#888;")
        self.back_btn.setVisible(i > 0)
        last = (i == len(STAGES) - 1)
        self.next_btn.setText("Finish" if last else "Next →")
        self.next_btn.setVisible(not last)
        if i == 1:
            self._enter_stage2()
        elif i == 2:
            self._enter_stage3()

    def _back(self):
        self.go_to_stage(max(0, self.stack.currentIndex() - 1))

    def _next(self):
        i = self.stack.currentIndex()
        if i == 0 and not self._checked_paths():
            self.status.setText("Tick at least one frame first."); return
        self.go_to_stage(min(len(STAGES) - 1, i + 1))

    # ----- Stage 1 logic ----------------------------------------------------
    def open_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose folder of scans")
        if not d:
            return
        self.folder = d
        self.folder_lbl.setText(d)
        self.all_paths = fp.list_images(d)
        self.thumb_arrays.clear(); self.preview_cache.clear()
        self.overrides.clear(); self.corr = None
        if self._thumb_loader:
            self._thumb_loader.cancel()
        self.select_list.clear()
        for p in self.all_paths:
            it = QtWidgets.QListWidgetItem(os.path.basename(p))
            it.setData(Qt.UserRole, p)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked)
            it.setIcon(self._placeholder_icon())
            self.select_list.addItem(it)
        self._update_select_count()
        if self.all_paths:
            self._load_thumbs(self.all_paths)

    def _placeholder_icon(self):
        pm = QtGui.QPixmap(150, 150); pm.fill(QtGui.QColor(45, 45, 48))
        return QtGui.QIcon(pm)

    def _load_thumbs(self, paths):
        loader = ArrayThumbLoader(paths)
        loader.signals.thumb.connect(self._on_thumb)
        self._thumb_loader = loader
        self.pool.start(loader)

    def _on_thumb(self, path, arr):
        self.thumb_arrays[path] = arr
        for i in range(self.select_list.count()):
            it = self.select_list.item(i)
            if it.data(Qt.UserRole) == path:
                it.setIcon(QtGui.QIcon(numpy_to_pixmap(arr))); break
        self._set_gallery_icon(path)
        self._set_filmstrip_icon(path)

    def _set_all_checked(self, checked):
        st = Qt.Checked if checked else Qt.Unchecked
        for i in range(self.select_list.count()):
            self.select_list.item(i).setCheckState(st)

    def _checked_paths(self):
        out = []
        for i in range(self.select_list.count()):
            it = self.select_list.item(i)
            if it.checkState() == Qt.Checked:
                out.append(it.data(Qt.UserRole))
        return out

    def _update_select_count(self):
        self.select_count.setText(f"{len(self._checked_paths())} frame(s) selected for the roll.")

    # ----- Stage 2 logic ----------------------------------------------------
    def _enter_stage2(self):
        new_sel = self._checked_paths()
        if new_sel != self.selected:
            self.selected = new_sel
            self.corr = None
            self.overrides.clear()
        self.gallery.clear()
        for p in self.selected:
            it = QtWidgets.QListWidgetItem(os.path.basename(p))
            it.setData(Qt.UserRole, p)
            arr = self.thumb_arrays.get(p)
            it.setIcon(QtGui.QIcon(numpy_to_pixmap(arr)) if arr is not None
                       else self._placeholder_icon())
            self.gallery.addItem(it)
        missing = [p for p in self.selected if p not in self.thumb_arrays]
        if missing:
            self._load_thumbs(missing)
        if self.corr is None:
            self.status.setText("Analyzing roll…")
            self.progress.setVisible(True); self.progress.setRange(0, len(self.selected))
            self.next_btn.setEnabled(False)
            self._start(_analyze_job, self.selected,
                        on_finished=self._on_analyzed, on_progress=self._on_progress)
        else:
            self._refresh_gallery()

    def _on_analyzed(self, corr):
        self.corr = corr
        self.progress.setVisible(False)
        self.next_btn.setEnabled(True)
        d = corr.as_dict()
        self.status.setText(f"Roll analyzed ({d['n_frames']} frames). "
                            "Pick an overall look, then continue.")
        self._refresh_gallery()

    def _roll_params_from_sliders(self):
        return fp.Params(
            strength=self.g_strength.value(),
            warmth=self.g_warmth.value(),
            contrast=self.g_contrast.value(),
            fade=self.g_fade.value(),
            glow=self.g_glow.value(),
            saturation=self.g_sat.value(),
            look=self.g_look.currentText(),
            film_stock=self._stock_value(self.g_stock),
            film_amount=self.g_stock_amt.value(),
            halation=self.g_halation.value(),
        )

    def _roll_changed(self):
        self.roll_params = self._roll_params_from_sliders()
        self._gallery_timer.start()

    def _refresh_gallery(self):
        for i in range(self.gallery.count()):
            self._set_gallery_icon(self.gallery.item(i).data(Qt.UserRole))

    def _set_gallery_icon(self, path):
        for i in range(self.gallery.count()):
            it = self.gallery.item(i)
            if it.data(Qt.UserRole) != path:
                continue
            arr = self.thumb_arrays.get(path)
            if arr is None:
                return
            out = fp.process(arr, self.corr, self._eff(path)) if self.corr else arr
            it.setIcon(QtGui.QIcon(numpy_to_pixmap(out)))
            return

    def _gallery_double(self, item):
        self.current_path = item.data(Qt.UserRole)
        self.go_to_stage(2)

    # ----- Stage 3 logic ----------------------------------------------------
    def _enter_stage3(self):
        self.filmstrip.blockSignals(True)
        self.filmstrip.clear()
        target_row = 0
        for idx, p in enumerate(self.selected):
            it = QtWidgets.QListWidgetItem(os.path.basename(p))
            it.setData(Qt.UserRole, p)
            it.setToolTip(os.path.basename(p))
            self.filmstrip.addItem(it)
            self._set_filmstrip_icon(p)
            if p == self.current_path:
                target_row = idx
        self.filmstrip.blockSignals(False)
        if self.selected:
            self.filmstrip.setCurrentRow(target_row)
            self._select_image(self.selected[target_row])

    def _set_filmstrip_icon(self, path):
        for i in range(self.filmstrip.count()):
            it = self.filmstrip.item(i)
            if it.data(Qt.UserRole) != path:
                continue
            arr = self.thumb_arrays.get(path)
            if arr is None:
                it.setIcon(self._placeholder_icon()); return
            out = fp.process(arr, self.corr, self._eff(path)) if self.corr else arr
            it.setIcon(QtGui.QIcon(numpy_to_pixmap(out)))
            return

    def _filmstrip_select(self, cur, _prev):
        if cur is not None:
            self._select_image(cur.data(Qt.UserRole))

    def _select_image(self, path):
        self.current_path = path
        if path not in self.preview_cache:
            try:
                self.preview_cache[path] = fp.load_rgb(path, PREVIEW_MAX)
            except Exception as e:  # noqa: BLE001
                self.status.setText(f"Load error: {e}"); return
        self.img_lbl.setText(os.path.basename(path))
        self._load_sliders_from_params(self._eff(path))
        self._update_override_label()
        self._render_preview()

    def _load_sliders_from_params(self, p: fp.Params):
        sliders = (self.i_strength, self.i_warmth, self.i_tint, self.i_exposure,
                   self.i_contrast, self.i_fade, self.i_glow, self.i_sat,
                   self.i_halation, self.i_stock_amt)
        for s in sliders:
            s.blockSignals(True)
        self.i_look.blockSignals(True)
        self.i_stock.blockSignals(True)
        self.i_strength.set_value(p.strength)
        self.i_warmth.set_value(p.warmth)
        self.i_tint.set_value(p.tint)
        self.i_exposure.set_value(p.exposure)
        self.i_contrast.set_value(p.contrast)
        self.i_fade.set_value(p.fade)
        self.i_glow.set_value(p.glow)
        self.i_sat.set_value(p.saturation)
        self.i_halation.set_value(p.halation)
        self.i_stock_amt.set_value(p.film_amount)
        self.i_look.setCurrentText(p.look)
        self._set_stock(self.i_stock, p.film_stock)
        for s in sliders:
            s.blockSignals(False)
        self.i_look.blockSignals(False)
        self.i_stock.blockSignals(False)

    def _image_changed(self):
        if self.current_path is None:
            return
        self.overrides[self.current_path] = fp.Params(
            strength=self.i_strength.value(),
            warmth=self.i_warmth.value(),
            tint=self.i_tint.value(),
            exposure=self.i_exposure.value(),
            contrast=self.i_contrast.value(),
            fade=self.i_fade.value(),
            glow=self.i_glow.value(),
            saturation=self.i_sat.value(),
            look=self.i_look.currentText(),
            film_stock=self._stock_value(self.i_stock),
            film_amount=self.i_stock_amt.value(),
            halation=self.i_halation.value(),
        )
        self._update_override_label()
        self._queue_preview()
        self._set_filmstrip_icon(self.current_path)

    def _reset_image(self):
        if self.current_path in self.overrides:
            del self.overrides[self.current_path]
        self._load_sliders_from_params(self.roll_params)
        self._update_override_label()
        self._render_preview()
        self._set_filmstrip_icon(self.current_path)

    def _update_override_label(self):
        if self.current_path in self.overrides:
            self.override_lbl.setText("✎ custom (overrides roll look)")
            self.override_lbl.setStyleSheet("color:#e0a060; font-size:11px;")
        else:
            self.override_lbl.setText("using roll look")
            self.override_lbl.setStyleSheet("color:#888; font-size:11px;")

    def _set_before(self, on):
        self.show_before = on
        self._render_preview()

    def _queue_preview(self):
        self._preview_timer.start()

    def _render_preview(self):
        if self.current_path is None or self.current_path not in self.preview_cache:
            return
        base = self.preview_cache[self.current_path]
        disp = base if self.show_before else fp.process(base, self.corr, self._eff(self.current_path))
        pm = numpy_to_pixmap(disp).scaled(self.preview.width(), self.preview.height(),
                                          Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview.setPixmap(pm)
        self.hist.setPixmap(QtGui.QPixmap.fromImage(make_histogram_image(disp)))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.stack.currentIndex() == 2:
            self._queue_preview()

    # ----- export -----------------------------------------------------------
    def export_selected(self):
        if not self.selected:
            self.status.setText("No frames selected."); return
        if self.corr is None:
            self.status.setText("Analyze the roll first (stage 2)."); return
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose output folder")
        if not out_dir:
            return
        ext = {0: ".jpg", 1: ".tiff", 2: ".png"}[self.fmt.currentIndex()]
        overrides = dict(self.overrides)
        roll = self.roll_params

        def params_for(path):
            return overrides.get(path, roll)
        self.export_btn.setEnabled(False)
        self.progress.setVisible(True); self.progress.setRange(0, len(self.selected))
        self.status.setText("Exporting…")
        self._start(_export_job, self.selected, out_dir, self.corr, params_for, ext, 95,
                    on_finished=lambda r: self._on_exported(r, out_dir),
                    on_progress=self._on_progress)

    def _on_exported(self, results, out_dir):
        self.export_btn.setEnabled(True)
        self.progress.setVisible(False)
        errs = [r for r in results if isinstance(r, str) and r.startswith("ERROR")]
        n_over = len(self.overrides)
        self.status.setText(
            f"Exported {len(results) - len(errs)} file(s) to {out_dir} "
            f"({n_over} fine-tuned)" + (f"  · {len(errs)} errors" if errs else ""))

    # ----- shared -----------------------------------------------------------
    def _on_progress(self, done, total, name):
        self.progress.setValue(done)

    def _on_error(self, msg):
        self.next_btn.setEnabled(True)
        self.export_btn.setEnabled(True)
        self.progress.setVisible(False)
        self.status.setText("Error: " + msg.splitlines()[0])

    def closeEvent(self, e):
        if self._thumb_loader:
            self._thumb_loader.cancel()
        self.pool.waitForDone(3000)
        super().closeEvent(e)


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    pal.setColor(QtGui.QPalette.Window, QtGui.QColor(40, 40, 42))
    pal.setColor(QtGui.QPalette.Base, QtGui.QColor(30, 30, 32))
    pal.setColor(QtGui.QPalette.Text, QtGui.QColor(220, 220, 220))
    pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor(220, 220, 220))
    pal.setColor(QtGui.QPalette.Button, QtGui.QColor(60, 60, 64))
    pal.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(230, 230, 230))
    pal.setColor(QtGui.QPalette.Highlight, QtGui.QColor(90, 130, 200))
    app.setPalette(pal)
    win = MainWindow(); win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

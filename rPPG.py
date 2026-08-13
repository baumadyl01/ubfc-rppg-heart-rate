"""
rPPG Heart Rate Monitor — Eulerian Video Magnification
Dataset: UBFC-rPPG  (vid.avi + ground_truth.txt)

Improvements over the previous version:
    - CHROM method for more robust rPPG signal extraction
    - Visible chroma amplification in face preview (stronger gain,
        separate color-channel boost in Lab space)
    - Overlapping FFT windows (Welch-like) for a more stable peak
    - Detrending + Hann window before FFT
    - BPM smoothing with adaptive SNR weighting
    - Support for both UBFC formats (ground_truth.txt / gtdump.xmp)

Dependencies:
  pip install opencv-python numpy scipy matplotlib Pillow

Author:
    Dylan Baumann (baumadyl)

Date:
    April 2026
"""

import tkinter as tk
from tkinter import filedialog
import threading
import queue
import time
import os
from collections import deque

import numpy as np
import cv2
import scipy.signal
from scipy.fft import fft, fftfreq
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ──────────────────────────────────────────────────────────────
#  Color palette
# ──────────────────────────────────────────────────────────────
C = {
    "bg":     "#080810",
    "panel":  "#0f0f1a",
    "card":   "#13131f",
    "border": "#2a2a40",
    "accent": "#ff2d55",
    "blue":   "#0a84ff",
    "green":  "#30d158",
    "yellow": "#ffd60a",
    "purple": "#bf5af2",
    "text":   "#f0f0f8",
    "muted":  "#a6a6c8",
    "subtle": "#38385a",
}

VIDEO_W       = 480
VIDEO_H       = 360
SQUARE_PREVIEW = 220

# ──────────────────────────────────────────────────────────────
#  Ground truth parser  (UBFC Dataset 1 + Dataset 2)
# ──────────────────────────────────────────────────────────────

def load_ground_truth(path: str) -> dict:
    """
    Reads UBFC-rPPG ground truth.
    Dataset 2 — ground_truth.txt (3 whitespace-separated rows):
        Row 0: PPG waveform
        Row 1: Heart rate in BPM
        Row 2: Timestamps in seconds
    Dataset 1 — gtdump.xmp (CSV, 4+ columns):
        Col. 0: time in ms  |  Col. 1: HR in BPM  |  Col. 3: PPG
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xmp":
        data = np.loadtxt(path, delimiter=",")
        if data.ndim != 2 or data.shape[1] < 4:
            raise ValueError("gtdump.xmp requires at least 4 columns.")
        return {
            "ppg":        data[:, 3].astype(np.float32),
            "hr":         data[:, 1].astype(np.float32),
            "timestamps": (data[:, 0] / 1000.0).astype(np.float32),
        }

    data = np.loadtxt(path)
    if data.ndim == 1 or data.shape[0] < 2:
        raise ValueError("ground_truth.txt requires at least 2 rows.")
    ts = data[2].astype(np.float32) if data.shape[0] >= 3 \
        else np.arange(len(data[0]), dtype=np.float32) / 30.0
    return {
        "ppg":        data[0].astype(np.float32),
        "hr":         data[1].astype(np.float32),
        "timestamps": ts,
    }

# ──────────────────────────────────────────────────────────────
#  DSP helper functions
# ──────────────────────────────────────────────────────────────

def _sos_bandpass(fps: float, low: float, high: float):
    nyq = fps / 2.0
    lo  = float(np.clip(low  / nyq, 1e-6, 0.98))
    hi  = float(np.clip(high / nyq, 1e-6, 0.98))
    if lo >= hi:
        hi = min(lo + 0.02, 0.98)
    return scipy.signal.butter(4, [lo, hi], btype="band", output="sos")


def _apply_sos(sos, x, axis=0):
    try:
        return scipy.signal.sosfiltfilt(sos, x, axis=axis)
    except ValueError:
        return scipy.signal.sosfilt(sos, x, axis=axis)


def chrom_rppg(roi_frames_rgb: np.ndarray) -> np.ndarray:
    """
    CHROM method (de Haan & Jeanne 2013).
    roi_frames_rgb: float32 (T, H, W, 3)  values 0..1
    Returns a normalized rPPG signal of length T.
    """
    # Spatial mean per frame → (T, 3)
    mean_c = roi_frames_rgb.mean(axis=(1, 2))  # (T, 3)

    # Avoid division by zero
    denom = mean_c.mean(axis=0, keepdims=True) + 1e-9

    # Normalized signal
    n = mean_c / denom  # (T, 3)
    r, g, b = n[:, 0], n[:, 1], n[:, 2]

    # CHROM projection
    xs = 3 * r - 2 * g          # Xs
    ys = 1.5 * r + g - 1.5 * b  # Ys

    # Standard-deviation scaling
    std_xs = xs.std() + 1e-9
    std_ys = ys.std() + 1e-9
    alpha  = std_xs / std_ys

    pulse = xs - alpha * ys
    return pulse.astype(np.float32)


def pos_rppg(roi_frames_rgb: np.ndarray) -> np.ndarray:
    """
    POS method (Wang et al. 2017) as fallback / blend.
    roi_frames_rgb: float32 (T, H, W, 3)
    """
    mean_c = roi_frames_rgb.mean(axis=(1, 2)) + 1e-9  # (T, 3)
    # Normalization
    n = mean_c / mean_c.mean(axis=0, keepdims=True)
    r, g, b = n[:, 0], n[:, 1], n[:, 2]
    s1 = g - b
    s2 = -2 * r + g + b
    std1 = s1.std() + 1e-9
    std2 = s2.std() + 1e-9
    pulse = s1 / std1 + (std1 / std2) * s2
    return pulse.astype(np.float32)


def estimate_hr_fft(
    signal: np.ndarray,
    fps: float,
    low_hz: float = 0.75,
    high_hz: float = 3.0,
    prev_peak_hz: float = None,
) -> tuple:
    """
    Robust FFT-based heart-rate estimation.
    Returns (bpm, freqs_pos, power_pos, peak_freq_hz).
    """
    n = len(signal)
    if n < 32:
        return 0.0, np.array([0.0]), np.array([0.0]), 0.0

    # Detrending + Hann window
    x = scipy.signal.detrend(signal, type="linear")
    x = x * np.hanning(n)

    freqs = fftfreq(n, d=1.0 / fps)
    power = np.abs(fft(x)) ** 2

    pos       = freqs >= 0
    freqs_pos = freqs[pos].copy()
    power_pos = power[pos].copy()

    mask   = (freqs_pos >= low_hz) & (freqs_pos <= high_hz)
    if not mask.any():
        return 0.0, freqs_pos, power_pos, 0.0

    f_b = freqs_pos[mask]
    p_b = power_pos[mask]

    # Peak search with continuity bonus
    peaks, _ = scipy.signal.find_peaks(p_b, distance=max(1, len(p_b)//20))
    if len(peaks) == 0:
        best = int(np.argmax(p_b))
    else:
        if prev_peak_hz and prev_peak_hz > 0:
            pmax = float(p_b[peaks].max()) + 1e-9
            scores = []
            for pi in peaks:
                pnorm = p_b[pi] / pmax
                cont  = np.exp(-((f_b[pi] - prev_peak_hz) / 0.30) ** 2)
                scores.append(0.65 * pnorm + 0.35 * cont)
            best = int(peaks[int(np.argmax(scores))])
        else:
            best = int(peaks[int(np.argmax(p_b[peaks]))])

    peak_f = float(f_b[best])

    # Half-frequency correction
    f2 = 2.0 * peak_f
    if f2 <= high_hz:
        i2 = int(np.argmin(np.abs(f_b - f2)))
        if p_b[i2] > 0.80 * p_b[best]:
            peak_f = float(f_b[i2])

    return peak_f * 60.0, freqs_pos, power_pos, peak_f

# ──────────────────────────────────────────────────────────────
#  Gaussian pyramid
# ──────────────────────────────────────────────────────────────

def gauss_pyramid_top(frame_f32: np.ndarray, levels: int = 3) -> np.ndarray:
    img = frame_f32
    for _ in range(levels):
        img = cv2.pyrDown(img)
    return img

# ──────────────────────────────────────────────────────────────
#  EVM color preview  (Eulerian Video Magnification Preview)
# ──────────────────────────────────────────────────────────────

class EVMColorPreview:
    """
    Pixel-level Eulerian Color Magnification in Lab color space.
    Amplifies the a/b channels (chroma) using temporal filtering,
    so blood-volume pulses become visible as color pulses.
    """
    def __init__(self, size: int = 220):
        self.size     = size
        self.lp_high  = None   # Low-pass filter for upper cutoff
        self.lp_low   = None   # Low-pass filter for lower cutoff
        self.out_prev = None   # Temporal smoothing of output
        self.band_ema = None   # Running scale for band normalization

    def reset(self):
        self.lp_high  = None
        self.lp_low   = None
        self.out_prev = None
        self.band_ema = None

    def process(
        self,
        face_rgb_uint8: np.ndarray,
        fps: float,
        low_hz: float,
        high_hz: float,
        amp: float,
    ) -> np.ndarray:
        """
        face_rgb_uint8: (H, W, 3) uint8 — cropped face
        Returns amplified RGB preview uint8 (size×size).
        """
        # Crop to square
        h, w = face_rgb_uint8.shape[:2]
        side  = min(h, w)
        oy, ox = (h - side) // 2, (w - side) // 2
        square = face_rgb_uint8[oy:oy+side, ox:ox+side]

        # Resize to target size
        resized = cv2.resize(square, (self.size, self.size),
                              interpolation=cv2.INTER_CUBIC)

        # Light Gaussian blur — reduces texture noise
        blurred = cv2.GaussianBlur(resized, (5, 5), sigmaX=1.5)

        # Use float-Lab correctly: RGB float [0..1] -> Lab with L=[0..100], a/b~[-127..127].
        rgb_f = blurred.astype(np.float32) / 255.0
        lab = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_norm = lab.copy()
        lab_norm[:, :, 0] = np.clip(lab_norm[:, :, 0] / 100.0, 0.0, 1.0)
        lab_norm[:, :, 1] = np.clip((lab_norm[:, :, 1] + 127.0) / 254.0, 0.0, 1.0)
        lab_norm[:, :, 2] = np.clip((lab_norm[:, :, 2] + 127.0) / 254.0, 0.0, 1.0)

        chroma = lab_norm[:, :, 1:3]   # a + b channels

        # Skin mask: apply amplification only on skin areas.
        ycrcb = cv2.cvtColor(blurred, cv2.COLOR_RGB2YCrCb)
        skin_mask = (
            (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173) &
            (ycrcb[:, :, 2] >= 77)  & (ycrcb[:, :, 2] <= 127)
        ).astype(np.float32)
        skin_mask = cv2.GaussianBlur(skin_mask, (0, 0), sigmaX=2.0)
        # Keep some effect even if skin mask is imperfect in difficult lighting.
        skin_mask = np.clip(0.00 + 1.00 * skin_mask, 0.0, 1.0)

        # Downsample chroma strongly: suppresses motion details and
        # keeps only slowly varying color components.
        chroma_small = cv2.resize(chroma, (32, 32), interpolation=cv2.INTER_AREA)

        # Temporal band-pass as difference of two IIR low-pass filters
        ah = float(np.exp(-2.0 * np.pi * high_hz / fps))
        al = float(np.exp(-2.0 * np.pi * low_hz  / fps))

        if self.lp_high is None or self.lp_high.shape != chroma_small.shape:
            self.lp_high = chroma_small.copy()
            self.lp_low  = chroma_small.copy()

        self.lp_high = ah * self.lp_high + (1.0 - ah) * chroma_small
        self.lp_low  = al * self.lp_low  + (1.0 - al) * chroma_small
        band_small = self.lp_high - self.lp_low  # Band-pass approx.

        # Normalize band amplitude over time so AMP scales perceptibly.
        bstd = float(np.std(band_small)) + 1e-6
        if self.band_ema is None:
            self.band_ema = bstd
        else:
            self.band_ema = 0.92 * self.band_ema + 0.08 * bstd
        band_small = band_small / max(self.band_ema, 1e-4)
        band_small = np.tanh(0.30 * band_small)

        # Global color pulse (against motion artifacts) + small local component.
        band_global = band_small.mean(axis=(0, 1), keepdims=True)
        band_small = 0.93 * band_global + 0.07 * band_small
        band = cv2.resize(band_small, (self.size, self.size), interpolation=cv2.INTER_CUBIC)

        # Amplification: chroma-only (a/b), L stays untouched
        gain = float(np.clip(1.2 + 0.03 * amp, 1.2, 20.0))
        lab_amp = lab_norm.copy()
        lab_amp[:, :, 1:3] = np.clip(chroma + (gain * band * skin_mask[:, :, None]), 0.0, 1.0)

        # Back to uint8 Lab and then RGB
        lab_out = lab_amp.copy()
        lab_out[:, :, 0] = lab_out[:, :, 0] * 100.0
        lab_out[:, :, 1] = lab_out[:, :, 1] * 254.0 - 127.0
        lab_out[:, :, 2] = lab_out[:, :, 2] * 254.0 - 127.0

        rgb_out = cv2.cvtColor(lab_out.astype(np.float32), cv2.COLOR_LAB2RGB)
        result = np.clip(rgb_out * 255.0, 0, 255).astype(np.uint8)

        # Gentle temporal smoothing of preview output
        res_f = result.astype(np.float32)
        if self.out_prev is None:
            self.out_prev = res_f
        else:
            self.out_prev = 0.92 * self.out_prev + 0.08 * res_f

        # Slight contrast boost
        out = cv2.convertScaleAbs(
            self.out_prev.astype(np.uint8), alpha=1.00, beta=0)
        return out

# ──────────────────────────────────────────────────────────────
#  Background video processor
# ──────────────────────────────────────────────────────────────

class VideoProcessor:
    WINDOW = 180   # Frames for FFT window (~6 s @ 30 fps)

    def __init__(self, video_path, frame_q, result_q, stop_evt,
                 low_hz=0.75, high_hz=3.0, amp=25, levels=3):
        self.video_path = video_path
        self.frame_q    = frame_q
        self.result_q   = result_q
        self.stop_evt   = stop_evt
        self.low_hz     = low_hz
        self.high_hz    = high_hz
        self.amp        = amp
        self.levels     = levels
        self.face_roi   = None
        self.prev_peak  = None
        self.evm_prev   = EVMColorPreview(SQUARE_PREVIEW)
        self.face_det   = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def run(self):
        cap   = cv2.VideoCapture(self.video_path)
        fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Buffers as ring deques for O(1) append/pop
        roi_buf   = deque(maxlen=self.WINDOW)  # float32 (H,W,3) ROI
        idx       = 0
        t_start   = time.time()

        sos = _sos_bandpass(fps, self.low_hz, self.high_hz)

        while not self.stop_evt.is_set():
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # ── Face detection (smoothed) ──────────────
            if self.face_roi is None or idx % 15 == 0:
                gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_det.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5,
                    minSize=(60, 60))
                if len(faces):
                    fx, fy, fw, fh = sorted(
                        faces, key=lambda r: r[2] * r[3])[-1]
                    H, W = rgb.shape[:2]
                    ny1 = int(np.clip(fy,      0, H-1))
                    ny2 = int(np.clip(fy + fh, 1, H))
                    nx1 = int(np.clip(fx,      0, W-1))
                    nx2 = int(np.clip(fx + fw, 1, W))
                    if self.face_roi is None:
                        self.face_roi = (ny1, ny2, nx1, nx2)
                    else:
                        # Exponential smoothing of ROI position
                        s = 0.15
                        oy1, oy2, ox1, ox2 = self.face_roi
                        sy1 = int((1-s)*oy1 + s*ny1)
                        sy2 = int((1-s)*oy2 + s*ny2)
                        sx1 = int((1-s)*ox1 + s*nx1)
                        sx2 = int((1-s)*ox2 + s*nx2)
                        if (sy2-sy1) > 10 and (sx2-sx1) > 10:
                            self.face_roi = (sy1, sy2, sx1, sx2)

            # ── EVM color preview ───────────────────────────
            square_preview = None
            disp = rgb.copy()
            if self.face_roi is not None:
                y1, y2, x1, x2 = self.face_roi
                cv2.rectangle(disp, (x1, y1), (x2, y2),
                               (255, 45, 85), 2)
                face_crop = rgb[y1:y2, x1:x2]
                if face_crop.size > 0:
                    square_preview = self.evm_prev.process(
                        face_crop, fps,
                        self.low_hz, self.high_hz, self.amp)
            else:
                self.evm_prev.reset()

            # Frame → GUI queue
            try:
                self.frame_q.put_nowait(
                    (disp, square_preview, idx, fps, total))
            except queue.Full:
                pass

            # ── Fill ROI buffer ─────────────────────────
            if self.face_roi is not None:
                y1, y2, x1, x2 = self.face_roi
                roi = rgb[y1:y2, x1:x2].astype(np.float32) / 255.0
                # Resize face to fixed size → stable array shape
                roi_small = cv2.resize(roi, (32, 32),
                                        interpolation=cv2.INTER_AREA)
                roi_buf.append(roi_small)
            else:
                # No face: full frame (small)
                small = cv2.resize(
                    rgb.astype(np.float32) / 255.0, (32, 32),
                    interpolation=cv2.INTER_AREA)
                roi_buf.append(small)

            # ── Compute rPPG every 10 frames ──────────────
            if len(roi_buf) >= self.WINDOW and idx % 10 == 0:
                arr = np.stack(roi_buf, axis=0)  # (T, 32, 32, 3)

                # Combine CHROM + POS (50/50)
                sig_chrom = chrom_rppg(arr)
                sig_pos   = pos_rppg(arr)

                # Band-pass filter both
                sig_chrom_f = _apply_sos(sos, sig_chrom)
                sig_pos_f   = _apply_sos(sos, sig_pos)

                def norm(x):
                    s = x.std()
                    return (x - x.mean()) / (s if s > 1e-9 else 1.0)

                # Blend: CHROM dominant (0.7), POS for stabilization
                sig = 0.70 * norm(sig_chrom_f) + 0.30 * norm(sig_pos_f)

                times = np.arange(len(sig)) / fps
                bpm, freqs, power, pf = estimate_hr_fft(
                    sig, fps, self.low_hz, self.high_hz,
                    prev_peak_hz=self.prev_peak)
                if pf > 0:
                    self.prev_peak = pf

                try:
                    self.result_q.put_nowait(
                        (bpm, sig.copy(), times.copy(),
                         freqs, power, pf, fps))
                except queue.Full:
                    pass

            # ── Real-time playback pacing ──────────────────
            target = t_start + (idx + 1) / fps
            sleep  = target - time.time()
            if sleep > 0:
                time.sleep(sleep)

            idx += 1

        cap.release()
        self.stop_evt.set()

# ──────────────────────────────────────────────────────────────
#  GUI
# ──────────────────────────────────────────────────────────────

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("rPPG · Eulerian Video Magnification · UBFC-rPPG")
        self.root.configure(bg=C["bg"])
        self.root.minsize(1200, 820)

        self.video_path     = None
        self.gt_data        = None
        self.stop_evt       = threading.Event()
        self.frame_q        = queue.Queue(maxsize=4)
        self.result_q       = queue.Queue(maxsize=4)
        self.processor      = None
        self.proc_thread    = None

        self.current_bpm    = 0.0
        self.current_fps    = 30.0
        self.current_time_s = 0.0
        self.current_gt_bpm = None
        self.bpm_history    = []
        self.gt_bpm_history = []
        self.bpm_smooth     = None
        self.bpm_recent     = deque(maxlen=9)
        self.bpm_zone       = "normal"
        self.start_enabled  = False
        self.stop_enabled   = False
        self.restart_enabled = False

        self._build_ui()
        self._poll()

    # ── UI layout ────────────────────────────────────────────

    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg=C["bg"], pady=12)
        hdr.pack(fill="x", padx=20)
        tk.Label(hdr, text="Remote Photoplethysmography (rPPG)",
             font=("Courier New", 21, "bold"),
                 fg=C["accent"], bg=C["bg"]).pack(side="left")
        tk.Label(hdr, text="Eulerian Video Magnification  ·  UBFC-rPPG",
               font=("Courier New", 12), fg=C["muted"],
             bg=C["bg"]).pack(side="left", padx=16)

        # Controls
        ctrl = tk.Frame(self.root, bg=C["card"],
                        highlightbackground=C["border"],
                        highlightthickness=1)
        ctrl.pack(fill="x", padx=20, pady=(0, 10))
        inner = tk.Frame(ctrl, bg=C["card"], padx=16, pady=12)
        inner.pack(fill="x")

        BK = dict(font=("Courier New", 11, "bold"),
              relief="raised", bd=2, padx=12, pady=8,
                  width=12,
              disabledforeground="#7d7d88")

        self.vid_lbl = tk.Label(inner, text="No video loaded",
                                font=("Courier New", 11),
                                fg=C["muted"], bg=C["card"],
                                width=40, anchor="w")
        self.vid_lbl.grid(row=0, column=0, sticky="w")

        tk.Button(inner, text="Load Video",
                  bg=C["blue"], fg="#0f1117",
                  activebackground="#2a95ff",
                  activeforeground="#0f1117",
                  command=self._load_video, **BK
                  ).grid(row=0, column=1, padx=(10, 4))
        self.start_btn = tk.Button(inner, text="⏵  Start",
                                   bg=C["green"], fg="#101814",
                                   activebackground="#4be56f",
                                   activeforeground="#101814",
                                   command=self._try_start, **BK)
        self.start_btn.grid(row=0, column=2, padx=4)
        self.stop_btn = tk.Button(inner, text="⏹  Stop",
                                  bg=C["accent"], fg="#1a1014",
                                  activebackground="#ff4b73",
                                  activeforeground="#1a1014",
                                  command=self._try_stop, **BK)
        self.stop_btn.grid(row=0, column=3, padx=4)
        self.restart_btn = tk.Button(inner, text="Restart",
                         bg=C["yellow"], fg="#211b0f",
                         activebackground="#ffd867",
                         activeforeground="#211b0f",
                         command=self._try_restart, **BK)
        self.restart_btn.grid(row=0, column=4, padx=4)

        self._set_start_enabled(False)
        self._set_stop_enabled(False)
        self._set_restart_enabled(False)

        # Parameter spinboxes
        pf = tk.Frame(inner, bg=C["card"])
        pf.grid(row=0, column=5, rowspan=2, padx=(20, 0))

        def spin(parent, label, frm, to, dflt, step):
            f = tk.Frame(parent, bg=C["card"])
            f.pack(side="left", padx=6)
            tk.Label(f, text=label, font=("Courier New", 9),
                     fg=C["muted"], bg=C["card"]).pack()
            v = tk.DoubleVar(value=dflt)
            tk.Spinbox(f, from_=frm, to=to, increment=step,
                       textvariable=v, width=6,
                       font=("Courier New", 11),
                       bg=C["subtle"], fg=C["text"],
                       buttonbackground=C["subtle"],
                       relief="flat", bd=0,
                       highlightthickness=1,
                       highlightbackground=C["border"]).pack()
            return v

        self.amp_var  = spin(pf, "AMP",     5,   100, 25,  5)
        self.low_var  = spin(pf, "LOW Hz",  0.5, 1.5, 0.75, 0.05)
        self.high_var = spin(pf, "HIGH Hz", 1.5, 4.0, 3.0,  0.05)

        # ── Main area ──────────────────────────────────
        main = tk.Frame(self.root, bg=C["bg"])
        main.pack(fill="both", expand=True, padx=20, pady=(0, 14))

        # Left column
        left = tk.Frame(main, bg=C["bg"])
        left.pack(side="left", fill="y")

        # Video canvas
        self.vid_canvas = tk.Canvas(
            left, width=VIDEO_W, height=VIDEO_H,
            bg=C["panel"],
            highlightbackground=C["border"],
            highlightthickness=2)
        self.vid_canvas.pack()
        self.vid_canvas.create_text(
            VIDEO_W//2, VIDEO_H//2,
            text="Load a video and press Start",
            font=("Courier New", 13), fill=C["muted"])

        # EVM preview label
        lbl_frame = tk.Frame(left, bg=C["bg"])
        lbl_frame.pack(fill="x", pady=(8, 2))
        tk.Label(lbl_frame,
                 text="EVM Chroma-Preview",
                 font=("Courier New", 10, "bold"),
                 fg=C["purple"], bg=C["bg"]).pack(side="left")

        # EVM preview canvas
        self.sq_canvas = tk.Canvas(
            left, width=SQUARE_PREVIEW, height=SQUARE_PREVIEW,
            bg=C["panel"],
            highlightbackground=C["border"],
            highlightthickness=2)
        self.sq_canvas.pack()
        self.sq_canvas.create_text(
            SQUARE_PREVIEW//2, SQUARE_PREVIEW//2,
            text="Waiting for face ...",
            font=("Courier New", 11), fill=C["muted"],
            justify="center")

        # BPM cards
        bcard = tk.Frame(left, bg=C["card"],
                         highlightbackground=C["border"],
                         highlightthickness=1,
                         pady=10, padx=10)
        bcard.pack(fill="x", pady=(10, 0))

        def bpm_col(parent, label, color):
            col = tk.Frame(parent, bg=C["card"])
            col.pack(side="left", padx=10)
            tk.Label(col, text=label,
                     font=("Courier New", 9, "bold"),
                     fg=C["muted"], bg=C["card"]).pack()
            v = tk.StringVar(value=" --.-")
            l = tk.Label(col, textvariable=v,
                         font=("Courier New", 38, "bold"),
                          fg=color, bg=C["card"],
                          width=6, anchor="e")
            l.pack()
            tk.Label(col, text="BPM",
                     font=("Courier New", 9),
                     fg=C["muted"], bg=C["card"]).pack()
            return v, l

        self.bpm_var,    self.bpm_lbl    = bpm_col(bcard, "EVM rPPG",    C["accent"])
        self.gt_bpm_var, self.gt_bpm_lbl = bpm_col(bcard, "GROUND TRUTH",C["purple"])
        self.diff_var,   self.diff_lbl   = bpm_col(bcard, "DIFF",        C["blue"])
        self.mae_var,    self.mae_lbl    = bpm_col(bcard, "MAE",         C["yellow"])

        self.status_var = tk.StringVar(value="Ready.")
        tk.Label(left, textvariable=self.status_var,
                 font=("Courier New", 11), fg=C["muted"],
                 bg=C["bg"], anchor="w").pack(fill="x", pady=(8, 0))

        # Right column — plots
        right = tk.Frame(main, bg=C["bg"])
        right.pack(side="left", fill="both",
                    expand=True, padx=(14, 0))

        self.fig = Figure(figsize=(6.5, 6.8), dpi=96,
                          facecolor=C["bg"])
        self.fig.subplots_adjust(left=0.09, right=0.97,
                                  top=0.95, bottom=0.08,
                                  hspace=0.65)
        self.ax_sig  = self.fig.add_subplot(3, 1, 1)
        self.ax_fft  = self.fig.add_subplot(3, 1, 2)
        self.ax_hist = self.fig.add_subplot(3, 1, 3)
        self._style_axes()

        self.mpl_canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.mpl_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _style_axes(self):
        titles = [
            "rPPG Signal",
            "Frequency Spectrum  (FFT)",
            "Heart Rate History",
        ]
        xlabels = ["Time (s)", "Frequency (Hz)", "Time (s)"]
        for ax, t, xl in zip(
                (self.ax_sig, self.ax_fft, self.ax_hist),
                titles, xlabels):
            ax.set_facecolor(C["panel"])
            ax.tick_params(colors=C["muted"], labelsize=10)
            for sp in ax.spines.values():
                sp.set_color(C["border"])
                sp.set_linewidth(0.7)
            ax.grid(color=C["border"], alpha=0.35, linewidth=0.6)
            ax.set_title(t, color=C["text"], fontsize=11,
                          fontfamily="Courier New", pad=3)
            ax.set_xlabel(xl, color=C["muted"], fontsize=10)
        self.ax_hist.set_ylabel("BPM", color=C["muted"], fontsize=10)

    # ── File loading ─────────────────────────────────────────

    def _set_start_enabled(self, enabled: bool):
        self.start_enabled = enabled
        if enabled:
            self.start_btn.config(bg=C["green"], fg="#101814")
        else:
            self.start_btn.config(bg="#29362f", fg="#4b4b54")

    def _set_stop_enabled(self, enabled: bool):
        self.stop_enabled = enabled
        if enabled:
            self.stop_btn.config(bg=C["accent"], fg="#1a1014")
        else:
            self.stop_btn.config(bg="#3a2a32", fg="#4b4b54")

    def _set_restart_enabled(self, enabled: bool):
        self.restart_enabled = enabled
        if enabled:
            self.restart_btn.config(bg=C["yellow"], fg="#211b0f")
        else:
            self.restart_btn.config(bg="#3a3524", fg="#4b4b54")

    def _try_start(self):
        if self.start_enabled:
            self._start()

    def _try_stop(self):
        if self.stop_enabled:
            self._stop()

    def _try_restart(self):
        if self.restart_enabled:
            self._restart()

    def _load_video(self):
        path = filedialog.askopenfilename(
            title="Select UBFC-rPPG video (vid.avi)",
            filetypes=[("Video", "*.avi *.mp4 *.mov *.mkv"),
                       ("All", "*.*")])
        if not path:
            return
        self.video_path = path

        # Show a short contextual path: <grandparent>/<parent>/<file>
        parts = os.path.normpath(path).split(os.sep)
        if len(parts) >= 3:
            display_name = "/".join(parts[-3:])
        else:
            display_name = os.path.basename(path)

        self.vid_lbl.config(text=display_name, fg=C["text"])
        self._set_start_enabled(True)
        self._set_stop_enabled(False)
        self._set_restart_enabled(True)
        self.status_var.set(f"Loaded: {os.path.basename(path)}")

        # Always load ground truth from the same folder as the video.
        self.gt_data = None
        self.current_gt_bpm = None
        self.gt_bpm_history.clear()

        folder = os.path.dirname(path)
        loaded = False
        for fn in ("ground_truth.txt", "gtdump.xmp"):
            p = os.path.join(folder, fn)
            if os.path.isfile(p):
                self._load_gt(p)
                loaded = True
                break

        if not loaded:
            self.status_var.set("Ground truth not found in video folder")

    def _load_gt(self, path=None):
        if not path:
            return
        try:
            self.gt_data = load_ground_truth(path)
            self.status_var.set("Ground truth loaded")
        except Exception as e:
            self.status_var.set(f"GT error: {e}")

    # ── Start / Stop ────────────────────────────────────────

    def _start(self):
        if not self.video_path:
            return
        self._stop()
        time.sleep(0.12)

        self.stop_evt.clear()
        self.bpm_history.clear()
        self.gt_bpm_history.clear()
        self.current_time_s = 0.0
        self.current_gt_bpm = None
        self.bpm_smooth     = None
        self.bpm_recent.clear()
        self.bpm_zone       = "normal"

        for v in (self.bpm_var, self.gt_bpm_var,
                  self.diff_var, self.mae_var):
            v.set("  ...")

        self.processor = VideoProcessor(
            self.video_path,
            self.frame_q, self.result_q, self.stop_evt,
            low_hz=float(self.low_var.get()),
            high_hz=float(self.high_var.get()),
            amp=int(self.amp_var.get()),
        )
        self.proc_thread = threading.Thread(
            target=self.processor.run, daemon=True)
        self.proc_thread.start()

        self._set_start_enabled(False)
        self._set_stop_enabled(True)
        self._set_restart_enabled(True)
        self.status_var.set("Running ...")

    def _stop(self):
        self.stop_evt.set()
        self._set_start_enabled(True)
        self._set_stop_enabled(False)
        self._set_restart_enabled(bool(self.video_path))
        self.status_var.set("Stopped.")

    def _restart(self):
        if not self.video_path:
            return
        self._start()

    # ── BPM smoothing ────────────────────────────────────────

    def _smooth_bpm(self, bpm, freqs, power, pf):
        if not np.isfinite(bpm) or bpm <= 0:
            return self.current_bpm

        self.bpm_recent.append(float(bpm))
        med = float(np.median(np.array(self.bpm_recent, dtype=np.float32)))

        # SNR in the HR band
        low_hz  = float(self.low_var.get())
        high_hz = float(self.high_var.get())
        band_m  = (freqs >= low_hz) & (freqs <= high_hz)
        snr     = 1.0
        if pf > 0 and band_m.any():
            pi  = int(np.argmin(np.abs(freqs - pf)))
            snr = float(power[pi]) / (float(power[band_m].mean()) + 1e-9)

        alpha    = 0.35 if snr >= 4 else 0.22 if snr >= 2.5 else 0.12
        max_step = 4.0  if snr >= 4 else 2.5  if snr >= 2.5 else 1.5

        if self.bpm_smooth is None:
            self.bpm_smooth = med
        else:
            target = (1 - alpha) * self.bpm_smooth + alpha * med
            delta  = float(np.clip(target - self.bpm_smooth,
                                   -max_step, max_step))
            self.bpm_smooth += delta

        return float(self.bpm_smooth)

    # ── Poll loop ────────────────────────────────────────

    def _poll(self):
        # Video frame
        try:
            frame_rgb, sq_rgb, fidx, fps, total = \
                self.frame_q.get_nowait()
            self.current_fps    = fps
            self.current_time_s = fidx / fps
            self._show_frame(frame_rgb, sq_rgb)

            pct = fidx / max(total, 1) * 100
            self.status_var.set(
                f"Frame {fidx}/{total}  ({pct:.0f} %)  "
                f"fps={fps:.0f}")

            if self.gt_data is not None:
                t  = fidx / fps
                ts = self.gt_data["timestamps"]
                ig = int(np.clip(np.searchsorted(ts, t), 0, len(ts)-1))
                gt_b = float(self.gt_data["hr"][ig])
                self.current_gt_bpm = gt_b
                self.gt_bpm_var.set(f"{gt_b:6.1f}")
                self.gt_bpm_history.append((t, gt_b))
        except queue.Empty:
            pass

        # rPPG result
        try:
            bpm, sig, times, freqs, power, pf, fps = \
                self.result_q.get_nowait()
            bpm_d = self._smooth_bpm(bpm, freqs, power, pf)
            self.current_bpm = bpm_d
            self.bpm_var.set(f"{bpm_d:6.1f}")

            # Color zone with hysteresis
            if self.bpm_zone == "normal":
                if bpm_d > 103: self.bpm_zone = "high"
                elif bpm_d < 43: self.bpm_zone = "low"
            elif self.bpm_zone == "high":
                if bpm_d < 97: self.bpm_zone = "normal"
            elif self.bpm_zone == "low":
                if bpm_d > 47: self.bpm_zone = "normal"

            col_map = {"normal": C["green"],
                       "high":   C["yellow"],
                       "low":    C["accent"]}
            self.bpm_lbl.config(fg=col_map[self.bpm_zone])

            t_now = self.current_time_s
            self.bpm_history.append((t_now, bpm_d))

            # DIFF + MAE
            if self.current_gt_bpm is not None:
                diff = bpm_d - self.current_gt_bpm
                self.diff_var.set(f"{diff:+6.1f}")
                ad = abs(diff)
                self.diff_lbl.config(
                    fg=C["green"] if ad < 3
                    else C["yellow"] if ad < 7
                    else C["accent"])

            if self.gt_bpm_history and len(self.bpm_history) >= 2:
                gt_arr = np.array(self.gt_bpm_history)
                errs   = [abs(be - gt_arr[
                    int(np.argmin(np.abs(gt_arr[:, 0] - te))), 1])
                    for te, be in self.bpm_history]
                mae = float(np.mean(errs))
                self.mae_var.set(f"{mae:6.1f}")
                self.mae_lbl.config(
                    fg=C["green"] if mae < 5
                    else C["yellow"] if mae < 10
                    else C["accent"])

            self._update_plots(sig, times, freqs, power, pf)
        except queue.Empty:
            pass

        # Video end
        if (self.stop_evt.is_set()
                and self.proc_thread
                and not self.proc_thread.is_alive()):
            self._set_start_enabled(True)
            self._set_stop_enabled(False)
            self._set_restart_enabled(bool(self.video_path))
            self.status_var.set(
                f"Finished   HR: {self.current_bpm:.1f} BPM")

        self.root.after(30, self._poll)

    # ── Render frame ───────────────────────────────────────

    def _show_frame(self, frame_rgb, sq_rgb=None):
        h, w  = frame_rgb.shape[:2]
        scale = min(VIDEO_W / w, VIDEO_H / h)
        nw, nh = int(w * scale), int(h * scale)
        disp   = cv2.resize(frame_rgb, (nw, nh))

        if self.current_bpm > 0:
            cv2.putText(disp, f"{self.current_bpm:.0f} BPM",
                        (10, 34), cv2.FONT_HERSHEY_SIMPLEX,
                        1.05, (255, 45, 85), 2, cv2.LINE_AA)

        self._tk_img = ImageTk.PhotoImage(Image.fromarray(disp))
        self.vid_canvas.delete("all")
        ox = (VIDEO_W - nw) // 2
        oy = (VIDEO_H - nh) // 2
        self.vid_canvas.create_image(ox, oy, anchor="nw",
                                      image=self._tk_img)

        self.sq_canvas.delete("all")
        if sq_rgb is not None and sq_rgb.size > 0:
            self._tk_sq = ImageTk.PhotoImage(Image.fromarray(sq_rgb))
            self.sq_canvas.create_image(0, 0, anchor="nw",
                                         image=self._tk_sq)
        else:
            self.sq_canvas.create_text(
                SQUARE_PREVIEW//2, SQUARE_PREVIEW//2,
                text="Waiting for face ...",
                font=("Courier New", 9), fill=C["muted"],
                justify="center")

    # ── Update plots ──────────────────────────────────

    def _update_plots(self, sig, times, freqs, power, pf):
        low_hz  = float(self.low_var.get())
        high_hz = float(self.high_var.get())

        self.ax_sig.cla()
        self.ax_fft.cla()
        self.ax_hist.cla()
        self._style_axes()

        # Signal
        sn = sig / (sig.std() or 1.0)
        if len(times) > 1:
            self.ax_sig.plot(times, sn, color=C["green"], lw=1.2,
                             label="Normalized rPPG")
            self.ax_sig.set_xlim(times[0], times[-1])
            self.ax_sig.legend(fontsize=9, facecolor=C["subtle"],
                               edgecolor=C["subtle"],
                               labelcolor=C["text"])

        # FFT
        mask = (freqs >= low_hz) & (freqs <= high_hz)
        self.ax_fft.fill_between(freqs, power, where=mask,
                                  color=C["blue"], alpha=0.3,
                                  label="HR Band")
        self.ax_fft.plot(freqs, power,
                          color=C["text"], lw=0.95)
        if pf > 0:
            self.ax_fft.axvline(pf, color=C["accent"],
                                 lw=1.4, ls="--")
            pi = int(np.argmin(np.abs(freqs - pf)))
            self.ax_fft.annotate(
                f"{pf:.3f} Hz\n{pf*60:.1f} BPM",
                xy=(pf, power[pi]),
                xytext=(pf + 0.09, power[pi] * 0.78),
                color=C["accent"], fontsize=9,
                fontfamily="Courier New",
                arrowprops=dict(arrowstyle="->",
                                color=C["accent"], lw=0.9))
        self.ax_fft.legend(fontsize=9, facecolor=C["subtle"],
                           edgecolor=C["subtle"],
                           labelcolor=C["text"])

        # BPM history
        if self.bpm_history:
            arr = np.array(self.bpm_history)
            self.ax_hist.plot(arr[:, 0], arr[:, 1],
                               color=C["accent"], lw=1.5,
                               label="EVM BPM")
        if self.gt_bpm_history:
            gt   = np.array(self.gt_bpm_history)
            step = max(1, len(gt) // 600)
            self.ax_hist.plot(gt[::step, 0], gt[::step, 1],
                               color=C["purple"], lw=1.2,
                               alpha=0.85, label="Ground Truth")
        self.ax_hist.set_ylim(30, 180)
        self.ax_hist.legend(fontsize=9, facecolor=C["subtle"],
                             edgecolor=C["subtle"],
                             labelcolor=C["text"])

        self.mpl_canvas.draw_idle()


# ──────────────────────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────────────────────

def main():
    try:
        from PIL import Image  # noqa — test import
    except ImportError:
        print("ERROR: Pillow is missing. Please install: pip install Pillow")
        return

    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
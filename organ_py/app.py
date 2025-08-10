from __future__ import annotations
import sys
import threading as th
import time as tm
from dataclasses import dataclass as dc
from pathlib import Path as P
from typing import Dict as D
import numpy as np
import sounddevice as sd
import yaml
from PySide6 import QtCore as QC, QtGui as QG, QtWidgets as QW

ASSETS = P(__file__).parent / "assets"
MAP = ASSETS / "default.map.yml"

@dc
class Cfg:
    instrument: str
    octave: int
    sustain: bool
    layout: D[str, str]

N = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

def n2m(n: str, o: int) -> int:
    n = n.upper()
    if n not in N:
        return 60
    i = N.index(n)
    return (o + 1) * 12 + i

def m2f(m: int) -> float:
    return 440.0 * (2 ** ((m - 69) / 12))

@dc
class Voice:
    midi: int
    age: float
    dur: float
    releasing: bool = False
    rel_age: float = 0.0
    rel_dur: float = 0.08

@dc
class PercVoice:
    kind: str  # 'kick' | 'snare' | 'hat'
    age: float
    dur: float
    gain: float = 1.0


@dc
class BeatPattern:
    name: str
    steps: int
    beats_per_bar: int
    row: str  # sequence of 'D', 'T', or '-' for Dum/Tak/rest


class Syn:
    def __init__(self, sr: int | None = None):
        if sr is None:
            try:
                self.sr = int(sd.query_devices(None, 'output')["default_samplerate"])  # type: ignore[index]
            except Exception:
                self.sr = 48000
        else:
            self.sr = sr
        self.lk = th.Lock()
        self.voices: list[Voice] = []
        self.g = 0.16
        self.wf = "organ_add"
        # Rhythm state
        self.perc_voices: list[PercVoice] = []
        self.bpm: float = 96.0
        self.beat_enabled: bool = False
        # Sharqi rhythms with Dum/Tak rows. Steps derived from row length.
        def bp(name: str, row: str, beats_per_bar: int = 4) -> BeatPattern:
            return BeatPattern(name=name, steps=len(row), beats_per_bar=beats_per_bar, row=row)
        self.patterns: list[BeatPattern] = [
            # 8-step grids for clearer distinction
            bp("Maqsoum", "D-T-D-T-D-T-", 4),  # D T - T D - T -
            bp("Baladi",  "DD-T-D-T-",   4),  # D D - T - D - T -
            bp("Saidi",   "D-T-DD-T-",   4),  # D - T - D D - T -
            # 6-step Malfuf (2/4 feel with three subdivisions per beat)
            bp("Malfuf",  "D-T-T-",      2),  # D - T - T -
        ]
        self.pattern: BeatPattern = self.patterns[0]
        self._step_idx: int = 0
        self._time_into_step: float = 0.0
        self.err: Exception | None = None
        try:
            self.st = sd.OutputStream(
                channels=1,
                samplerate=self.sr,
                dtype="float32",
                callback=self._cb,
                blocksize=0,
                latency="low",
            )
            self.st.start()
        except Exception as e:
            self.st = None
            self.err = e

    def _w(self, f: float, t_abs: np.ndarray) -> np.ndarray:
        """Generate waveform at absolute time from note-on.

        t_abs is absolute time since the note started, not per-chunk time.
        This avoids clicks and enables proper envelopes.
        """
        if self.wf == "saw":
            # PolyBLEP-less naive saw
            return 2.0 * (t_abs * f - np.floor(0.5 + t_abs * f))
        if self.wf == "sine":
            return np.sin(2 * np.pi * f * t_abs)
        if self.wf == "square":
            return np.sign(np.sin(2 * np.pi * f * t_abs))
        if self.wf == "piano":
            # Simple additive piano-ish model with exponential decay and quick attack
            attack_s = 0.004
            aenv = np.clip(t_abs / attack_s, 0.0, 1.0)
            # Base plus a few harmonics with progressively faster decay
            w1 = np.sin(2 * np.pi * f * t_abs) * np.exp(-t_abs / 1.2)
            w2 = 0.45 * np.sin(2 * np.pi * (2 * f) * t_abs) * np.exp(-t_abs / 0.7)
            w3 = 0.30 * np.sin(2 * np.pi * (3 * f) * t_abs) * np.exp(-t_abs / 0.45)
            w4 = 0.20 * np.sin(2 * np.pi * (4 * f) * t_abs) * np.exp(-t_abs / 0.30)
            return (w1 + w2 + w3 + w4) * aenv
        if self.wf == "organ_add":
            # Organ-like tone using additive pure sines (flute/pipe style), short sustain
            attack_s = 0.006
            aenv = np.clip(t_abs / attack_s, 0.0, 1.0)
            # fundamental, octave, fifth above octave (3*f), two octaves
            w1 = 0.55 * np.sin(2 * np.pi * f * t_abs) * np.exp(-t_abs / 0.60)
            w2 = 0.30 * np.sin(2 * np.pi * (2 * f) * t_abs) * np.exp(-t_abs / 0.50)
            w3 = 0.20 * np.sin(2 * np.pi * (3 * f) * t_abs) * np.exp(-t_abs / 0.40)
            w4 = 0.12 * np.sin(2 * np.pi * (4 * f) * t_abs) * np.exp(-t_abs / 0.35)
            wave = (w1 + w2 + w3 + w4) * aenv
            return wave
        # Fallback
        return np.sin(2 * np.pi * f * t_abs)

    def _cb(self, outdata, frames, time_info, status):
        dt = (np.arange(frames) / self.sr).astype(np.float32)
        buf = np.zeros(frames, dtype=np.float32)
        with self.lk:
            current = list(self.voices)
            perc_current = list(self.perc_voices)
            beat_enabled = self.beat_enabled
            pattern = self.pattern
            bpm = self.bpm
            step_idx = self._step_idx
            time_into_step = self._time_into_step
        for v in current:
            f = m2f(v.midi)
            t_abs = v.age + dt
            amp = self._w(f, t_abs)
            # Apply release ramp if releasing
            if v.releasing and v.rel_dur > 0.0:
                r = np.clip(1.0 - (v.rel_age / v.rel_dur), 0.0, 1.0)
                amp = amp * r
            buf += amp
        if len(current) > 0:
            buf *= self.g / max(1, len(current))
        # Mix percussive voices
        if perc_current:
            pbuf = np.zeros(frames, dtype=np.float32)
            for pv in perc_current:
                t = pv.age + dt
                if pv.kind == 'dum':
                    # Dum: ~110 Hz fundamental with 220/330 Hz harmonics and slight noise
                    base = 110.0
                    tone = np.sin(2 * np.pi * base * t)
                    tone += 0.5 * np.sin(2 * np.pi * (220.0) * t)
                    tone += 0.5 * np.sin(2 * np.pi * (330.0) * t)
                    noise = 0.02 * np.random.randn(frames).astype(np.float32)
                    env = np.exp(-6.0 * t)
                    pbuf += (tone + noise) * env * (0.9 * pv.gain)
                elif pv.kind == 'tak':
                    # Tak: ~800 Hz with 1600 Hz harmonic and a bit more noise
                    base = 800.0
                    tone = np.sin(2 * np.pi * base * t)
                    tone += 0.5 * np.sin(2 * np.pi * (1600.0) * t)
                    noise = 0.05 * np.random.randn(frames).astype(np.float32)
                    env = np.exp(-12.0 * t)
                    pbuf += (tone + noise) * env * (0.7 * pv.gain)
            # Safe mix
            buf = buf + pbuf
        outdata[:, 0] = buf
        # Advance ages, cull, and advance beat schedule regardless of active voices
        inc = frames / float(self.sr)
        with self.lk:
            # Instrument voices
            next_list: list[Voice] = []
            for v in self.voices:
                v.age += inc
                if v.releasing:
                    v.rel_age += inc
                if v.age < v.dur:
                    # Keep until release completes
                    if not v.releasing or (v.releasing and v.rel_age < v.rel_dur):
                        next_list.append(v)
            self.voices = next_list
            # Percussion voices
            next_perc: list[PercVoice] = []
            for pv in self.perc_voices:
                pv.age += inc
                if pv.age < pv.dur:
                    next_perc.append(pv)
            self.perc_voices = next_perc
            # Advance beat scheduler
            if beat_enabled:
                bar_dur = pattern.beats_per_bar * (60.0 / max(30.0, bpm))
                step_dur = bar_dur / pattern.steps
                time_into_step += inc
                while time_into_step >= step_dur:
                    time_into_step -= step_dur
                    step_idx = (step_idx + 1) % pattern.steps
                    ch = pattern.row[step_idx]
                    # Accents: stronger on the first subdivision of each beat
                    # Determine accent by step position
                    accent = 1.0
                    if step_idx % max(1, pattern.steps // pattern.beats_per_bar) == 0:
                        accent = 1.25
                    if ch == 'D':
                        self.perc_voices.append(PercVoice('dum', 0.0, 0.25, gain=accent))
                    elif ch == 'T':
                        self.perc_voices.append(PercVoice('tak', 0.0, 0.15, gain=0.9 * accent))
                self._step_idx = step_idx
                self._time_into_step = time_into_step

    def play(self, m: int, s: float = 0.35):
        if self.st is None:
            return
        with self.lk:
            self.voices.append(Voice(midi=m, age=0.0, dur=max(0.05, float(s))))

    def note_on(self, m: int) -> None:
        if self.st is None:
            return
        with self.lk:
            # Long natural decay; release will end sooner
            self.voices.append(Voice(midi=m, age=0.0, dur=30.0))

    def note_off(self, m: int) -> None:
        with self.lk:
            for v in self.voices:
                if v.midi == m and not v.releasing:
                    v.releasing = True
                    v.rel_age = 0.0

    # Rhythm controls
    def set_bpm(self, bpm: float) -> None:
        with self.lk:
            self.bpm = max(30.0, min(220.0, float(bpm)))

    def set_pattern_index(self, idx: int) -> None:
        with self.lk:
            if 0 <= idx < len(self.patterns):
                self.pattern = self.patterns[idx]
                self._step_idx = 0
                self._time_into_step = 0.0

    def start_beat(self) -> None:
        with self.lk:
            self.beat_enabled = True
            # Don't reset to allow continuous clock; only reset if previously stopped
            if self._step_idx < 0:
                self._step_idx = -1  # will increment to 0 on first tick
            # keep time_into_step so it feels like it's always on

    def stop_beat(self) -> None:
        with self.lk:
            self.beat_enabled = False
            self.perc_voices.clear()
            # Keep clock position so resuming continues seamlessly

class Win(QW.QMainWindow):
    def __init__(self, syn: Syn, cfg: Cfg):
        super().__init__()
        self.syn = syn
        self.cfg = cfg
        self.setWindowTitle("organ_py")
        self.resize(800, 400)
        self.setFocusPolicy(QC.Qt.StrongFocus)
        c = QW.QWidget(); self.setCentralWidget(c)
        l = QW.QVBoxLayout(c)
        self.lbl = QW.QLabel("Press A S D F (focus window)"); self.lbl.setAlignment(QC.Qt.AlignCenter); l.addWidget(self.lbl)
        self.sta = QW.QLabel(""); self.sta.setAlignment(QC.Qt.AlignCenter); l.addWidget(self.sta)
        # Octave pager controls
        ctr = QW.QHBoxLayout(); l.addLayout(ctr)
        self.btn_prev = QW.QPushButton("◀ Octave")
        self.btn_next = QW.QPushButton("Octave ▶")
        self.btn_prev.clicked.connect(lambda: self._shift_octave(-1))
        self.btn_next.clicked.connect(lambda: self._shift_octave(+1))
        ctr.addStretch(1); ctr.addWidget(self.btn_prev); ctr.addSpacing(8); ctr.addWidget(self.btn_next); ctr.addStretch(1)

        # Rhythm controls
        rrow = QW.QHBoxLayout(); l.addLayout(rrow)
        self.beat_toggle = QW.QPushButton("Start Beat")
        self.beat_toggle.setCheckable(True)
        self.beat_toggle.toggled.connect(self._toggle_beat)
        self.pat_combo = QW.QComboBox()
        for p in self.syn.patterns:
            self.pat_combo.addItem(p.name)
        self.pat_combo.currentIndexChanged.connect(self._change_pattern)
        self.bpm_spin = QW.QSpinBox(); self.bpm_spin.setRange(30, 220); self.bpm_spin.setValue(int(self.syn.bpm))
        self.bpm_spin.valueChanged.connect(lambda v: self.syn.set_bpm(float(v)))
        rrow.addWidget(QW.QLabel("Pattern:"))
        rrow.addWidget(self.pat_combo)
        rrow.addSpacing(12)
        rrow.addWidget(QW.QLabel("BPM:"))
        rrow.addWidget(self.bpm_spin)
        rrow.addSpacing(12)
        rrow.addWidget(self.beat_toggle)
        self.piano = PianoWidget(on_note=self._on_note, on_note_off=self._on_note_off)
        l.addWidget(self.piano, 1)
        l.addWidget(QW.QLabel("R reload, Up/Down = octave pager"))
        self._u()

    def _u(self):
        self.sta.setText(f"Inst: {self.cfg.instrument} | Oct: {self.cfg.octave}")
        # Update mapping for labels on the piano
        self.piano.set_mapping(self._note_to_key_label())

    def keyPressEvent(self, e: QG.QKeyEvent):
        if e.isAutoRepeat():
            return
        k = e.key()
        c = self._k(k)
        if c in self.cfg.layout:
            n = self.cfg.layout[c]
            m = n2m(n, self.cfg.octave)
            self.syn.note_on(m)
            self.lbl.setText(f"Played {n}{self.cfg.octave} ({m})")
            self.piano.flash(n)
        elif k == QC.Qt.Key_R:
            self._r()
        elif k == QC.Qt.Key_Up:
            self.cfg.octave += 1; self._u()
        elif k == QC.Qt.Key_Down:
            self.cfg.octave -= 1; self._u()
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e: QG.QKeyEvent):
        if e.isAutoRepeat():
            return
        k = e.key()
        c = self._k(k)
        if c in self.cfg.layout:
            n = self.cfg.layout[c]
            m = n2m(n, self.cfg.octave)
            self.syn.note_off(m)
        else:
            super().keyReleaseEvent(e)

    def _shift_octave(self, delta: int) -> None:
        self.cfg.octave += int(delta)
        self._u()

    def _toggle_beat(self, enabled: bool) -> None:
        if enabled:
            self.syn.start_beat()
            self.beat_toggle.setText("Stop Beat")
        else:
            self.syn.stop_beat()
            self.beat_toggle.setText("Start Beat")

    def _change_pattern(self, idx: int) -> None:
        self.syn.set_pattern_index(int(idx))

    def _r(self):
        try:
            self.cfg = load(MAP); self._u(); self.lbl.setText("Reloaded")
        except Exception as ex:
            self.lbl.setText(f"Reload failed: {ex}")

    @staticmethod
    def _k(k: int) -> str:
        m = {
            QC.Qt.Key_A: "KeyA",
            QC.Qt.Key_S: "KeyS",
            QC.Qt.Key_D: "KeyD",
            QC.Qt.Key_F: "KeyF",
            QC.Qt.Key_W: "KeyW",
            QC.Qt.Key_E: "KeyE",
            QC.Qt.Key_T: "KeyT",
            QC.Qt.Key_Y: "KeyY",
            QC.Qt.Key_U: "KeyU",
            QC.Qt.Key_G: "KeyG",
            QC.Qt.Key_H: "KeyH",
            QC.Qt.Key_J: "KeyJ",
        }
        return m.get(k, "")

    def _on_note(self, note_name: str) -> None:
        m = n2m(note_name, self.cfg.octave)
        self.syn.note_on(m)
        self.lbl.setText(f"Played {note_name}{self.cfg.octave} ({m})")
        self.piano.flash(note_name)

    def _on_note_off(self, note_name: str) -> None:
        m = n2m(note_name, self.cfg.octave)
        self.syn.note_off(m)

    def _note_to_key_label(self) -> D[str, str]:
        # Invert layout map to get note -> key label like 'A', 'W', etc.
        inv: D[str, str] = {}
        for code, note in self.cfg.layout.items():
            lbl = code
            if code.startswith("Key") and len(code) == 4:
                lbl = code[-1]
            elif code == "Space":
                lbl = "␣"
            inv[note.upper()] = lbl
        return inv

def load(p: P) -> Cfg:
    with open(p, "r", encoding="utf-8") as fh:
        d = yaml.safe_load(fh)
    return Cfg(
        instrument=str(d.get("instrument", "organ")),
        octave=int(d.get("octave", 4)),
        sustain=bool(d.get("sustain", False)),
        layout=dict(d.get("layout", {})),
    )

def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    if not MAP.exists():
        MAP.write_text(
            """instrument: "organ"
octave: 4
sustain: false
layout:
  KeyA: C
  KeyW: C#
  KeyS: D
  KeyE: D#
  KeyD: E
  KeyF: F
  KeyT: F#
  KeyG: G
  KeyY: G#
  KeyH: A
  KeyU: A#
  KeyJ: B
""",
            encoding="utf-8",
        )
    cfg = load(MAP)
    app = QW.QApplication(sys.argv)
    syn = Syn()
    # Map instrument name to synth waveform
    wf_for = {
        "piano": "piano",
        "organ": "organ_add",
        "sine": "sine",
        "saw": "saw",
        "square": "square",
        "organ_add": "organ_add",
    }
    syn.wf = wf_for.get(cfg.instrument.lower(), "organ_add")
    if syn.st is None and syn.err is not None:
        QW.QMessageBox.critical(None, "Audio error", f"Failed to open audio device: {syn.err}")
    w = Win(syn, cfg)
    w.show()
    def _cl():
        try:
            if getattr(syn, 'st', None): syn.st.close()
        except Exception:
            pass
    app.aboutToQuit.connect(_cl)
    sys.exit(app.exec())


class PianoWidget(QW.QWidget):
    """A simple one-octave piano widget with labels on each key.

    Displays C..B with black keys and shows the mapped keyboard letter on each
    note if available. Emits note via provided on_note callback when clicked.
    """

    WHITE_NOTES = ["C", "D", "E", "F", "G", "A", "B"]
    BLACK_NOTES = ["C#", "D#", "F#", "G#", "A#"]

    def __init__(self, on_note, on_note_off=None):
        super().__init__()
        self.on_note = on_note
        self.on_note_off = on_note_off
        self.note_to_label: D[str, str] = {}
        self.active_notes: set[str] = set()
        self.setMinimumHeight(180)
        self.setMinimumWidth(400)
        self._layout_geometry: dict[str, QC.QRectF] = {}

    def set_mapping(self, note_to_label: D[str, str]) -> None:
        self.note_to_label = {k.upper(): v for k, v in note_to_label.items()}
        self.update()

    def flash(self, note_name: str, ms: int = 250) -> None:
        n = note_name.upper()
        self.active_notes.add(n)
        self.update()
        QC.QTimer.singleShot(ms, lambda: (self.active_notes.discard(n), self.update()))

    def sizeHint(self):  # type: ignore[override]
        return QC.QSize(700, 200)

    def _compute_geometry(self) -> None:
        # Compute key rectangles based on current size
        w = float(self.width())
        h = float(self.height())
        white_count = len(self.WHITE_NOTES)
        white_w = w / white_count
        white_h = h

        self._layout_geometry.clear()

        # White keys
        for i, note in enumerate(self.WHITE_NOTES):
            x = i * white_w
            self._layout_geometry[note] = QC.QRectF(x, 0.0, white_w, white_h)

        # Black keys (placed between whites)
        black_w = white_w * 0.6
        black_h = white_h * 0.6
        offsets = {
            "C#": 0,
            "D#": 1,
            "F#": 3,
            "G#": 4,
            "A#": 5,
        }
        for bn, idx in offsets.items():
            # Center black key between white idx and next
            left_white = self.WHITE_NOTES[idx]
            r = self._layout_geometry[left_white]
            cx = r.x() + r.width() - (black_w / 2.0)
            self._layout_geometry[bn] = QC.QRectF(cx, 0.0, black_w, black_h)

    def resizeEvent(self, e):  # type: ignore[override]
        super().resizeEvent(e)
        self._compute_geometry()

    def paintEvent(self, _e):  # type: ignore[override]
        if not self._layout_geometry:
            self._compute_geometry()
        p = QG.QPainter(self)
        p.setRenderHint(QG.QPainter.Antialiasing, True)

        # Draw white keys first
        for note in self.WHITE_NOTES:
            r = self._layout_geometry[note]
            is_active = note in self.active_notes
            p.setPen(QG.QPen(QG.QColor("#444")))
            p.setBrush(QG.QColor("#ffd" if is_active else "#fff"))
            p.drawRoundedRect(r, 3, 3)
            self._draw_label(p, r, note)

        # Draw black keys on top
        for note in self.BLACK_NOTES:
            r = self._layout_geometry[note]
            is_active = note in self.active_notes
            p.setPen(QG.QPen(QG.QColor("#222")))
            p.setBrush(QG.QColor("#333" if is_active else "#000"))
            p.drawRoundedRect(r, 3, 3)
            self._draw_label(p, r, note, is_black=True)

        p.end()

    def _draw_label(self, p: QG.QPainter, r: QC.QRectF, note: str, is_black: bool = False) -> None:
        # Show mapped keyboard letter, centered; optionally show note name smaller
        lbl = self.note_to_label.get(note, "")
        primary = lbl
        secondary = note

        # Primary label style
        p.setPen(QG.QPen(QG.QColor("#fff") if is_black else QG.QColor("#111")))
        f = p.font()
        f.setBold(True)
        f.setPointSize(max(8, int(r.height() * 0.15)))
        p.setFont(f)
        p.drawText(r, QC.Qt.AlignCenter, primary)

        # Secondary note name at bottom
        f2 = QG.QFont(f)
        f2.setBold(False)
        f2.setPointSize(max(7, int(r.height() * 0.10)))
        p.setFont(f2)
        bottom_rect = QC.QRectF(r.x(), r.y() + r.height() * 0.72, r.width(), r.height() * 0.25)
        p.drawText(bottom_rect, QC.Qt.AlignHCenter | QC.Qt.AlignVCenter, secondary)

    def mousePressEvent(self, e: QG.QMouseEvent):  # type: ignore[override]
        pos = QC.QPointF(e.position()) if hasattr(e, 'position') else QC.QPointF(e.x(), e.y())
        # Hit-test black keys first
        for note in self.BLACK_NOTES:
            r = self._layout_geometry.get(note)
            if r and r.contains(pos):
                self.on_note(note)
                return
        # Then white keys
        for note in self.WHITE_NOTES:
            r = self._layout_geometry.get(note)
            if r and r.contains(pos):
                self.on_note(note)
                return

    def mouseReleaseEvent(self, e: QG.QMouseEvent):  # type: ignore[override]
        pos = QC.QPointF(e.position()) if hasattr(e, 'position') else QC.QPointF(e.x(), e.y())
        # Find which key was pressed under cursor and signal note_off
        for note in list(self.BLACK_NOTES) + list(self.WHITE_NOTES):
            r = self._layout_geometry.get(note)
            if r and r.contains(pos):
                if self.on_note_off:
                    self.on_note_off(note)
                break

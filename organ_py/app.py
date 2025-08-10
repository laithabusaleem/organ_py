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
        self.act: D[int, float] = {}
        self.g = 0.2
        self.wf = "square"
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

    def _w(self, f: float, t: np.ndarray) -> np.ndarray:
        if self.wf == "saw":
            return 2.0 * (t * f - np.floor(0.5 + t * f))
        elif self.wf == "sine":
            return np.sin(2 * np.pi * f * t)
        else:
            return np.sign(np.sin(2 * np.pi * f * t))

    def _cb(self, outdata, frames, time_info, status):
        t = (np.arange(frames) / self.sr).astype(np.float32)
        buf = np.zeros(frames, dtype=np.float32)
        with self.lk:
            ks = list(self.act.keys())
        for m in ks:
            buf += self._w(m2f(m), t)
        if len(ks) > 0:
            buf *= self.g / max(1, len(ks))
        outdata[:, 0] = buf

    def play(self, m: int, s: float = 0.6):
        if self.st is None:
            return
        with self.lk:
            self.act[m] = 0.0
        def stop():
            tm.sleep(s)
            with self.lk:
                self.act.pop(m, None)
        th.Thread(target=stop, daemon=True).start()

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
        l.addWidget(QW.QLabel("R reload, Up/Down octave +/-"))
        self._u()

    def _u(self):
        self.sta.setText(f"Inst: {self.cfg.instrument} | Oct: {self.cfg.octave}")

    def keyPressEvent(self, e: QG.QKeyEvent):
        k = e.key()
        c = self._k(k)
        if c in self.cfg.layout:
            n = self.cfg.layout[c]
            m = n2m(n, self.cfg.octave)
            self.syn.play(m)
            self.lbl.setText(f"Played {n}{self.cfg.octave} ({m})")
        elif k == QC.Qt.Key_R:
            self._r()
        elif k == QC.Qt.Key_Up:
            self.cfg.octave += 1; self._u()
        elif k == QC.Qt.Key_Down:
            self.cfg.octave -= 1; self._u()
        else:
            super().keyPressEvent(e)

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

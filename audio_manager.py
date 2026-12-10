"""
Real-time local audio mixer (sounddevice).

- Plays a user-provided custom track if present (`assets/audio/doom_theme.{mp3,wav,ogg,flac}`).
- Otherwise synthesizes and caches three procedural dark-cinematic audio beds:
  * `doom_ambient.wav` — 12 s seamless dark D1/A1 sub-bass drone + fifth pad
  * `doom_charge.wav`  — 2 s seamless mystical pyramid charge hum
  * `doom_impact.wav`  — 2.5 s one-shot trailer bass-drop + metallic BWAAAM
"""
from __future__ import annotations

import logging
import threading
import wave
from pathlib import Path

import numpy as np

import config

log = logging.getLogger("doom")
SR = 44100


def _write_wav(path: Path, stereo: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(stereo, -1.0, 1.0)
    data = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(data.tobytes())


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sw}")
    arr = arr.reshape(-1, ch)
    if ch == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif ch > 2:
        arr = arr[:, :2]
    if sr != SR and len(arr) > 1:
        n_out = int(round(len(arr) * SR / sr))
        xi = np.linspace(0, len(arr) - 1, n_out, dtype=np.float32)
        arr = np.column_stack([
            np.interp(xi, np.arange(len(arr), dtype=np.float32), arr[:, 0]),
            np.interp(xi, np.arange(len(arr), dtype=np.float32), arr[:, 1]),
        ]).astype(np.float32)
    return arr.astype(np.float32)


def _decode_audio(path: Path) -> np.ndarray | None:
    if path.suffix.lower() == ".wav":
        return _read_wav(path)
    try:
        import miniaudio  # type: ignore
        dec = miniaudio.decode_file(str(path), output_format=miniaudio.SampleFormat.FLOAT32,
                                    nchannels=2, sample_rate=SR)
        return np.asarray(dec.samples, dtype=np.float32).reshape(-1, 2).copy()
    except Exception as e:
        log.warning("could not decode %s (%s)", path.name, e)
        return None


def _synth_ambient(dur: float = 12.0) -> np.ndarray:
    """Seamless periodic 12 s dark D1/A1 cinematic drone."""
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    tau = 2.0 * np.pi / dur
    # Snap partial frequencies to integer multiples of 1/dur so loop wraps cleanly
    def hz(f):
        return round(f * dur) / dur

    sub = 0.42 * np.sin(2 * np.pi * hz(36.71) * t) + 0.20 * np.sin(2 * np.pi * hz(73.42) * t)
    fifth = 0.16 * np.sin(2 * np.pi * hz(55.00) * t + 0.4) + 0.12 * np.sin(2 * np.pi * hz(110.0) * t)
    minor = 0.08 * np.sin(2 * np.pi * hz(87.31) * t) + 0.05 * np.sin(2 * np.pi * hz(146.83) * t)
    swell = 0.55 + 0.45 * np.sin(tau * t - np.pi / 2)
    shimmer = (0.04 * np.sin(2 * np.pi * hz(220.0) * t)
               + 0.03 * np.sin(2 * np.pi * hz(261.63) * t)) * (0.3 + 0.7 * (0.5 + 0.5 * np.sin(2 * tau * t)))
    # subtle stereo detune
    det = 0.04 * np.sin(2 * np.pi * hz(73.42 + 1 / dur) * t)
    L = sub + (fifth + minor) * (0.65 + 0.35 * swell) + shimmer + det
    R = sub + (fifth + minor) * (0.65 + 0.35 * swell) + shimmer - det
    stereo = np.tanh(np.column_stack([L, R]) * 1.1) * 0.55
    return stereo.astype(np.float32)


def _synth_charge(dur: float = 2.0) -> np.ndarray:
    """Seamless 2 s mystical emerald charge hum."""
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    def hz(f):
        return round(f * dur) / dur
    w = (0.40 * np.sin(2 * np.pi * hz(146.83) * t)
         + 0.25 * np.sin(2 * np.pi * hz(220.00) * t)
         + 0.15 * np.sin(2 * np.pi * hz(440.00) * t)
         + 0.10 * np.sin(2 * np.pi * hz(659.25) * t))
    pulse = 0.72 + 0.28 * np.sin(2 * np.pi * 6.0 * t)
    stereo = np.column_stack([w * pulse, w * (1.44 - pulse * 0.44)]) * 0.5
    return stereo.astype(np.float32)


def _synth_impact(dur: float = 2.5) -> np.ndarray:
    """2.5 s deep trailer bass drop + metallic BWAAAM + electric crackle."""
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    # Pitch-dropping sub impact (120 Hz -> 32 Hz)
    f_sub = 32.0 + 88.0 * np.exp(-t * 9.0)
    phase_sub = 2 * np.pi * np.cumsum(f_sub) / SR
    sub = np.sin(phase_sub) * np.exp(-t * 1.45) * 0.85

    # Metallic brass chord (D2 + A2 + F2) with rich odd harmonics
    brass = np.zeros(n, dtype=np.float64)
    for f0, amp in ((73.42, 0.45), (110.0, 0.30), (146.83, 0.22), (87.31, 0.15)):
        ph = 2 * np.pi * f0 * t
        brass += amp * (np.sin(ph) + 0.55 * np.sin(2 * ph) + 0.35 * np.sin(3 * ph) + 0.2 * np.sin(5 * ph))
    env_b = np.minimum(1.0, t / 0.035) * np.exp(-t * 1.6)
    brass = np.tanh(brass * 1.5) * env_b * 0.65

    # Crisp transient + crackle tail
    rng = np.random.default_rng(42)
    noise = rng.standard_normal((n, 2)) * np.exp(-t[:, None] * 6.0) * 0.22
    mono = (sub + brass)[:, None]
    out = np.tanh((mono + noise) * 1.15) * 0.85
    fade_out = np.minimum(1.0, (dur - t) / 0.08)[:, None]
    return (out * fade_out).astype(np.float32)


def ensure_synth_assets() -> tuple[Path, Path, Path]:
    d = config.AUDIO_DIR
    d.mkdir(parents=True, exist_ok=True)
    amb, chg, imp = d / "doom_ambient.wav", d / "doom_charge.wav", d / "doom_impact.wav"
    if not amb.exists():
        _write_wav(amb, _synth_ambient())
    if not chg.exists():
        _write_wav(chg, _synth_charge())
    if not imp.exists():
        _write_wav(imp, _synth_impact())
    return amb, chg, imp


class AudioManager:
    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self.muted = False
        self._lock = threading.Lock()
        self._stream = None
        self._charge_target = 0.0
        self._charge_cur = 0.0
        self._bgm_pos = 0
        self._chg_pos = 0
        self._imp_pos = -1

        amb, chg, imp = ensure_synth_assets()
        self.bgm_source = "synth"
        self.bgm = self._load_custom_theme()
        if self.bgm is None:
            self.bgm = _read_wav(amb)
        else:
            self.bgm_source = "custom"
        self.chg = _read_wav(chg)
        self.imp = _read_wav(imp)

        if not self.enabled:
            return
        try:
            import sounddevice as sd
            self._stream = sd.OutputStream(
                samplerate=SR,
                channels=2,
                dtype="float32",
                blocksize=1024,
                callback=self._callback,
            )
            self._stream.start()
            log.info("audio started (%s track, %d samples)", self.bgm_source, len(self.bgm))
        except Exception as e:
            log.warning("audio disabled (%s)", e)
            self._stream = None
            self.enabled = False

    def _load_custom_theme(self) -> np.ndarray | None:
        for ext in (".mp3", ".wav", ".ogg", ".flac"):
            p = config.AUDIO_DIR / f"doom_theme{ext}"
            if p.exists():
                arr = _decode_audio(p)
                if arr is not None and len(arr) > 0:
                    log.info("loaded custom audio theme: %s", p.name)
                    return arr
        return None

    def set_charge(self, level: float):
        with self._lock:
            self._charge_target = float(np.clip(level, 0.0, 1.0))

    def trigger_impact(self):
        with self._lock:
            self._imp_pos = 0

    def toggle_mute(self) -> bool:
        with self._lock:
            self.muted = not self.muted
            return self.muted

    def _loop_slice(self, buf: np.ndarray, pos: int, frames: int) -> tuple[np.ndarray, int]:
        n = len(buf)
        if n == 0:
            return np.zeros((frames, 2), np.float32), 0
        pos = pos % n
        end = pos + frames
        if end <= n:
            return buf[pos:end], end % n
        part1 = buf[pos:]
        rem = frames - len(part1)
        if rem <= n:
            return np.vstack([part1, buf[:rem]]), rem % n
        reps = np.tile(buf, (frames // n + 2, 1))
        return reps[pos:pos + frames], (pos + frames) % n

    def _callback(self, outdata, frames, time_info, status):  # pragma: no cover
        with self._lock:
            muted = self.muted
            chg_tgt = self._charge_target
            bgm_pos = self._bgm_pos
            chg_pos = self._chg_pos
            imp_pos = self._imp_pos

        if muted:
            outdata.fill(0)
            return

        bgm_chunk, bgm_pos = self._loop_slice(self.bgm, bgm_pos, frames)
        chg_chunk, chg_pos = self._loop_slice(self.chg, chg_pos, frames)

        self._charge_cur = self._charge_cur * 0.85 + chg_tgt * 0.15
        duck = 1.0
        imp_chunk = None
        if imp_pos >= 0:
            avail = min(frames, len(self.imp) - imp_pos)
            if avail > 0:
                imp_chunk = np.zeros((frames, 2), np.float32)
                imp_chunk[:avail] = self.imp[imp_pos:imp_pos + avail]
                imp_pos += avail
                duck = 0.45
            else:
                imp_pos = -1

        mix = bgm_chunk * (config.AUDIO_BGM_VOLUME * duck)
        if self._charge_cur > 0.01:
            mix = mix + chg_chunk * (config.AUDIO_SFX_VOLUME * 0.75 * self._charge_cur)
        if imp_chunk is not None:
            mix = mix + imp_chunk * config.AUDIO_SFX_VOLUME

        np.clip(mix, -0.98, 0.98, out=mix)
        outdata[:] = mix

        with self._lock:
            self._bgm_pos = bgm_pos
            self._chg_pos = chg_pos
            self._imp_pos = imp_pos

    def close(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

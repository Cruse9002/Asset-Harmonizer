from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pedalboard as pb
import pyloudnorm as pyln
import soundfile as sf
from pedalboard import (
    Bitcrush,
    BrickwallLimiter,
    Chorus,
    Clipping,
    Compressor,
    Delay,
    Distortion,
    GSMFullRateCompressor,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    LadderFilter,
    Limiter,
    LowpassFilter,
    LowShelfFilter,
    NoiseGate,
    PeakFilter,
    Pedalboard,
    Phaser,
    PitchShift,
    Resample,
    Reverb,
    load_plugin,
)
from pedalboard.io import AudioFile
from scipy.signal import butter, resample_poly, sosfilt

from asset_harmonizer.errors import FILE_NOT_FOUND, INVALID_PARAMETER, UNSUPPORTED_FORMAT, HarmonizerError
from asset_harmonizer.io_utils import atomic_temp_path
from asset_harmonizer.paths import _ensure_ffmpeg_env, find_binary, translate_path

SUPPORTED_AUDIO_FORMATS = {".wav", ".ogg", ".opus", ".mp3", ".flac"}

_WHITELISTED_PLUGINS: dict[str, Any] = {
    "HighpassFilter": HighpassFilter,
    "LowpassFilter": LowpassFilter,
    "HighShelfFilter": HighShelfFilter,
    "LowShelfFilter": LowShelfFilter,
    "PeakFilter": PeakFilter,
    "Compressor": Compressor,
    "Limiter": Limiter,
    "BrickwallLimiter": BrickwallLimiter,
    "NoiseGate": NoiseGate,
    "Reverb": Reverb,
    "Delay": Delay,
    "Chorus": Chorus,
    "Phaser": Phaser,
    "Distortion": Distortion,
    "Clipping": Clipping,
    "Bitcrush": Bitcrush,
    "Resample": Resample,
    "Gain": Gain,
    "PitchShift": PitchShift,
    "LadderFilter": LadderFilter,
    "GSMFullRateCompressor": GSMFullRateCompressor,
}

DSP_PRESET_DESCRIPTIONS: dict[str, str] = {
    "clean_game": "Balanced modern game SFX/UI (60 Hz HPF, 16 kHz LPF, subtle room glue, gentle 2.5:1 compression).",
    "cozy_room": "Warm intimate room ambience (80 Hz HPF, 12 kHz LPF, soft medium reverb).",
    "retro_8bit": "Crunchy 8-bit console hardware (120 Hz HPF, 7.5 kHz LPF, 8-bit crush, 11.025 kHz resample).",
    "retro_16bit": "16-bit SNES/Genesis clarity (80 Hz HPF, 11.025 kHz LPF, 12-bit crush, 22.05 kHz resample).",
    "arcade_punch": "Punchy arcade combat/collectible (70 Hz HPF, +3 dB presence @ 2.5 kHz, snappy compressor).",
    "ui_crisp": "Clean sparkling UI click/chime (120 Hz HPF, +2.5 dB air shelf @ 6 kHz, transparent limiting).",
    "radio_comms": "Walkie-talkie / sci-fi comms (350-3400 Hz bandpass, GSM codec compression, light saturation).",
    "cave_echo": "Cavernous spatial echo (90 Hz HPF, 180 ms slap delay, lush 0.65 room reverb).",
    "lofi_tape": "Warm lo-fi tape saturation (9 kHz LPF, subtle chorus wobble, soft clipping).",
    "underwater": "Submerged muffled acoustics (850 Hz LPF, resonant ladder sweep, phaser, wet reverb).",
    "ambient_bed": "Smooth background ambience bed (45 Hz HPF, gentle wide reverb, soft glue compressor).",
    "none": "Transparent loudness normalization and true-peak protection only.",
}


def build_dsp_chain(
    dsp_preset: str,
    dsp_chain: list[dict[str, Any]] | None = None,
    vst3_paths: list[str] | None = None,
) -> Pedalboard:
    preset = (dsp_preset or "clean_game").lower().strip()
    plugins: list[Any]
    if preset == "clean_game":
        plugins = [
            HighpassFilter(cutoff_frequency_hz=60.0),
            LowpassFilter(cutoff_frequency_hz=16000.0),
            Reverb(room_size=0.15, damping=0.6, wet_level=0.06, dry_level=0.94),
            Compressor(threshold_db=-18.0, ratio=2.5),
        ]
    elif preset == "cozy_room":
        plugins = [
            HighpassFilter(cutoff_frequency_hz=80.0),
            LowpassFilter(cutoff_frequency_hz=12000.0),
            Reverb(room_size=0.35, damping=0.7, wet_level=0.14, dry_level=0.86),
        ]
    elif preset == "retro_8bit":
        plugins = [
            HighpassFilter(cutoff_frequency_hz=120.0),
            LowpassFilter(cutoff_frequency_hz=7500.0),
            Bitcrush(bit_depth=8.0),
            Resample(target_sample_rate=11025.0),
        ]
    elif preset == "retro_16bit":
        plugins = [
            HighpassFilter(cutoff_frequency_hz=80.0),
            LowpassFilter(cutoff_frequency_hz=11025.0),
            Bitcrush(bit_depth=12.0),
            Resample(target_sample_rate=22050.0),
        ]
    elif preset == "arcade_punch":
        plugins = [
            HighpassFilter(cutoff_frequency_hz=70.0),
            PeakFilter(cutoff_frequency_hz=2500.0, gain_db=3.0, q=1.1),
            Compressor(threshold_db=-16.0, ratio=4.0, attack_ms=3.0, release_ms=65.0),
        ]
    elif preset == "ui_crisp":
        plugins = [
            HighpassFilter(cutoff_frequency_hz=120.0),
            HighShelfFilter(cutoff_frequency_hz=6000.0, gain_db=2.5),
            Compressor(threshold_db=-14.0, ratio=2.0, attack_ms=2.0, release_ms=45.0),
        ]
    elif preset == "radio_comms":
        plugins = [
            HighpassFilter(cutoff_frequency_hz=350.0),
            LowpassFilter(cutoff_frequency_hz=3400.0),
            Distortion(drive_db=6.0),
            GSMFullRateCompressor(),
        ]
    elif preset == "cave_echo":
        plugins = [
            HighpassFilter(cutoff_frequency_hz=90.0),
            Delay(delay_seconds=0.18, feedback=0.28, mix=0.22),
            Reverb(room_size=0.65, damping=0.45, wet_level=0.28, dry_level=0.78),
        ]
    elif preset == "lofi_tape":
        plugins = [
            HighpassFilter(cutoff_frequency_hz=75.0),
            LowpassFilter(cutoff_frequency_hz=9000.0),
            Chorus(rate_hz=0.45, depth=0.12, mix=0.15),
            Clipping(threshold_db=-6.0),
        ]
    elif preset == "underwater":
        plugins = [
            LowpassFilter(cutoff_frequency_hz=850.0),
            LadderFilter(mode=LadderFilter.Mode.LPF12, cutoff_hz=750.0, resonance=0.25),
            Phaser(rate_hz=0.35, depth=0.3, mix=0.25),
            Reverb(room_size=0.5, damping=0.8, wet_level=0.3, dry_level=0.7),
        ]
    elif preset == "ambient_bed":
        plugins = [
            HighpassFilter(cutoff_frequency_hz=45.0),
            Reverb(room_size=0.55, damping=0.65, wet_level=0.22, dry_level=0.82),
            Compressor(threshold_db=-20.0, ratio=2.0),
        ]
    elif preset == "none":
        plugins = []
    else:
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"Unknown dsp_preset: {dsp_preset!r}. Available: {sorted(DSP_PRESET_DESCRIPTIONS.keys())}",
            details={"dsp_preset": dsp_preset},
        )

    for node in dsp_chain or []:
        if not isinstance(node, dict) or "plugin" not in node:
            raise HarmonizerError(
                INVALID_PARAMETER,
                "Each dsp_chain entry must be a dict with 'plugin' and optional 'params'.",
            )
        pname = str(node["plugin"])
        cls = _WHITELISTED_PLUGINS.get(pname)
        if cls is None:
            raise HarmonizerError(
                INVALID_PARAMETER,
                f"Unsupported dsp_chain plugin {pname!r}. Allowed: {sorted(_WHITELISTED_PLUGINS.keys())}",
            )
        params = dict(node.get("params") or {})
        plugins.append(cls(**params))

    for vp in vst3_paths or []:
        plugins.append(load_plugin(translate_path(vp)))

    return Pedalboard(plugins)


def load_audio_2d(path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    """Load audio as 2D float32 (samples, channels) resampled to target_sr."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if int(sr) != int(target_sr) and len(data) > 0:
            g = math.gcd(int(sr), int(target_sr))
            up = int(target_sr) // g
            down = int(sr) // g
            data = resample_poly(data, up, down, axis=0).astype(np.float32)
        return np.ascontiguousarray(data, dtype=np.float32), int(target_sr)
    except Exception:
        pass

    try:
        with AudioFile(str(path)).resampled_to(float(target_sr)) as af:
            ch_first = af.read(af.frames)
        data = np.asarray(ch_first.T, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, None]
        return np.ascontiguousarray(data, dtype=np.float32), int(target_sr)
    except Exception:
        pass

    # Final fallback via ffmpeg decode to temp wav
    ffmpeg_bin, _ = _ensure_ffmpeg_env()
    with tempfile.TemporaryDirectory() as td:
        tmp_wav = Path(td) / "decode.wav"
        subprocess.run(
            [ffmpeg_bin, "-y", "-hide_banner", "-i", str(path), "-ar", str(int(target_sr)), "-acodec", "pcm_f32le", str(tmp_wav)],
            capture_output=True,
            check=True,
        )
        data, _ = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
    return np.ascontiguousarray(data, dtype=np.float32), int(target_sr)


def probe_audio_file(path: Path) -> dict[str, Any]:
    """Read container metadata (sample_rate, channels, duration_sec) with ffprobe fallback."""
    try:
        info = sf.info(str(path))
        return {
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "duration_sec": float(info.duration),
        }
    except Exception:
        ffprobe_bin = find_binary("ffprobe")
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=sample_rate,channels,duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout or "{}")
        streams = parsed.get("streams") or [{}]
        st = streams[0]
        return {
            "sample_rate": int(float(st.get("sample_rate", 44100))),
            "channels": int(st.get("channels", 1)),
            "duration_sec": float(st.get("duration", 0.0) or 0.0),
        }


def measure_lufs_in_memory(audio_2d: np.ndarray, sr: int) -> float:
    """Measure ITU-R BS.1770-4 integrated LUFS in RAM; tiles clips < 1.2s without silence dilution."""
    if len(audio_2d) == 0:
        return -70.0
    buf = np.asarray(audio_2d, dtype=np.float32)
    if buf.ndim == 1:
        buf = buf[:, None]
    min_samples = max(1, int(np.ceil(1.2 * sr)))
    if len(buf) < min_samples:
        reps = int(np.ceil(min_samples / len(buf)))
        buf = np.tile(buf, (reps, 1))
    meter = pyln.Meter(int(sr))
    lufs = float(meter.integrated_loudness(buf))
    if np.isfinite(lufs):
        return lufs
    rms = float(np.sqrt(np.mean(buf * buf)))
    if rms <= 1e-8:
        return -70.0
    return float(np.clip(20.0 * np.log10(rms) - 0.691, -70.0, 0.0))


def measure_true_peak_db(audio_2d: np.ndarray) -> float:
    """Measure 4x oversampled true-peak level in dBTP."""
    if len(audio_2d) == 0:
        return -120.0
    buf = np.asarray(audio_2d, dtype=np.float32)
    if buf.ndim == 1:
        buf = buf[:, None]
    up = resample_poly(buf, 4, 1, axis=0)
    peak = max(float(np.max(np.abs(up))), float(np.max(np.abs(buf))), 1e-9)
    return float(20.0 * np.log10(peak))


def measure_dc_offset(audio_2d: np.ndarray) -> float:
    if len(audio_2d) == 0:
        return 0.0
    buf = np.asarray(audio_2d, dtype=np.float32)
    if buf.ndim == 1:
        buf = buf[:, None]
    return float(np.max(np.abs(np.mean(buf, axis=0))))


def measure_leading_silence_ms(audio_2d: np.ndarray, sr: int, threshold_db: float = -50.0) -> float:
    if len(audio_2d) == 0:
        return 0.0
    buf = np.asarray(audio_2d, dtype=np.float32)
    if buf.ndim == 1:
        buf = buf[:, None]
    amp = np.max(np.abs(buf), axis=1)
    thresh = 10.0 ** (threshold_db / 20.0)
    active = np.where(amp > thresh)[0]
    if len(active) == 0:
        return float(len(buf) * 1000.0 / sr)
    return float(active[0] * 1000.0 / sr)


def snap_to_zero_crossing(audio_2d: np.ndarray, idx: int, max_window_samples: int) -> int:
    """Snap sample index to nearest zero-crossing (or min amplitude) within +/- max_window_samples."""
    n = len(audio_2d)
    if n <= 2:
        return max(0, min(n - 1, idx))
    idx = max(0, min(n - 1, idx))
    lo = max(0, idx - max_window_samples)
    hi = min(n - 2, idx + max_window_samples)
    if lo >= hi:
        return idx
    mono = audio_2d.mean(axis=1)
    seg = mono[lo : hi + 1]
    nxt = mono[lo + 1 : hi + 2]
    crossings = np.where((seg * nxt) <= 0.0)[0] + lo
    if len(crossings) > 0:
        best = int(crossings[np.argmin(np.abs(crossings - idx))])
        return best
    min_pos = int(np.argmin(np.abs(seg))) + lo
    return min_pos


def _remove_dc(audio_2d: np.ndarray, sr: int) -> np.ndarray:
    if len(audio_2d) == 0:
        return audio_2d
    out = audio_2d - np.mean(audio_2d, axis=0, keepdims=True)
    if len(out) > 64 and sr > 100:
        sos = butter(2, 20.0 / (0.5 * sr), btype="high", output="sos")
        out = sosfilt(sos, out, axis=0).astype(np.float32)
    return out


def _trim_silence(audio_2d: np.ndarray, sr: int, threshold_db: float = -50.0, fade_ms: float = 3.0) -> np.ndarray:
    if len(audio_2d) <= 16:
        return audio_2d
    amp = np.max(np.abs(audio_2d), axis=1)
    thresh = 10.0 ** (float(threshold_db) / 20.0)
    active = np.where(amp > thresh)[0]
    if len(active) == 0:
        return audio_2d
    win = max(8, int(0.005 * sr))
    start = snap_to_zero_crossing(audio_2d, max(0, int(active[0]) - int(0.002 * sr)), win)
    end = snap_to_zero_crossing(audio_2d, min(len(audio_2d) - 1, int(active[-1]) + int(0.005 * sr)), win)
    if end <= start:
        return audio_2d
    trimmed = audio_2d[start : end + 1].copy()
    return _apply_edge_fades(trimmed, sr, fade_ms=fade_ms)


def _apply_edge_fades(audio_2d: np.ndarray, sr: int, fade_ms: float = 3.0) -> np.ndarray:
    n = len(audio_2d)
    fade_n = min(n // 4, max(0, int(round(sr * float(fade_ms) / 1000.0))))
    if fade_n <= 1:
        return audio_2d
    out = audio_2d.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
    out[:fade_n] *= ramp[:, None]
    out[-fade_n:] *= ramp[::-1, None]
    return out


def _enforce_channels(audio_2d: np.ndarray, channels: str) -> np.ndarray:
    ch = (channels or "preserve").lower().strip()
    if ch == "preserve":
        return audio_2d
    if ch == "mono":
        if audio_2d.shape[1] == 1:
            return audio_2d
        return np.mean(audio_2d, axis=1, keepdims=True).astype(np.float32)
    if ch == "stereo":
        if audio_2d.shape[1] == 2:
            return audio_2d
        if audio_2d.shape[1] == 1:
            return np.repeat(audio_2d, 2, axis=1).astype(np.float32)
        return audio_2d[:, :2].astype(np.float32)
    raise HarmonizerError(
        INVALID_PARAMETER,
        f"channels must be 'preserve', 'mono', or 'stereo', got {channels!r}.",
    )


def _make_loopable(audio_2d: np.ndarray, sr: int, crossfade_ms: float = 80.0) -> np.ndarray:
    """Equal-power overlap-add tail-to-head crossfade with zero-crossing snap."""
    n = len(audio_2d)
    fade_n = min(n // 3, max(16, int(round(sr * float(crossfade_ms) / 1000.0))))
    if n <= fade_n * 2:
        return audio_2d
    win = max(8, int(0.005 * sr))
    split_end = snap_to_zero_crossing(audio_2d, n - fade_n, win)
    actual_fade = n - split_end
    if actual_fade <= 8 or actual_fade >= n // 2:
        actual_fade = fade_n
        split_end = n - actual_fade

    body = audio_2d[:split_end].copy()
    tail = audio_2d[split_end:].copy()
    t = np.linspace(0.0, np.pi * 0.5, actual_fade, dtype=np.float32)[:, None]
    fade_in = np.sin(t)
    fade_out = np.cos(t)
    body[:actual_fade] = body[:actual_fade] * fade_in + tail * fade_out
    return body


def _encode_audio_atomic(audio_2d: np.ndarray, sr: int, out_p: Path, bit_depth: int = 16) -> None:
    ext = out_p.suffix.lower()
    if ext not in SUPPORTED_AUDIO_FORMATS:
        raise HarmonizerError(
            UNSUPPORTED_FORMAT,
            f"Unsupported audio format {ext!r}; supported: {sorted(SUPPORTED_AUDIO_FORMATS)}",
            details={"extension": ext},
        )
    if ext == ".wav":
        subtype = "PCM_24" if int(bit_depth) == 24 else "PCM_16"
        with atomic_temp_path(out_p) as tmp:
            sf.write(str(tmp), audio_2d, int(sr), subtype=subtype, format="WAV")
        return
    if ext == ".flac":
        subtype = "PCM_24" if int(bit_depth) == 24 else "PCM_16"
        with atomic_temp_path(out_p) as tmp:
            sf.write(str(tmp), audio_2d, int(sr), subtype=subtype, format="FLAC")
        return

    ffmpeg_bin, _ = _ensure_ffmpeg_env()
    if ext == ".ogg":
        codec_args = ["-acodec", "libvorbis", "-q:a", "6"]
    elif ext == ".opus":
        codec_args = ["-acodec", "libopus", "-b:a", "96k"]
    else:  # .mp3
        codec_args = ["-acodec", "libmp3lame", "-q:a", "2"]

    with tempfile.TemporaryDirectory() as td:
        src_tmp = Path(td) / "src.wav"
        sf.write(str(src_tmp), audio_2d, int(sr), subtype="FLOAT", format="WAV")
        with atomic_temp_path(out_p) as out_tmp:
            subprocess.run(
                [ffmpeg_bin, "-y", "-hide_banner", "-i", str(src_tmp), "-ar", str(int(sr)), *codec_args, str(out_tmp)],
                capture_output=True,
                check=True,
            )


def _apply_variation(
    audio_2d: np.ndarray,
    sr: int,
    var_idx: int,
    variation_mode: str,
) -> np.ndarray:
    if var_idx == 0:
        return audio_2d
    rng = np.random.default_rng(1000 + var_idx)
    semitones = float(rng.uniform(-0.85, 0.85))
    eq_db = float(rng.uniform(-2.0, 2.0))
    eq_freq = float(rng.uniform(900.0, 3200.0))
    vmode = (variation_mode or "varispeed").lower().strip()

    buf = audio_2d
    if vmode == "varispeed":
        ratio = 2.0 ** (-semitones / 12.0)
        up = max(100, int(round(1000 * ratio)))
        down = 1000
        g = math.gcd(up, down)
        buf = resample_poly(buf, up // g, down // g, axis=0).astype(np.float32)
        board = Pedalboard([PeakFilter(cutoff_frequency_hz=eq_freq, gain_db=eq_db, q=1.0)])
        buf = np.ascontiguousarray(board(buf.T, float(sr)).T, dtype=np.float32)
    elif vmode == "phase_vocoder":
        board = Pedalboard([
            PitchShift(semitones=semitones),
            PeakFilter(cutoff_frequency_hz=eq_freq, gain_db=eq_db, q=1.0),
        ])
        buf = np.ascontiguousarray(board(buf.T, float(sr)).T, dtype=np.float32)
    else:
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"variation_mode must be 'varispeed' or 'phase_vocoder', got {variation_mode!r}.",
        )
    return buf


def harmonize_audio_impl(
    input_path: str,
    output_path: str,
    target_lufs: float = -16.0,
    sample_rate: int = 44100,
    dsp_preset: str = "clean_game",
    vst3_paths: list[str] | None = None,
    dsp_chain: list[dict[str, Any]] | None = None,
    channels: str = "preserve",
    remove_dc: bool = True,
    trim_silence: bool = False,
    silence_threshold_db: float = -50.0,
    fade_ms: float = 3.0,
    loopable: bool = False,
    loop_crossfade_ms: float = 80.0,
    true_peak_ceiling_db: float | None = None,
    bit_depth: int = 16,
    variations: int = 1,
    variation_mode: str = "varispeed",
) -> dict[str, Any]:
    in_p = Path(translate_path(input_path))
    out_p = Path(translate_path(output_path))
    if not in_p.is_file():
        raise HarmonizerError(
            FILE_NOT_FOUND,
            f"Input audio not found: {input_path}",
            details={"input_path": input_path},
        )
    if out_p.suffix.lower() not in SUPPORTED_AUDIO_FORMATS:
        raise HarmonizerError(
            UNSUPPORTED_FORMAT,
            f"Unsupported output audio format {out_p.suffix!r}",
            details={"output_path": str(out_p)},
        )

    sr = int(sample_rate)
    audio, sr = load_audio_2d(in_p, sr)
    board = build_dsp_chain(dsp_preset, dsp_chain=dsp_chain, vst3_paths=vst3_paths)
    ceiling_db = (
        float(true_peak_ceiling_db)
        if true_peak_ceiling_db is not None
        else (-2.0 if out_p.suffix.lower() == ".mp3" else -1.5)
    )

    n_vars = max(1, int(variations))
    variation_paths: list[str] = []
    primary_metrics: dict[str, Any] = {}

    for v_idx in range(n_vars):
        buf = audio.copy()
        # 1. DC removal
        if remove_dc:
            buf = _remove_dc(buf, sr)

        # 2. Silence trim with zero-crossing snap + fade
        if trim_silence:
            buf = _trim_silence(buf, sr, threshold_db=silence_threshold_db, fade_ms=fade_ms)
        elif fade_ms > 0 and not loopable:
            buf = _apply_edge_fades(buf, sr, fade_ms=min(fade_ms, 2.0))

        # 3. Channel policy
        buf = _enforce_channels(buf, channels)

        # 4. Pre-DSP in-memory LUFS gain staging
        pre_lufs = measure_lufs_in_memory(buf, sr)
        if np.isfinite(pre_lufs):
            pre_gain_db = float(np.clip(float(target_lufs) - pre_lufs, -24.0, 24.0))
            buf = buf * float(10.0 ** (pre_gain_db / 20.0))

        # 5. Pedalboard DSP chain (explicit transpose to (channels, samples) and back)
        if len(board) > 0:
            buf = np.ascontiguousarray(board(buf.T, float(sr)).T, dtype=np.float32)

        # Optional variation micro-shift before loop/limit
        if v_idx > 0:
            buf = _apply_variation(buf, sr, v_idx, variation_mode)

        # 6. Loopable equal-power crossfade (strictly AFTER reverb/delay!)
        if loopable:
            buf = _make_loopable(buf, sr, crossfade_ms=loop_crossfade_ms)

        # 7. Post-DSP LUFS trim + BrickwallLimiter + final 4x oversampled true-peak trim
        post_lufs = measure_lufs_in_memory(buf, sr)
        if np.isfinite(post_lufs):
            post_gain_db = float(np.clip(float(target_lufs) - post_lufs, -24.0, 24.0))
            buf = buf * float(10.0 ** (post_gain_db / 20.0))

        limiter = Pedalboard([BrickwallLimiter(ceiling_db=ceiling_db, true_peak=True)])
        buf = np.ascontiguousarray(limiter(buf.T, float(sr)).T, dtype=np.float32)

        measured_tp = measure_true_peak_db(buf)
        if measured_tp > ceiling_db:
            buf = buf * float(10.0 ** ((ceiling_db - measured_tp) / 20.0))

        target_file = out_p if v_idx == 0 else out_p.with_name(f"{out_p.stem}_v{v_idx:02d}{out_p.suffix}")
        _encode_audio_atomic(buf, sr, target_file, bit_depth=bit_depth)
        variation_paths.append(str(target_file))

        if v_idx == 0:
            probed = probe_audio_file(target_file)
            final_lufs = measure_lufs_in_memory(buf, sr)
            final_tp = measure_true_peak_db(buf)
            dc_off = measure_dc_offset(buf)
            primary_metrics = {
                "output_path": str(target_file),
                "sample_rate": int(probed["sample_rate"]),
                "channels": int(probed["channels"]),
                "duration_sec": round(len(buf) / float(sr), 3),
                "measured_lufs": round(final_lufs, 2),
                "true_peak_db": round(final_tp, 2),
                "dc_offset": round(dc_off, 5),
                "dsp_preset": dsp_preset,
            }

    if n_vars > 1:
        primary_metrics["variation_paths"] = variation_paths
    return primary_metrics

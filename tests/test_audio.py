from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from asset_harmonizer.audio import (
    DSP_PRESET_DESCRIPTIONS,
    harmonize_audio_impl,
    load_audio_2d,
    measure_dc_offset,
    measure_leading_silence_ms,
    measure_lufs_in_memory,
    measure_true_peak_db,
)


def _make_wav(
    path: Path,
    sr: int = 48000,
    dur: float = 0.6,
    lead_silence: float = 0.0,
    dc_bias: float = 0.0,
    channels: int = 2,
) -> None:
    n_sil = int(round(lead_silence * sr))
    n_sig = max(64, int(round(dur * sr)))
    t = np.linspace(0.0, dur, n_sig, endpoint=False, dtype=np.float32)
    wave = 0.2 * np.sin(2.0 * np.pi * 440.0 * t) + 0.08 * np.sin(2.0 * np.pi * 880.0 * t)
    sig = np.concatenate([np.zeros(n_sil, dtype=np.float32), wave]) + dc_bias
    if channels == 2:
        arr = np.stack([sig, 0.9 * sig], axis=1)
    else:
        arr = sig[:, None]
    sf.write(str(path), arr, sr, subtype="PCM_16")


def test_in_memory_lufs_short_and_true_peak_ceiling(tmp_path: Path) -> None:
    # Ultra-short 120ms percussive click (< 400ms gating block)
    src = tmp_path / "short_hit.wav"
    _make_wav(src, sr=48000, dur=0.12, dc_bias=0.12, channels=2)

    out_wav = tmp_path / "hit.wav"
    res = harmonize_audio_impl(
        input_path=str(src),
        output_path=str(out_wav),
        target_lufs=-16.0,
        sample_rate=44100,
        dsp_preset="arcade_punch",
        channels="mono",
        remove_dc=True,
        variations=3,
        variation_mode="varispeed",
    )
    assert out_wav.is_file()
    assert res["channels"] == 1
    assert res["sample_rate"] == 44100
    assert abs(res["measured_lufs"] - (-16.0)) <= 1.5
    assert res["true_peak_db"] <= -1.49
    assert res["dc_offset"] < 0.005
    assert len(res["variation_paths"]) == 3


def test_silence_trim_zero_crossing_and_loopable(tmp_path: Path) -> None:
    src = tmp_path / "padded.wav"
    _make_wav(src, sr=44100, dur=1.0, lead_silence=0.25, channels=2)

    out_trim = tmp_path / "trimmed.wav"
    harmonize_audio_impl(
        input_path=str(src),
        output_path=str(out_trim),
        dsp_preset="cave_echo",
        trim_silence=True,
        loopable=True,
        loop_crossfade_ms=60.0,
    )
    buf, sr = load_audio_2d(out_trim, 44100)
    assert measure_leading_silence_ms(buf, sr) < 15.0
    assert measure_dc_offset(buf) < 0.01
    assert float(np.max(np.abs(buf[-1] - buf[0]))) < 0.25


def test_multicodec_exports_and_custom_dsp_chain(tmp_path: Path) -> None:
    src = tmp_path / "tone.wav"
    _make_wav(src, sr=44100, dur=0.5, channels=2)

    for ext, max_tp in [(".wav", -1.5), (".flac", -1.5), (".ogg", -1.5), (".opus", -1.5), (".mp3", -2.0)]:
        out = tmp_path / f"out{ext}"
        res = harmonize_audio_impl(
            input_path=str(src),
            output_path=str(out),
            target_lufs=-16.0,
            sample_rate=48000 if ext == ".opus" else 44100,
            dsp_preset="none",
            dsp_chain=[{"plugin": "PeakFilter", "params": {"cutoff_frequency_hz": 1200.0, "gain_db": 2.0, "q": 1.0}}],
        )
        assert out.is_file()
        assert res["true_peak_db"] <= max_tp + 0.05


def test_all_dsp_presets_smoke(tmp_path: Path) -> None:
    src = tmp_path / "src.wav"
    _make_wav(src, sr=44100, dur=0.45, channels=2)
    for preset in DSP_PRESET_DESCRIPTIONS:
        out = tmp_path / f"p_{preset}.wav"
        res = harmonize_audio_impl(str(src), str(out), dsp_preset=preset)
        assert out.is_file()
        assert np.isfinite(res["measured_lufs"])

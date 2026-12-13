from __future__ import annotations

import tempfile
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pyfxr

from asset_harmonizer.audio import harmonize_audio_impl
from asset_harmonizer.errors import INVALID_PARAMETER, HarmonizerError
from asset_harmonizer.io_utils import atomic_temp_path
from asset_harmonizer.manifest import resolve_manifest
from asset_harmonizer.paths import translate_path

_PYFXR_LOCK = threading.Lock()

RETRO_PRESETS = [
    "pickup",
    "laser",
    "explosion",
    "powerup",
    "hurt",
    "jump",
    "select",
    "pluck",
    "arpeggio",
    "fanfare",
    "ui_confirm",
    "ui_cancel",
    "custom",
]


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int) -> None:
    arr = np.asarray(samples, dtype=np.int16)
    with atomic_temp_path(path) as tmp:
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(arr.tobytes())


def _render_melodic_cue(pnorm: str, overrides: dict[str, Any], sr: int) -> np.ndarray:
    if pnorm == "ui_confirm":
        notes = overrides.get("notes") or ["C5", "G5"]
        step_sec = float(overrides.get("step_sec", 0.065))
    elif pnorm == "ui_cancel":
        notes = overrides.get("notes") or ["G4", "C4"]
        step_sec = float(overrides.get("step_sec", 0.08))
    elif pnorm == "fanfare":
        notes = overrides.get("notes") or ["C5", "E5", "G5", "C6"]
        step_sec = float(overrides.get("step_sec", 0.09))
    else:  # arpeggio
        notes = overrides.get("notes") or ["C5", "E5", "G5", "B5"]
        step_sec = float(overrides.get("step_sec", 0.06))

    wave_name = str(overrides.get("wave", "square")).lower().strip()
    wt_factory = getattr(pyfxr.Wavetable, wave_name, pyfxr.Wavetable.square)
    wavetable = wt_factory()

    chunks: list[np.ndarray] = []
    for i, note in enumerate(notes):
        dur = step_sec * (1.8 if (pnorm == "fanfare" and i == len(notes) - 1) else 1.0)
        freq = float(pyfxr.note_to_hertz(note))
        sustain = max(0.01, dur - 0.035)
        snd = pyfxr.tone(
            pitch=freq,
            attack=0.005,
            decay=0.01,
            sustain=sustain,
            release=0.02,
            wavetable=wavetable,
        )
        chunks.append(np.frombuffer(bytes(snd), dtype=np.int16).copy())
    return np.concatenate(chunks) if chunks else np.zeros(int(0.1 * sr), dtype=np.int16)


def _generate_single_retro(
    pnorm: str,
    seed: int,
    duration: float | None,
    overrides: dict[str, Any],
) -> tuple[np.ndarray, int]:
    sr = int(pyfxr.SAMPLE_RATE)
    with _PYFXR_LOCK:
        pyfxr.random.seed(int(seed))
        if pnorm == "pluck":
            dur = float(duration if duration is not None else 0.5)
            pitch = overrides.get("pitch", "A4")
            release = float(overrides.get("release", 0.1))
            snd = pyfxr.pluck(duration=dur, pitch=pitch, release=release)
            samples = np.frombuffer(bytes(snd), dtype=np.int16).copy()
        elif pnorm in {"arpeggio", "fanfare", "ui_confirm", "ui_cancel"}:
            samples = _render_melodic_cue(pnorm, overrides, sr)
        elif pnorm == "custom":
            snd = pyfxr.SFX(**overrides)
            samples = np.frombuffer(bytes(snd), dtype=np.int16).copy()
        elif pnorm in {"pickup", "laser", "explosion", "powerup", "hurt", "jump", "select"}:
            base_sfx = getattr(pyfxr, pnorm)()
            if overrides:
                merged = base_sfx.as_dict()
                merged.update(overrides)
                snd = pyfxr.SFX(**merged)
            else:
                snd = base_sfx
            samples = np.frombuffer(bytes(snd), dtype=np.int16).copy()
        else:
            raise HarmonizerError(
                INVALID_PARAMETER,
                f"Unknown pyfxr preset {pnorm!r}; expected one of {RETRO_PRESETS}.",
                details={"preset": pnorm},
            )

    if duration is not None and pnorm != "pluck":
        target_n = max(1, int(round(float(duration) * sr)))
        if len(samples) > target_n:
            samples = samples[:target_n].copy()
            fade_n = min(target_n, max(8, int(0.025 * sr)))
            env = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
            samples[-fade_n:] = np.round(samples[-fade_n:] * env).astype(np.int16)
        elif len(samples) < target_n:
            samples = np.pad(samples, (0, target_n - len(samples)), mode="constant")

    return samples, sr


def generate_retro_sfx_impl(
    preset: str = "pickup",
    seed: int = 42,
    duration: float | None = None,
    custom_params: dict[str, Any] | None = None,
    output_path: str = "retro_sfx.wav",
    auto_harmonize: bool = True,
    manifest_path: str | None = None,
    variations: int = 1,
) -> dict[str, Any]:
    pnorm = preset.lower().strip()
    overrides = dict(custom_params or {})
    out_p = Path(translate_path(output_path))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    n_vars = max(1, int(variations))

    aud_cfg: dict[str, Any] = {}
    if auto_harmonize:
        _, manifest = resolve_manifest(output_path, manifest_path)
        aud_cfg = manifest.get("audio", manifest)

    results: list[dict[str, Any]] = []
    for v_idx in range(n_vars):
        v_seed = int(seed) + v_idx
        samples, sr = _generate_single_retro(pnorm, v_seed, duration, overrides)
        target_file = out_p if v_idx == 0 else out_p.with_name(f"{out_p.stem}_v{v_idx:02d}{out_p.suffix}")

        if auto_harmonize:
            with tempfile.TemporaryDirectory() as td:
                raw_wav = Path(td) / "pyfxr_raw.wav"
                _write_pcm16_wav(raw_wav, samples, sr)
                res = harmonize_audio_impl(
                    input_path=str(raw_wav),
                    output_path=str(target_file),
                    target_lufs=float(aud_cfg.get("target_lufs", -16.0)),
                    sample_rate=int(aud_cfg.get("sample_rate", 44100)),
                    dsp_preset=aud_cfg.get("dsp_preset", "clean_game"),
                    dsp_chain=aud_cfg.get("dsp_chain"),
                    vst3_paths=aud_cfg.get("vst3_paths"),
                    channels=aud_cfg.get("channels", "preserve"),
                    remove_dc=bool(aud_cfg.get("remove_dc", True)),
                    trim_silence=bool(aud_cfg.get("trim_silence", False)),
                )
            res["generator"] = f"pyfxr:{pnorm}"
            res["seed"] = v_seed
            res["auto_harmonized"] = True
            results.append(res)
        else:
            _write_pcm16_wav(target_file, samples, sr)
            results.append(
                {
                    "output_path": str(target_file),
                    "generator": f"pyfxr:{pnorm}",
                    "seed": v_seed,
                    "sample_rate": sr,
                    "duration_sec": round(len(samples) / sr, 3),
                    "auto_harmonized": False,
                }
            )

    primary = dict(results[0])
    if n_vars > 1:
        primary["variation_paths"] = [r["output_path"] for r in results]
    return primary

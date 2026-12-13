from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from asset_harmonizer.audio import _make_loopable, harmonize_audio_impl
from asset_harmonizer.errors import INVALID_PARAMETER, HarmonizerError
from asset_harmonizer.io_utils import atomic_temp_path
from asset_harmonizer.manifest import resolve_manifest
from asset_harmonizer.paths import translate_path

FOLEY_TYPES = [
    "footstep",
    "impact",
    "thud",
    "whoosh",
    "sword_swing",
    "wind",
    "click",
    "mechanical_click",
    "water_drop",
    "splash",
    "door_creak",
    "lever",
    "coin_clink",
    "card_flip",
    "paper_rustle",
    "fire_crackle",
    "rain",
    "ambient",
]

MATERIALS: dict[str, dict[str, Any]] = {
    "stone": {"modes": [260, 580, 1120, 1850], "decays": [28.0, 34.0, 42.0, 52.0], "noise_band": (700, 3600), "thud": 110.0},
    "wood": {"modes": [155, 295, 510, 880], "decays": [18.0, 22.0, 28.0, 35.0], "noise_band": (350, 2200), "thud": 90.0},
    "metal": {"modes": [520, 1140, 2190, 3680, 5120], "decays": [7.5, 9.0, 11.5, 14.0, 18.0], "noise_band": (1800, 7500), "thud": 160.0},
    "glass": {"modes": [1450, 2680, 4120, 6200], "decays": [9.0, 11.0, 14.0, 18.0], "noise_band": (2500, 9500), "thud": 240.0},
    "grass": {"modes": [120, 240], "decays": [26.0, 35.0], "noise_band": (1200, 7200), "thud": 75.0, "noise_mix": 0.85},
    "gravel": {"modes": [210, 460], "decays": [24.0, 32.0], "noise_band": (900, 8200), "thud": 85.0, "noise_mix": 0.9, "grains": 6},
    "water": {"modes": [380, 720], "decays": [18.0, 24.0], "noise_band": (600, 4500), "thud": 95.0, "noise_mix": 0.75},
    "snow": {"modes": [140, 310], "decays": [22.0, 30.0], "noise_band": (1500, 6800), "thud": 70.0, "noise_mix": 0.88},
    "flesh": {"modes": [105, 195, 340], "decays": [24.0, 30.0, 40.0], "noise_band": (250, 1600), "thud": 78.0},
}

BIOMES = ["wind", "rain", "fire", "cave", "forest"]


def _bandpass(sig: np.ndarray, low_hz: float, high_hz: float, sr: int, order: int = 2) -> np.ndarray:
    nyq = 0.5 * sr
    lo = max(20.0, min(low_hz, nyq - 100.0)) / nyq
    hi = max(lo + 0.01, min(high_hz, nyq - 50.0) / nyq)
    sos = butter(order, [lo, hi], btype="band", output="sos")
    return sosfilt(sos, sig).astype(np.float32)


def _lowpass(sig: np.ndarray, cut_hz: float, sr: int, order: int = 2) -> np.ndarray:
    nyq = 0.5 * sr
    wn = max(0.005, min(0.98, cut_hz / nyq))
    sos = butter(order, wn, btype="low", output="sos")
    return sosfilt(sos, sig).astype(np.float32)


def _swept_bandpass_noise(
    n: int,
    sr: int,
    f_curve: np.ndarray,
    q_bw_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    noise = rng.standard_normal(n).astype(np.float32)
    out = np.zeros(n, dtype=np.float32)
    hop = 256
    win_len = 512
    hann = np.hanning(win_len).astype(np.float32)
    for start in range(0, n, hop):
        end = min(n, start + win_len)
        seg = noise[start:end]
        if len(seg) < 16:
            break
        fc = float(f_curve[min(start + len(seg) // 2, n - 1)])
        bw = max(60.0, fc * q_bw_ratio)
        filtered = _bandpass(seg, fc - 0.5 * bw, fc + 0.5 * bw, sr, order=2)
        w = hann[: len(seg)]
        out[start:end] += filtered * w
    return out


def _synth_modal_hit(
    dur: float,
    sr: int,
    material: str,
    intensity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    spec = MATERIALS.get(material, MATERIALS["stone"])
    n = max(64, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)

    # Pitch-drop body thud
    f_thud = float(spec["thud"]) * float(rng.uniform(0.92, 1.08))
    thud = np.sin(2.0 * np.pi * f_thud * t * np.exp(-6.0 * t)) * np.exp(-22.0 * t)

    # Modal sinusoid bank
    modes_sig = np.zeros(n, dtype=np.float32)
    for idx, (freq, dec) in enumerate(zip(spec["modes"], spec["decays"])):
        f_jit = float(freq) * float(rng.uniform(0.94, 1.06))
        gain = (0.75 ** idx) * (0.6 + 0.4 * intensity)
        modes_sig += gain * np.sin(2.0 * np.pi * f_jit * t) * np.exp(-float(dec) * t)

    # Surface transient crunch/grains
    noise_lo, noise_hi = spec["noise_band"]
    raw_noise = rng.standard_normal(n).astype(np.float32)
    crunch = _bandpass(raw_noise, noise_lo, noise_hi, sr, order=2)
    grains = int(spec.get("grains", 0))
    if grains > 0:
        env = np.zeros(n, dtype=np.float32)
        for _ in range(grains):
            pos = int(rng.integers(0, max(1, int(n * 0.45))))
            width = max(8, int(0.012 * sr))
            g_end = min(n, pos + width)
            env[pos:g_end] += np.exp(-np.linspace(0.0, 5.0, g_end - pos, dtype=np.float32))
        crunch *= env
    else:
        crunch *= np.exp(-38.0 * t)

    n_mix = float(spec.get("noise_mix", 0.35 + 0.25 * intensity))
    sig = (1.0 - 0.5 * n_mix) * (0.65 * thud + 0.55 * modes_sig) + n_mix * crunch
    # Fast 2ms attack ramp
    atk = min(n, max(4, int(0.002 * sr)))
    sig[:atk] *= np.linspace(0.0, 1.0, atk, dtype=np.float32)
    return sig


def _synth_foley_mono(
    ftype: str,
    dur: float,
    sr: int,
    material: str,
    biome: str,
    intensity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    n = max(64, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)

    if ftype in {"footstep", "impact", "thud"}:
        d_cap = min(dur, 0.32 if ftype == "footstep" else 0.65)
        sig = _synth_modal_hit(d_cap, sr, material, intensity, rng)
        if len(sig) < n:
            sig = np.pad(sig, (0, n - len(sig)))
        return sig[:n]

    if ftype in {"whoosh", "sword_swing"}:
        f_lo = float(rng.uniform(220.0, 380.0))
        f_hi = float(rng.uniform(1600.0, 2900.0)) * (0.7 + 0.5 * intensity)
        arc = np.sin(np.pi * (t / max(1e-4, dur)) ** 0.75)
        f_curve = f_lo + (f_hi - f_lo) * arc
        sig = _swept_bandpass_noise(n, sr, f_curve, q_bw_ratio=0.55, rng=rng) * arc
        return sig

    if ftype in {"click", "mechanical_click", "lever"}:
        d_cap = min(dur, 0.14 if ftype == "lever" else 0.08)
        m = max(32, int(round(d_cap * sr)))
        tm = np.arange(m, dtype=np.float32) / float(sr)
        f1 = float(rng.uniform(1700.0, 2800.0))
        body = np.sin(2.0 * np.pi * f1 * tm) * np.exp(-95.0 * tm)
        snap = _bandpass(rng.standard_normal(m).astype(np.float32), 2000.0, 7000.0, sr) * np.exp(-120.0 * tm)
        sig = body + 0.6 * snap
        if ftype == "lever" and m > 32:
            half = m // 2
            sig[half:] += 0.65 * sig[: m - half]
        if len(sig) < n:
            sig = np.pad(sig, (0, n - len(sig)))
        return sig[:n]

    if ftype == "water_drop":
        d_cap = min(dur, 0.32)
        m = max(64, int(round(d_cap * sr)))
        tm = np.arange(m, dtype=np.float32) / float(sr)
        # Minnaert bubble rising frequency sweep
        f0 = float(rng.uniform(360.0, 560.0))
        f1 = f0 * float(rng.uniform(2.4, 3.3))
        inst_freq = f0 + (f1 - f0) * (1.0 - np.exp(-26.0 * tm))
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sr)
        sig = np.sin(phase) * np.exp(-22.0 * tm)
        if len(sig) < n:
            sig = np.pad(sig, (0, n - len(sig)))
        return sig[:n]

    if ftype == "splash":
        noise = _bandpass(rng.standard_normal(n).astype(np.float32), 500.0, 6200.0, sr)
        env = np.exp(-5.5 * t) * (1.0 - np.exp(-80.0 * t))
        bubbles = np.zeros(n, dtype=np.float32)
        for _ in range(5):
            pos = int(rng.integers(0, max(1, n // 2)))
            drop = _synth_foley_mono("water_drop", min(0.18, dur - pos / sr), sr, material, biome, intensity, rng)
            end = min(n, pos + len(drop))
            bubbles[pos:end] += 0.3 * drop[: end - pos]
        return noise * env + bubbles

    if ftype == "coin_clink":
        freqs = [2150.0, 3420.0, 4980.0]
        sig = np.zeros(n, dtype=np.float32)
        for k, f in enumerate(freqs):
            fj = f * float(rng.uniform(0.96, 1.04))
            sig += (0.7 ** k) * np.sin(2.0 * np.pi * fj * t) * np.exp(-(8.0 + 3.0 * k) * t)
        return sig

    if ftype in {"card_flip", "paper_rustle"}:
        noise = _bandpass(rng.standard_normal(n).astype(np.float32), 1600.0, 7800.0, sr)
        if ftype == "card_flip":
            env = np.sin(np.pi * np.clip(t / min(dur, 0.16), 0.0, 1.0)) * np.exp(-12.0 * t)
        else:
            mod = 0.5 + 0.5 * np.sin(2.0 * np.pi * float(rng.uniform(6.0, 11.0)) * t)
            env = mod * np.sin(np.pi * t / max(1e-4, dur))
        return noise * env

    if ftype == "door_creak":
        pulse_rate = np.linspace(float(rng.uniform(35.0, 55.0)), float(rng.uniform(18.0, 28.0)), n, dtype=np.float32)
        phase = np.cumsum(pulse_rate) / float(sr)
        saw = 2.0 * (phase - np.floor(phase + 0.5))
        creak = _bandpass(saw.astype(np.float32), 380.0, 1900.0, sr, order=3)
        env = np.sin(np.pi * t / max(1e-4, dur))
        return creak * env

    if ftype == "fire_crackle":
        bed = _lowpass(rng.standard_normal(n).astype(np.float32), 620.0, sr) * 0.45
        crackles = np.zeros(n, dtype=np.float32)
        num_pops = max(3, int(dur * (10 + 18 * intensity)))
        for _ in range(num_pops):
            pos = int(rng.integers(0, max(1, n - 64)))
            plen = min(n - pos, int(0.015 * sr))
            tp = np.arange(plen, dtype=np.float32) / float(sr)
            pop = _bandpass(rng.standard_normal(plen).astype(np.float32), 1400.0, 6500.0, sr) * np.exp(-260.0 * tp)
            crackles[pos : pos + plen] += pop * float(rng.uniform(0.4, 1.2))
        return bed + crackles

    if ftype == "rain":
        bed = _bandpass(rng.standard_normal(n).astype(np.float32), 450.0, 5200.0, sr) * 0.5
        drops = np.zeros(n, dtype=np.float32)
        num_drops = max(4, int(dur * (16 + 24 * intensity)))
        for _ in range(num_drops):
            pos = int(rng.integers(0, max(1, n - 128)))
            dlen = min(n - pos, int(0.025 * sr))
            td = np.arange(dlen, dtype=np.float32) / float(sr)
            f = float(rng.uniform(900.0, 2800.0))
            drops[pos : pos + dlen] += 0.25 * np.sin(2.0 * np.pi * f * td) * np.exp(-150.0 * td)
        return bed + drops

    if ftype in {"wind", "ambient", "ambience"}:
        b = (biome or "wind").lower().strip()
        if b == "rain":
            return _synth_foley_mono("rain", dur, sr, material, b, intensity, rng)
        if b == "fire":
            return _synth_foley_mono("fire_crackle", dur, sr, material, b, intensity, rng)
        if b == "cave":
            rumble = _lowpass(rng.standard_normal(n).astype(np.float32), 260.0, sr) * 0.65
            drip = _synth_foley_mono("water_drop", min(0.25, dur * 0.3), sr, material, b, intensity, rng)
            pos = max(0, n // 2 - len(drip) // 2)
            end = min(n, pos + len(drip))
            rumble[pos:end] += 0.35 * drip[: end - pos]
            return rumble
        if b == "forest":
            breeze = _swept_bandpass_noise(
                n,
                sr,
                320.0 + 140.0 * np.sin(2.0 * np.pi * 0.35 * t),
                q_bw_ratio=0.9,
                rng=rng,
            ) * 0.45
            chirp_pos = max(0, int(n * 0.3))
            clen = min(n - chirp_pos, int(0.18 * sr))
            if clen > 16:
                tc = np.arange(clen, dtype=np.float32) / float(sr)
                f_chirp = 2400.0 + 900.0 * np.sin(2.0 * np.pi * 12.0 * tc)
                phase = 2.0 * np.pi * np.cumsum(f_chirp) / float(sr)
                breeze[chirp_pos : chirp_pos + clen] += 0.12 * np.sin(phase) * np.sin(np.pi * tc / (clen / sr))
            return breeze
        # wind
        f_curve = 360.0 + 280.0 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.45 * t))
        return _swept_bandpass_noise(n, sr, f_curve, q_bw_ratio=0.75, rng=rng)

    raise HarmonizerError(
        INVALID_PARAMETER,
        f"Unknown foley_type {ftype!r}; expected one of {FOLEY_TYPES}.",
        details={"foley_type": ftype},
    )


def generate_foley_sfx_impl(
    foley_type: str = "impact",
    duration: float = 0.8,
    seed: int = 42,
    output_path: str = "foley_sfx.wav",
    auto_harmonize: bool = True,
    manifest_path: str | None = None,
    material: str = "stone",
    biome: str = "wind",
    intensity: float = 0.7,
    loopable: bool = False,
    variations: int = 1,
) -> dict[str, Any]:
    ftype = foley_type.lower().strip()
    mat = (material or "stone").lower().strip()
    if mat not in MATERIALS:
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"Unknown material {material!r}; expected one of {sorted(MATERIALS.keys())}.",
            details={"material": material},
        )
    bm = (biome or "wind").lower().strip()
    if bm not in BIOMES:
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"Unknown biome {biome!r}; expected one of {BIOMES}.",
            details={"biome": biome},
        )

    dur = max(0.08, float(duration))
    sr = 44100
    inten = float(np.clip(intensity, 0.0, 1.0))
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
        rng = np.random.default_rng(v_seed)
        mono = _synth_foley_mono(ftype, dur, sr, mat, bm, inten, rng)
        peak = max(float(np.max(np.abs(mono))), 1e-6)
        mono = (mono / peak * 0.85).astype(np.float32)

        # Gentle stereo micro-decorrelation for natural width
        stereo = np.stack([mono, np.roll(mono, 3) * 0.98], axis=1).astype(np.float32)
        if loopable and not auto_harmonize:
            stereo = _make_loopable(stereo, sr, crossfade_ms=80.0)

        target_file = out_p if v_idx == 0 else out_p.with_name(f"{out_p.stem}_v{v_idx:02d}{out_p.suffix}")
        if auto_harmonize:
            with tempfile.TemporaryDirectory() as td:
                raw_wav = Path(td) / "foley_raw.wav"
                sf.write(str(raw_wav), stereo, sr, subtype="FLOAT", format="WAV")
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
                    trim_silence=bool(aud_cfg.get("trim_silence", False)) if not loopable else False,
                    loopable=bool(loopable),
                )
            res["generator"] = f"synth:{ftype}"
            res["material"] = mat
            res["seed"] = v_seed
            res["auto_harmonized"] = True
            results.append(res)
        else:
            with atomic_temp_path(target_file) as tmp:
                sf.write(str(tmp), stereo, sr, subtype="PCM_16", format="WAV")
            results.append(
                {
                    "output_path": str(target_file),
                    "generator": f"synth:{ftype}",
                    "material": mat,
                    "seed": v_seed,
                    "sample_rate": sr,
                    "duration_sec": round(len(stereo) / float(sr), 3),
                    "auto_harmonized": False,
                }
            )

    primary = dict(results[0])
    if n_vars > 1:
        primary["variation_paths"] = [r["output_path"] for r in results]
    return primary

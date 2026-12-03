"""
Audio module for classroom audio analysis and participation scoring.

Uses `librosa` and `numpy` to:
1. Load classroom audio files or extract audio tracks from video files.
2. Compute frame-level energy/RMS and speech activity levels (combining adaptive
   energy gating with speech-band spectral dominance and flatness checks).
3. Convert energy, speech activity, and conversational dynamics into an
   `audio_participation_score` in [0, 100].
4. Return the score alongside a concise human-readable summary, while handling
   missing, unreadable, or silent audio gracefully without crashing.
"""

from __future__ import annotations

import argparse
import logging
import math
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Optional, Union

import librosa
import numpy as np

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".m4v", ".wmv"}


@dataclass
class AudioConfig:
    """Configuration options for classroom audio analysis."""

    target_sr: int = 16000
    frame_length: int = 2048
    hop_length: int = 512
    silence_rms_threshold: float = 0.003
    noise_floor_multiplier: float = 2.0
    speech_band_low_hz: float = 300.0
    speech_band_high_hz: float = 3400.0
    min_speech_band_ratio: float = 0.35
    max_spectral_flatness: float = 0.55
    min_segment_gap_sec: float = 0.35
    min_segment_duration_sec: float = 0.20


@dataclass(frozen=True)
class AudioMetrics:
    """Detailed acoustic and speech-activity measurements for an audio clip."""

    status: str  # "ok", "silent", "missing", or "error"
    duration_sec: float
    sample_rate: int
    mean_rms: float
    max_rms: float
    mean_rms_db: float
    active_rms: float
    speech_activity_ratio: float
    speech_activity_pct: float
    active_speech_sec: float
    speech_segments: int
    rms_variation: float


@dataclass(frozen=True)
class AudioAnalysis:
    """Full audio analysis result including detailed metrics."""

    audio_participation_score: float
    summary: str
    metrics: AudioMetrics


class AudioResult(NamedTuple):
    """Primary return value: `(audio_participation_score, summary)`."""

    audio_participation_score: float
    summary: str


def _empty_metrics(status: str, sr: int = 16000, duration_sec: float = 0.0) -> AudioMetrics:
    """Create zeroed AudioMetrics for missing, unreadable, or silent audio."""
    return AudioMetrics(
        status=status,
        duration_sec=round(float(duration_sec), 2),
        sample_rate=sr,
        mean_rms=0.0,
        max_rms=0.0,
        mean_rms_db=-120.0,
        active_rms=0.0,
        speech_activity_ratio=0.0,
        speech_activity_pct=0.0,
        active_speech_sec=0.0,
        speech_segments=0,
        rms_variation=0.0,
    )


def _find_ffmpeg() -> Optional[str]:
    """Locate an `ffmpeg` executable on PATH or via `imageio_ffmpeg` if installed."""
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _extract_audio_from_video(video_path: Path, output_wav: Path, target_sr: int) -> tuple[bool, str]:
    """
    Extract mono WAV audio from a video file.

    Returns `(success, status_reason)`. `status_reason` is `"ok"`, `"missing"`, or `"error"`.
    """
    ffmpeg_exe = _find_ffmpeg()
    if ffmpeg_exe:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "wav",
            str(output_wav),
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and output_wav.is_file() and output_wav.stat().st_size > 44:
                return True, "ok"

            stderr_lower = (proc.stderr or "").lower()
            if "does not contain any stream" in stderr_lower or "no audio" in stderr_lower:
                logger.info("Video '%s' does not contain an audio stream.", video_path)
                return False, "missing"

            logger.warning("ffmpeg failed to extract audio from '%s': %s", video_path, proc.stderr.strip())
        except Exception as exc:
            logger.warning("ffmpeg invocation failed for '%s': %s", video_path, exc)

    # Optional MoviePy fallback if ffmpeg CLI was unavailable or failed.
    try:
        from moviepy.editor import VideoFileClip  # type: ignore

        with VideoFileClip(str(video_path)) as clip:
            if clip.audio is None:
                logger.info("Video '%s' has no audio track.", video_path)
                return False, "missing"
            clip.audio.write_audiofile(
                str(output_wav),
                fps=target_sr,
                nbytes=2,
                codec="pcm_s16le",
                logger=None,
            )
        if output_wav.is_file() and output_wav.stat().st_size > 44:
            return True, "ok"
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("MoviePy audio extraction failed for '%s': %s", video_path, exc)

    return False, "error"


def load_audio(
    source: Union[str, Path, None],
    target_sr: int = 16000,
) -> tuple[Optional[np.ndarray], int, str]:
    """
    Load audio from an audio file or extract it from a video file.

    Returns `(waveform, sample_rate, status)` where `status` is `"ok"`,
    `"missing"`, or `"error"`. Never raises on missing/corrupt/silent files.
    """
    if source is None or str(source).strip() == "":
        logger.info("No audio source provided.")
        return None, target_sr, "missing"

    path = Path(source)
    if not path.is_file() or path.stat().st_size == 0:
        logger.warning("Audio/video source missing or empty: '%s'", path)
        return None, target_sr, "missing"

    is_video = path.suffix.lower() in VIDEO_EXTENSIONS

    if is_video:
        tmp_wav_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_wav_path = Path(tmp.name)

            extracted, status = _extract_audio_from_video(path, tmp_wav_path, target_sr=target_sr)
            if extracted:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    y, sr = librosa.load(str(tmp_wav_path), sr=target_sr, mono=True)
                return y, int(sr), "ok"
            if status == "missing":
                return None, target_sr, "missing"
        except Exception as exc:
            logger.warning("Failed during video audio extraction for '%s': %s", path, exc)
        finally:
            if tmp_wav_path is not None and tmp_wav_path.exists():
                try:
                    tmp_wav_path.unlink()
                except OSError:
                    pass

    # Load directly with librosa (works for audio files and as a final fallback for videos).
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y, sr = librosa.load(str(path), sr=target_sr, mono=True)
        if y is None or y.size == 0:
            return None, target_sr, "missing"
        return y, int(sr), "ok"
    except Exception as exc:
        logger.warning("Could not load audio from '%s': %s", path, exc)
        return None, target_sr, "missing" if is_video else "error"


def _count_speech_segments(
    active_mask: np.ndarray,
    frame_duration_sec: float,
    min_gap_sec: float,
    min_duration_sec: float,
) -> tuple[int, np.ndarray]:
    """
    Bridge short pauses between active frames and filter brief noise spikes.

    Returns `(segment_count, smoothed_active_mask)`.
    """
    n = len(active_mask)
    if n == 0 or not np.any(active_mask):
        return 0, active_mask

    smoothed = active_mask.copy()
    max_gap_frames = max(0, int(round(min_gap_sec / max(frame_duration_sec, 1e-6))))
    min_len_frames = max(1, int(round(min_duration_sec / max(frame_duration_sec, 1e-6))))

    # Bridge brief silent gaps inside ongoing speech.
    if max_gap_frames > 0:
        idx = 0
        while idx < n:
            if not smoothed[idx]:
                gap_start = idx
                while idx < n and not smoothed[idx]:
                    idx += 1
                gap_len = idx - gap_start
                if gap_start > 0 and idx < n and gap_len <= max_gap_frames:
                    smoothed[gap_start:idx] = True
            else:
                idx += 1

    # Remove tiny transient clicks/spikes shorter than `min_duration_sec`.
    segment_count = 0
    idx = 0
    while idx < n:
        if smoothed[idx]:
            seg_start = idx
            while idx < n and smoothed[idx]:
                idx += 1
            if (idx - seg_start) >= min_len_frames:
                segment_count += 1
            else:
                smoothed[seg_start:idx] = False
        else:
            idx += 1

    return segment_count, smoothed


def compute_audio_metrics(
    y: Optional[np.ndarray],
    sr: int,
    config: Optional[AudioConfig] = None,
) -> AudioMetrics:
    """
    Compute RMS energy and speech activity metrics from a mono or multi-channel waveform.
    """
    cfg = config or AudioConfig()
    if y is None:
        return _empty_metrics(status="missing", sr=sr)

    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim > 1:
        # Handle both (channels, samples) and (samples, channels).
        arr = np.mean(arr, axis=0 if arr.shape[0] <= arr.shape[-1] else -1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1)

    if sr <= 0 or arr.size == 0:
        return _empty_metrics(status="missing", sr=max(1, sr))

    duration_sec = float(arr.size) / float(sr)
    if duration_sec < 0.05:
        return _empty_metrics(status="silent", sr=sr, duration_sec=duration_sec)

    global_peak = float(np.max(np.abs(arr)))
    global_rms = float(np.sqrt(np.mean(arr ** 2)))
    if global_peak < 1e-6 or global_rms < 1e-6:
        return _empty_metrics(status="silent", sr=sr, duration_sec=duration_sec)

    # Ensure FFT/frame window sizes stay valid for short clips.
    frame_length = max(32, min(cfg.frame_length, arr.size))
    hop_length = max(16, min(cfg.hop_length, frame_length // 4))

    rms = librosa.feature.rms(
        y=arr,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    )[0]
    if rms.size == 0:
        return _empty_metrics(status="silent", sr=sr, duration_sec=duration_sec)

    stft_mag = np.abs(
        librosa.stft(
            arr,
            n_fft=frame_length,
            hop_length=hop_length,
            center=True,
        )
    )
    freqs = librosa.fft_frequencies(sr=sr, n_fft=frame_length)
    speech_band = (freqs >= cfg.speech_band_low_hz) & (freqs <= cfg.speech_band_high_hz)

    power_spec = stft_mag ** 2
    total_power = np.sum(power_spec, axis=0) + 1e-12
    speech_power = np.sum(power_spec[speech_band, :], axis=0) if np.any(speech_band) else total_power
    speech_band_ratio = speech_power / total_power

    flatness = librosa.feature.spectral_flatness(S=stft_mag + 1e-12)[0]

    # Align frame counts across descriptors in case of rounding differences.
    n_frames = min(rms.size, speech_band_ratio.size, flatness.size)
    rms = rms[:n_frames]
    speech_band_ratio = speech_band_ratio[:n_frames]
    flatness = flatness[:n_frames]

    # Adaptive energy floor distinguishes vocal bursts from steady background hum.
    noise_floor = float(np.percentile(rms, 10))
    energy_threshold = max(cfg.silence_rms_threshold, noise_floor * cfg.noise_floor_multiplier)

    raw_active = (
        (rms >= energy_threshold)
        & (speech_band_ratio >= cfg.min_speech_band_ratio)
        & (flatness <= cfg.max_spectral_flatness)
    )

    frame_duration_sec = float(hop_length) / float(sr)
    speech_segments, active_mask = _count_speech_segments(
        raw_active,
        frame_duration_sec=frame_duration_sec,
        min_gap_sec=cfg.min_segment_gap_sec,
        min_duration_sec=cfg.min_segment_duration_sec,
    )

    mean_rms = float(np.mean(rms))
    max_rms = float(np.max(rms))
    mean_rms_db = float(librosa.amplitude_to_db(np.array([mean_rms]), ref=1.0, amin=1e-6)[0])

    speech_activity_ratio = float(np.mean(active_mask)) if n_frames > 0 else 0.0
    speech_activity_pct = speech_activity_ratio * 100.0
    active_speech_sec = speech_activity_ratio * duration_sec

    if np.any(active_mask):
        active_rms_vals = rms[active_mask]
        active_rms = float(np.mean(active_rms_vals))
        rms_variation = float(np.std(active_rms_vals) / (active_rms + 1e-8))
    else:
        active_rms = 0.0
        rms_variation = 0.0

    status = "silent" if (max_rms < cfg.silence_rms_threshold and speech_activity_ratio == 0.0) else "ok"

    return AudioMetrics(
        status=status,
        duration_sec=round(duration_sec, 2),
        sample_rate=sr,
        mean_rms=round(mean_rms, 6),
        max_rms=round(max_rms, 6),
        mean_rms_db=round(mean_rms_db, 2),
        active_rms=round(active_rms, 6),
        speech_activity_ratio=round(speech_activity_ratio, 4),
        speech_activity_pct=round(speech_activity_pct, 2),
        active_speech_sec=round(active_speech_sec, 2),
        speech_segments=int(speech_segments),
        rms_variation=round(rms_variation, 4),
    )


def calculate_audio_participation_score(metrics: AudioMetrics) -> float:
    """
    Convert audio energy/RMS and speech activity metrics into a 0–100 participation score.

    Weights:
    - 55% Speech activity coverage (saturating curve around ~60–70% active speech)
    - 30% Active vocal energy in dBFS (gated by detected speech presence)
    - 15% Conversational/dynamic variation (turns per minute + RMS dynamics)
    """
    if metrics.status in {"missing", "error", "silent"} or metrics.duration_sec <= 0.0:
        return 0.0

    if metrics.speech_activity_ratio <= 0.0 or metrics.active_rms <= 0.0:
        return 0.0

    # 1. Speech coverage component (0..1): saturates smoothly for active classroom discussion.
    speech_component = 1.0 - math.exp(-metrics.speech_activity_ratio / 0.35)
    speech_component = float(np.clip(speech_component / (1.0 - math.exp(-1.0 / 0.35)), 0.0, 1.0))

    # 2. Energy component (0..1): maps active RMS [-50 dBFS, -14 dBFS] -> [0, 1].
    active_db = 20.0 * math.log10(max(metrics.active_rms, 1e-6))
    energy_component = float(np.clip((active_db - (-50.0)) / 36.0, 0.0, 1.0))

    # 3. Conversational dynamics component (0..1): rewards turn-taking and vocal expression.
    turns_per_min = (metrics.speech_segments / max(metrics.duration_sec, 1.0)) * 60.0
    turn_factor = float(np.clip(turns_per_min / 12.0, 0.0, 1.0))
    dynamic_factor = float(np.clip(metrics.rms_variation / 0.65, 0.0, 1.0))
    dynamics_component = 0.6 * turn_factor + 0.4 * dynamic_factor

    raw_score = 100.0 * (
        0.55 * speech_component
        + 0.30 * energy_component
        + 0.15 * dynamics_component
    )
    return round(float(np.clip(raw_score, 0.0, 100.0)), 2)


def format_audio_summary(score: float, metrics: AudioMetrics) -> str:
    """Generate a concise human-readable summary of classroom audio activity."""
    if metrics.status == "missing":
        return "No audio stream found or source file is missing/empty; audio participation score is 0.0."
    if metrics.status == "error":
        return "Audio could not be decoded cleanly; audio participation score is 0.0."
    if metrics.status == "silent":
        return (
            f"Silent audio over {metrics.duration_sec:.1f}s "
            f"(mean RMS: {metrics.mean_rms:.4f}, speech activity: 0.0%). "
            "No vocal participation detected."
        )

    if score >= 70.0:
        level = "High"
    elif score >= 35.0:
        level = "Moderate"
    elif score > 0.0:
        level = "Low"
    else:
        level = "Minimal"

    if metrics.speech_activity_pct <= 0.0:
        return (
            f"Minimal vocal activity over {metrics.duration_sec:.1f}s "
            f"(mean RMS: {metrics.mean_rms:.4f}, {metrics.mean_rms_db:.1f} dBFS): "
            "background sound only, no clear speech segments detected."
        )

    return (
        f"{level} classroom audio activity over {metrics.duration_sec:.1f}s: "
        f"{metrics.speech_activity_pct:.1f}% speech activity "
        f"({metrics.active_speech_sec:.1f}s across {metrics.speech_segments} speech segment(s)), "
        f"mean RMS {metrics.mean_rms:.4f} ({metrics.mean_rms_db:.1f} dBFS)."
    )


class AudioAnalyzer:
    """Modular analyzer for classroom audio and video audio-track participation."""

    def __init__(self, config: Optional[AudioConfig] = None) -> None:
        self.config = config or AudioConfig()

    def analyze_array(self, waveform: Optional[np.ndarray], sample_rate: int) -> AudioAnalysis:
        """Analyze an in-memory waveform array and return full `AudioAnalysis`."""
        metrics = compute_audio_metrics(waveform, sr=sample_rate, config=self.config)
        score = calculate_audio_participation_score(metrics)
        summary = format_audio_summary(score, metrics)
        return AudioAnalysis(
            audio_participation_score=score,
            summary=summary,
            metrics=metrics,
        )

    def analyze_detailed(self, source: Union[str, Path, None]) -> AudioAnalysis:
        """Load audio (or extract from video) and return full `AudioAnalysis`."""
        waveform, sr, load_status = load_audio(source, target_sr=self.config.target_sr)
        if waveform is None:
            metrics = _empty_metrics(status=load_status, sr=sr)
            summary = format_audio_summary(0.0, metrics)
            return AudioAnalysis(
                audio_participation_score=0.0,
                summary=summary,
                metrics=metrics,
            )
        return self.analyze_array(waveform, sample_rate=sr)

    def analyze(self, source: Union[str, Path, None]) -> AudioResult:
        """
        Analyze an audio or video file and return `AudioResult(audio_participation_score, summary)`.
        """
        detailed = self.analyze_detailed(source)
        return AudioResult(
            audio_participation_score=detailed.audio_participation_score,
            summary=detailed.summary,
        )


def analyze_audio(
    source: Union[str, Path, None],
    **config_overrides,
) -> AudioResult:
    """
    Convenience entry point to score classroom audio activity.

    Returns:
        AudioResult(audio_participation_score, summary)
    """
    config = AudioConfig(**config_overrides) if config_overrides else AudioConfig()
    return AudioAnalyzer(config=config).analyze(source)


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze classroom audio or video audio track using librosa and numpy."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to an audio file (e.g. .wav, .mp3) or video file (e.g. .mp4).",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=16000,
        help="Target sample rate in Hz (default: 16000).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_cli_args()
    analysis = AudioAnalyzer(AudioConfig(target_sr=args.sr)).analyze_detailed(args.source)
    print(f"Audio Participation Score: {analysis.audio_participation_score:.2f} / 100")
    print(f"Summary: {analysis.summary}")

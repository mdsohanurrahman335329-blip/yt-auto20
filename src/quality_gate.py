"""Fail-closed technical validation for videos before storage or publishing."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

_RESULT_CACHE: Dict[tuple, Dict[str, Any]] = {}


def _visual_scan(
    path: Path,
    duration_seconds: float,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Decode the full video and scan a downsampled stream for black/frozen intervals."""
    result: Dict[str, Any] = {"ok": False, "errors": [], "details": {}}
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        result["errors"].append("ffmpeg is required for black/freeze/decode checks")
        return result

    qc_cfg = config.get("quality_control") if isinstance(config.get("quality_control"), dict) else {}
    visual_cfg = qc_cfg.get("visual_scan") if isinstance(qc_cfg.get("visual_scan"), dict) else {}
    fps = max(1, min(4, int(visual_cfg.get("sample_fps") or 2)))
    scale_width = max(160, min(640, int(visual_cfg.get("scale_width") or 320)))
    black_seconds = max(0.5, float(visual_cfg.get("black_min_seconds") or 1.5))
    black_pixel_threshold = max(0.01, min(0.50, float(visual_cfg.get("black_pixel_threshold") or 0.10)))
    freeze_seconds = max(2.0, float(visual_cfg.get("freeze_min_seconds") or 8.0))
    freeze_noise_db = str(visual_cfg.get("freeze_noise_db") or "-50dB")
    filter_chain = (
        f"fps={fps},scale={scale_width}:-2:flags=area,format=gray,"
        f"blackdetect=d={black_seconds:.3f}:pix_th={black_pixel_threshold:.3f},"
        f"freezedetect=n={freeze_noise_db}:d={freeze_seconds:.3f}"
    )
    command = [
        ffmpeg, "-hide_banner", "-nostats", "-loglevel", "info", "-xerror",
        "-err_detect", "explode", "-i", str(path), "-map", "0:v:0",
        "-vf", filter_chain, "-an", "-f", "null", "-",
    ]
    try:
        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=max(180, int(duration_seconds * 2.5)),
            check=False,
        )
    except Exception as exc:
        result["errors"].append(f"visual/decode scan failed to run: {exc}")
        return result

    log_text = f"{process.stderr or ''}\n{process.stdout or ''}"
    black_intervals: List[Dict[str, float]] = []
    for match in re.finditer(
        r"black_start:\s*([\d.]+)\s+black_end:\s*([\d.]+)\s+black_duration:\s*([\d.]+)",
        log_text,
        flags=re.IGNORECASE,
    ):
        start, end, length = (float(value) for value in match.groups())
        black_intervals.append({"start_seconds": start, "end_seconds": end, "duration_seconds": length})

    freeze_starts = list(re.finditer(r"freeze_start:\s*([\d.]+)", log_text, flags=re.IGNORECASE))
    freeze_intervals: List[Dict[str, float]] = []
    for index, match in enumerate(freeze_starts):
        start = float(match.group(1))
        next_start = freeze_starts[index + 1].start() if index + 1 < len(freeze_starts) else len(log_text)
        segment = log_text[match.end():next_start]
        end_match = re.search(r"freeze_end:\s*([\d.]+)", segment, flags=re.IGNORECASE)
        if end_match:
            end = float(end_match.group(1))
        else:
            duration_match = re.search(r"freeze_duration:\s*([\d.]+)", segment, flags=re.IGNORECASE)
            end = start + float(duration_match.group(1)) if duration_match else duration_seconds
        if end > start:
            freeze_intervals.append({"start_seconds": start, "end_seconds": end, "duration_seconds": end - start})

    details = {
        "sample_fps": fps,
        "scan_width": scale_width,
        "black_threshold_seconds": black_seconds,
        "freeze_threshold_seconds": freeze_seconds,
        "decode_return_code": process.returncode,
        "black_intervals": black_intervals,
        "freeze_intervals": freeze_intervals,
    }
    result["details"] = details

    if process.returncode != 0:
        result["errors"].append("FFmpeg found an undecodable/corrupt video frame or could not complete the visual scan")
    if black_intervals:
        longest_black = max(item["duration_seconds"] for item in black_intervals)
        details["longest_black_seconds"] = round(longest_black, 3)
        result["errors"].append(f"black-frame interval detected ({longest_black:.2f}s)")
    if freeze_intervals:
        longest_freeze = max(item["duration_seconds"] for item in freeze_intervals)
        details["longest_freeze_seconds"] = round(longest_freeze, 3)
        result["errors"].append(f"frozen-frame interval detected ({longest_freeze:.2f}s)")
    result["ok"] = not result["errors"]
    return result


def validate_video(
    video_path: str,
    profile: str = "long",
    config: Optional[Dict[str, Any]] = None,
    min_duration_seconds: Optional[float] = None,
    max_duration_seconds: Optional[float] = None,
    min_audio_db: float = -60.0,
) -> Dict[str, Any]:
    """Check MP4 streams, duration, resolution, audio, decode integrity, black frames and freezes.

    This is deterministic technical QC only. It does not prove factual accuracy,
    voice intelligibility, visual relevance, or copyright/license clearance.
    """
    result: Dict[str, Any] = {"ok": False, "errors": [], "details": {}}
    errors = result["errors"]
    details = result["details"]
    path = Path(video_path) if video_path else None

    if path is None or not path.is_file():
        errors.append("video file is missing")
        return result
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        errors.append(f"video file cannot be read: {exc}")
        return result
    details["file_size_bytes"] = file_size
    if file_size < 1024:
        errors.append("video file is empty or too small")
        return result

    is_short = str(profile or "long").strip().lower() in {"short", "reel"}
    config = config if isinstance(config, dict) else {}
    documentary = config.get("documentary") if isinstance(config.get("documentary"), dict) else {}
    if min_duration_seconds is None:
        min_duration_seconds = 20.0 if is_short else float(documentary.get("min_duration_seconds") or 480.0)
    if max_duration_seconds is None:
        max_duration_seconds = 58.0 if is_short else float(documentary.get("max_duration_seconds") or 720.0)
    qc_cfg = config.get("quality_control") if isinstance(config.get("quality_control"), dict) else {}
    visual_cfg = qc_cfg.get("visual_scan") if isinstance(qc_cfg.get("visual_scan"), dict) else {}
    visual_enabled = bool(visual_cfg.get("enabled", True))
    cache_key = (
        str(path.resolve()), file_size, path.stat().st_mtime_ns, is_short,
        float(min_duration_seconds), float(max_duration_seconds), float(min_audio_db),
        visual_enabled, repr(sorted(visual_cfg.items())),
    )
    cached = _RESULT_CACHE.get(cache_key)
    if cached is not None:
        return {"ok": cached["ok"], "errors": list(cached["errors"]), "details": dict(cached["details"])}

    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        errors.append("ffprobe and ffmpeg are required for quality validation")
        return result

    try:
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except Exception as exc:
        errors.append(f"ffprobe failed: {exc}")
        return result
    if probe.returncode != 0:
        errors.append("ffprobe could not read the video")
        return result
    try:
        media = json.loads(probe.stdout or "{}")
    except (TypeError, ValueError):
        errors.append("ffprobe returned invalid JSON")
        return result

    streams = media.get("streams") if isinstance(media, dict) else None
    streams = streams if isinstance(streams, list) else []
    format_name = str(((media.get("format") or {}).get("format_name")) or "").lower()
    details["container"] = format_name
    if "mp4" not in format_name:
        errors.append("container is not recognized as MP4")
    video_stream = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    audio_stream = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    if not video_stream:
        errors.append("video stream is missing")
    if not audio_stream:
        errors.append("audio stream is missing")
    if not video_stream or not audio_stream:
        return result

    try:
        duration = float((media.get("format") or {}).get("duration"))
    except (TypeError, ValueError):
        duration = math.nan
    if not math.isfinite(duration) or duration <= 0:
        errors.append("video duration is invalid")
    details["duration_seconds"] = duration if math.isfinite(duration) else None

    try:
        width = int(video_stream.get("width") or 0)
        height = int(video_stream.get("height") or 0)
    except (TypeError, ValueError):
        width, height = 0, 0
    details.update({
        "video_codec": str(video_stream.get("codec_name") or ""),
        "audio_codec": str(audio_stream.get("codec_name") or ""),
        "width": width,
        "height": height,
    })
    if str(video_stream.get("codec_name") or "").lower() != "h264":
        errors.append("video codec must be H.264")
    if str(audio_stream.get("codec_name") or "").lower() != "aac":
        errors.append("audio codec must be AAC")

    details["profile"] = "short" if is_short else "long"
    details["duration_limits_seconds"] = [float(min_duration_seconds), float(max_duration_seconds)]
    if math.isfinite(duration) and not (float(min_duration_seconds) <= duration <= float(max_duration_seconds)):
        errors.append(
            f"duration {duration:.2f}s is outside the {float(min_duration_seconds):.0f}–{float(max_duration_seconds):.0f}s profile"
        )
    if is_short:
        if width < 720 or height < 1280 or height <= width:
            errors.append("Short/Reel must be portrait and at least 720x1280")
    elif width < 1280 or height < 720 or width <= height:
        errors.append("documentary must be landscape and at least 1280x720")

    try:
        audio_check = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", str(path), "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True, text=True, timeout=max(120, int(duration * 1.5)), check=False,
        )
    except Exception as exc:
        errors.append(f"audio level check failed: {exc}")
        return result
    audio_log = f"{audio_check.stderr or ''}\n{audio_check.stdout or ''}"
    match = re.search(r"max_volume:\s*(-?inf|[-+]?\d+(?:\.\d+)?)\s*dB", audio_log, flags=re.IGNORECASE)
    if audio_check.returncode != 0:
        errors.append("FFmpeg could not analyze the audio stream")
    elif not match:
        errors.append("audio level could not be measured")
    elif match.group(1).lower() in {"-inf", "inf"}:
        details["audio_max_db"] = match.group(1).lower()
        errors.append("audio stream is silent")
    else:
        max_db = float(match.group(1))
        details["audio_max_db"] = max_db
        if max_db < float(min_audio_db):
            errors.append(f"audio peak {max_db:.1f}dB is below the {float(min_audio_db):.1f}dB minimum")
        if max_db >= -0.1:
            errors.append(f"audio peak {max_db:.1f}dB leaves no digital headroom and may clip")

    if visual_enabled and math.isfinite(duration):
        visual_result = _visual_scan(path, duration, config)
        details["visual_scan"] = visual_result.get("details", {})
        errors.extend(visual_result.get("errors", []))

    result["ok"] = not errors
    if len(_RESULT_CACHE) >= 128:
        _RESULT_CACHE.pop(next(iter(_RESULT_CACHE)))
    _RESULT_CACHE[cache_key] = {"ok": result["ok"], "errors": list(errors), "details": dict(details)}
    return result

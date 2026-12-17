"""Fail-closed technical validation for videos before storage or publishing."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

_RESULT_CACHE: Dict[tuple, Dict[str, Any]] = {}


def validate_video(
    video_path: str,
    profile: str = "long",
    config: Optional[Dict[str, Any]] = None,
    min_duration_seconds: Optional[float] = None,
    max_duration_seconds: Optional[float] = None,
    min_audio_db: float = -60.0,
) -> Dict[str, Any]:
    """Check that an MP4 is probeable, has expected streams, and is not silent.

    This is a technical media check only. It does not verify narration against
    the script, factual accuracy, visual relevance, or copyright/license rights.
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
    cache_key = (
        str(path.resolve()), file_size, path.stat().st_mtime_ns, is_short,
        float(min_duration_seconds), float(max_duration_seconds), float(min_audio_db),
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
            [
                ffprobe,
                "-v", "error",
                "-show_streams",
                "-show_format",
                "-of", "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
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
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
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
    details.update(
        {
            "video_codec": str(video_stream.get("codec_name") or ""),
            "audio_codec": str(audio_stream.get("codec_name") or ""),
            "width": width,
            "height": height,
        }
    )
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
            [
                ffmpeg,
                "-hide_banner",
                "-i", str(path),
                "-map", "0:a:0",
                "-af", "volumedetect",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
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

    result["ok"] = not errors
    if len(_RESULT_CACHE) >= 128:
        _RESULT_CACHE.pop(next(iter(_RESULT_CACHE)))
    _RESULT_CACHE[cache_key] = {"ok": result["ok"], "errors": list(errors), "details": dict(details)}
    return result

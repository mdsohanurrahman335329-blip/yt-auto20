"""Deterministic evidence, rights-provenance, and subtitle package checks."""

from __future__ import annotations

import hashlib
import json
import os
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.research import validate_cited_plan, validate_research_packet

_TIME_RE = re.compile(r"^(\d{2,}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2,}:\d{2}:\d{2}[,.]\d{3})")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _load_json(value: Any) -> Any:
    if isinstance(value, dict):
        return value
    if isinstance(value, (str, Path)):
        try:
            return json.loads(Path(value).read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
    return None


def _to_seconds(value: str) -> Optional[float]:
    normalized = value.replace(",", ".")
    try:
        hours, minutes, seconds = normalized.split(":")
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    except (ValueError, TypeError):
        return None


def _timestamp(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},{millis:03d}"


def _caption_chunks(sentence: str, max_words: int = 12) -> List[str]:
    words = sentence.split()
    chunks: List[str] = []
    while words:
        chunk = words[:max_words]
        words = words[max_words:]
        chunks.append(" ".join(chunk))
    return chunks


def write_srt(
    plan: Dict[str, Any],
    scene_durations: Sequence[float],
    output_path: str | Path,
    scene_cues: Optional[Sequence[Sequence[Dict[str, Any]]]] = None,
    scene_offsets: Optional[Sequence[float]] = None,
) -> str:
    """Write captions using TTS word boundaries when available, otherwise measured-duration estimates."""
    cues: List[Tuple[float, float, str]] = []
    cursor = 0.0
    scenes = plan.get("scenes") if isinstance(plan.get("scenes"), list) else []
    for index, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            continue
        try:
            duration = max(0.1, float(scene_durations[index]))
        except (IndexError, TypeError, ValueError):
            duration = max(0.1, float(scene.get("duration_seconds") or 1))
        try:
            scene_start = max(0.0, float(scene_offsets[index])) if scene_offsets is not None else cursor
        except (IndexError, TypeError, ValueError):
            scene_start = cursor
        exact: List[Tuple[float, float, str]] = []
        if scene_cues is not None and index < len(scene_cues):
            for cue in scene_cues[index] or []:
                if str(cue.get("timing_method") or "") not in {"edge_tts_word_boundary", "edge_tts_sentence_boundary"}:
                    continue
                try:
                    start = max(0.0, float(cue.get("start_seconds")))
                    end = min(duration, float(cue.get("end_seconds")))
                except (TypeError, ValueError):
                    continue
                cue_text = " ".join(str(cue.get("text") or "").split())
                if cue_text and end > start:
                    exact.append((scene_start + start, scene_start + end, cue_text))
        if exact:
            cues.extend(exact)
            cursor = scene_start + duration
            continue
        text = " ".join(str(scene.get("narration") or "").split())
        sentences = [part.strip() for part in _SENTENCE_RE.split(text) if part.strip()] or ([text] if text else [])
        total_words = max(1, len(text.split()))
        max_words = max(1, min(12, int(6.0 * total_words / duration)))
        chunks = [chunk for sentence in sentences for chunk in _caption_chunks(sentence, max_words=max_words)]
        weights = [max(1, len(chunk.split())) for chunk in chunks]
        total_weight = max(1, sum(weights))
        local = 0.0
        for chunk, weight in zip(chunks, weights):
            start = scene_start + duration * local / total_weight
            local += weight
            end = scene_start + duration * local / total_weight
            cues.append((start, max(start + 0.25, end), chunk))
        cursor = scene_start + duration
    cues.sort(key=lambda cue: (cue[0], cue[1]))
    for index in range(len(cues) - 1):
        start, end, text = cues[index]
        next_start, next_end, next_text = cues[index + 1]
        if next_start < end:
            boundary = (end + next_start) / 2.0
            if boundary - start >= 0.30 and next_end - boundary >= 0.30:
                cues[index] = (start, boundary, text)
                cues[index + 1] = (boundary, next_end, next_text)
            elif next_end - end >= 0.30:
                cues[index + 1] = (end, next_end, next_text)
            elif next_start - start >= 0.30:
                cues[index] = (start, next_start, text)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    parts: List[str] = []
    for cue_no, (start, end, text) in enumerate(cues, 1):
        parts.append(f"{cue_no}\n{_timestamp(start)} --> {_timestamp(end)}\n{text}\n")
    target.write_text("\n".join(parts), encoding="utf-8")
    return str(target)


def validate_subtitle_file(path: Any, expected_duration: Optional[float] = None) -> Dict[str, Any]:
    errors: List[str] = []
    target = Path(str(path or "")) if path else None
    if target is None or not target.is_file():
        return {"ok": False, "errors": ["subtitle file is missing"], "cue_count": 0}
    try:
        text = target.read_text(encoding="utf-8-sig")
    except OSError as exc:
        return {"ok": False, "errors": [f"subtitle file cannot be read: {exc}"], "cue_count": 0}
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if target.suffix.lower() == ".vtt":
        if not lines or lines[0].strip() != "WEBVTT":
            errors.append("VTT header is missing")
        lines = lines[1:]
    cues: List[tuple[float, float, str]] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue
        if line.isdigit():
            idx += 1
            if idx >= len(lines):
                errors.append("subtitle cue has no time interval")
                break
            line = lines[idx].strip()
        match = _TIME_RE.match(line)
        if not match:
            errors.append(f"invalid subtitle timing near line {idx + 1}")
            idx += 1
            continue
        start = _to_seconds(match.group(1))
        end = _to_seconds(match.group(2))
        idx += 1
        body: List[str] = []
        while idx < len(lines) and lines[idx].strip():
            body.append(lines[idx].strip())
            idx += 1
        if start is None or end is None or end <= start:
            errors.append("subtitle cue has invalid start/end times")
        elif not " ".join(body).strip():
            errors.append("subtitle cue has empty text")
        else:
            cues.append((start, end, " ".join(body)))
    if not cues:
        errors.append("subtitle file contains no valid cues")
    for previous, current in zip(cues, cues[1:]):
        if current[0] < previous[0] - 0.05:
            errors.append("subtitle cues are not in chronological order")
            break
        if current[0] < previous[1] - 0.08:
            errors.append("subtitle cues overlap")
            break
    for start, end, body in cues:
        cue_duration = end - start
        words = len(body.split())
        if cue_duration < 0.30:
            errors.append("subtitle cue is too brief to read")
            break
        if cue_duration > 8.0:
            errors.append("subtitle cue remains on screen too long")
            break
        if words / max(0.1, cue_duration) > 4.5:
            errors.append("subtitle reading speed exceeds 4.5 words per second")
            break
        if len(body) > 84:
            errors.append("subtitle cue exceeds 84 characters")
            break
    if expected_duration is not None and cues:
        try:
            limit = float(expected_duration) + 2.0
            if cues[-1][1] > limit:
                errors.append("subtitle cue extends beyond video duration")
        except (TypeError, ValueError):
            errors.append("expected video duration is invalid")
    return {"ok": not errors, "errors": errors, "cue_count": len(cues)}


def _license_family(asset: Dict[str, Any]) -> str:
    family = str(asset.get("license_family") or "").strip().lower().replace(" ", "_")
    if family:
        return family
    raw = f"{asset.get('license_name') or ''} {asset.get('license_url') or ''}".lower()
    if "pexels.com/license" in raw:
        return "pexels"
    if "pixabay.com/service/license" in raw:
        return "pixabay"
    if "creativecommons.org/publicdomain/zero" in raw or re.search(r"\bcc0\b", raw):
        return "cc0"
    if "creativecommons.org/licenses/by-sa/" in raw:
        return "cc_by_sa"
    if "creativecommons.org/licenses/by/" in raw:
        return "cc_by"
    if "public domain" in raw or "publicdomain/mark" in raw:
        return "public_domain"
    return "unknown"


def validate_rights_manifest(manifest: Any, plan: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    errors: List[str] = []
    parsed = _load_json(manifest)
    assets = parsed.get("assets") if isinstance(parsed, dict) else None
    assets = [a for a in assets if isinstance(a, dict)] if isinstance(assets, list) else []
    if not isinstance(parsed, dict):
        return {"ok": False, "errors": ["rights manifest is missing or invalid"], "asset_count": 0}
    allowed = {"pexels", "pixabay", "cc0", "public_domain", "cc_by", "cc_by_sa"}
    scene_asset_ids: set[str] = set()
    for index, asset in enumerate(assets, 1):
        family = _license_family(asset)
        detected_family = _license_family({"license_name": asset.get("license_name"), "license_url": asset.get("license_url")})
        required = {
            "asset_id": asset.get("asset_id"),
            "scene_id": asset.get("scene_id"),
            "source_url": asset.get("source_url"),
            "license_url": asset.get("license_url"),
            "license_name": asset.get("license_name"),
            "sha256": asset.get("sha256"),
            "local_path": asset.get("local_path"),
        }
        missing = [key for key, value in required.items() if not str(value or "").strip()]
        if missing:
            errors.append(f"asset {index} missing provenance fields: {', '.join(missing)}")
        if not str(asset.get("source_url") or "").startswith("https://") or not str(asset.get("license_url") or "").startswith("https://"):
            errors.append(f"asset {asset.get('asset_id') or index} has a non-HTTPS provenance URL")
        if family not in allowed:
            errors.append(f"asset {asset.get('asset_id') or index} has unsupported/unknown license family '{family}'")
        if detected_family == "unknown" or family != detected_family:
            errors.append(f"asset {asset.get('asset_id') or index} license family does not match its recorded license name/URL")
        if asset.get("rights_status") != "license_recorded":
            errors.append(f"asset {asset.get('asset_id') or index} is not marked as license_recorded")
        if family in {"cc_by", "cc_by_sa"} and not str(asset.get("creator") or asset.get("attribution") or "").strip():
            errors.append(f"asset {asset.get('asset_id') or index} requires creator attribution")
        local_path = Path(str(asset.get("local_path") or ""))
        if local_path.is_file():
            digest = hashlib.sha256(local_path.read_bytes()).hexdigest()
            if digest != str(asset.get("sha256") or "").lower():
                errors.append(f"asset {asset.get('asset_id') or index} file hash does not match manifest")
        else:
            errors.append(f"asset {asset.get('asset_id') or index} local file is missing")
        if asset.get("scene_id"):
            scene_asset_ids.add(str(asset.get("scene_id")))
    if plan:
        broll_scenes = [
            scene for scene in (plan.get("scenes") or [])
            if isinstance(scene, dict) and str(scene.get("visual_mode") or "").lower() in {"broll", "stock", "archive"}
        ]
        if broll_scenes and not assets:
            errors.append("rights manifest contains no licensed visual assets")
        for index, scene in enumerate(plan.get("scenes") or [], 1):
            if not isinstance(scene, dict):
                continue
            mode = str(scene.get("visual_mode") or "").lower()
            scene_id = str(scene.get("scene_number") or index)
            if mode in {"broll", "stock", "archive"} and scene_id not in scene_asset_ids:
                errors.append(f"B-roll scene {scene_id} has no rights-manifest asset")
    return {"ok": not errors, "errors": errors, "asset_count": len(assets)}


def _min_moving_footage_ratio(default: float = 0.4) -> float:
    """Share of Long scenes that must carry verified moving footage (config documentary.min_moving_footage_ratio)."""
    try:
        value = float(os.environ.get("MIN_MOVING_FOOTAGE_RATIO", default))
    except (TypeError, ValueError):
        return default
    return value if 0.0 <= value <= 1.0 else default


def validate_moving_footage_coverage(
    plan: Any,
    rights_manifest: Any,
    profile: str = "long",
    minimum_ratio: float = 0.4,
) -> Dict[str, Any]:
    """Require a meaningful share of Long scenes to use verified moving footage, not cards or stills."""
    if str(profile or "long").lower() in {"short", "reel"}:
        return {"ok": True, "errors": [], "skipped": True, "reason": "Shorts inherit the selected Long excerpt"}
    if not isinstance(plan, dict):
        return {"ok": False, "errors": ["moving-footage coverage requires a documentary plan"], "scene_count": 0}
    scenes = [scene for scene in (plan.get("scenes") or []) if isinstance(scene, dict)]
    if not scenes:
        return {"ok": False, "errors": ["Long plan has no scenes for moving-footage coverage"], "scene_count": 0}

    parsed = _load_json(rights_manifest)
    assets = parsed.get("assets") if isinstance(parsed, dict) else None
    assets = [asset for asset in assets if isinstance(asset, dict)] if isinstance(assets, list) else []
    broll_scene_ids = {
        str(scene.get("scene_number") or index)
        for index, scene in enumerate(scenes, 1)
        if str(scene.get("visual_mode") or "").lower() in {"broll", "stock", "archive"}
    }
    moving_scene_ids = {
        str(asset.get("scene_id"))
        for asset in assets
        if str(asset.get("media_type") or "").lower() == "video"
        and asset.get("rights_status") == "license_recorded"
        and str(asset.get("scene_id") or "") in broll_scene_ids
    }
    used_scene_ids = {
        str(scene.get("scene_number") or index)
        for index, scene in enumerate(scenes, 1)
    }
    covered_count = len(moving_scene_ids & used_scene_ids)
    scene_count = len(scenes)
    ratio = covered_count / scene_count
    required_count = math.ceil(scene_count * max(0.0, min(1.0, float(minimum_ratio))))
    errors: List[str] = []
    if covered_count < required_count:
        errors.append(
            f"moving-footage coverage is {covered_count}/{scene_count} scenes ({ratio:.0%}); "
            f"at least {required_count}/{scene_count} verified video scenes are required"
        )
    return {
        "ok": not errors,
        "errors": errors,
        "scene_count": scene_count,
        "video_scene_count": covered_count,
        "video_scene_ratio": round(ratio, 3),
        "required_video_scene_count": required_count,
    }


def validate_short_cited_plan(plan: Any, packet: Any) -> Dict[str, Any]:
    errors: List[str] = []
    packet_check = validate_research_packet(packet)
    if not packet_check.get("ok"):
        errors.extend(f"research: {item}" for item in packet_check.get("errors", []))
    if not isinstance(plan, dict):
        return {"ok": False, "errors": errors + ["short plan must be a JSON object"]}
    sources = packet.get("sources") if isinstance(packet, dict) else []
    valid_source_ids = {str(item.get("source_id")) for item in (sources or []) if isinstance(item, dict) and item.get("source_id")}
    claims = {str(item.get("claim_id")): item for item in (plan.get("claims") or []) if isinstance(item, dict) and item.get("claim_id")}
    if not claims:
        errors.append("short plan has no evidence-linked claim")
    for claim_id, claim in claims.items():
        refs = {str(item) for item in (claim.get("source_ids") or [])}
        if len(refs) < 2 or not refs.issubset(valid_source_ids):
            errors.append(f"short claim {claim_id} needs two valid source IDs")
    scenes = plan.get("scenes") if isinstance(plan.get("scenes"), list) else []
    if len(scenes) != 1:
        errors.append("short must contain exactly one excerpted Long scene")
    for scene in scenes:
        if not isinstance(scene, dict) or not str(scene.get("narration") or "").strip():
            errors.append("short excerpt scene has no original narration")
            continue
        refs = {str(item) for item in (scene.get("claim_ids") or [])}
        if not refs or not refs.issubset(set(claims)):
            errors.append("short excerpt scene does not map to known factual claims")
    return {"ok": not errors, "errors": errors, "claim_count": len(claims), "scene_count": len(scenes)}


def validate_content_package(
    plan: Any,
    research_packet: Any,
    rights_manifest: Any,
    subtitle_path: Any,
    expected_duration: Optional[float] = None,
    profile: str = "long",
    thumbnail_path: Any = None,
    voice_manifest: Any = None,
) -> Dict[str, Any]:
    is_short = str(profile or "long").lower() in {"short", "reel"}
    research_validation = validate_research_packet(research_packet)
    citation_validation = validate_short_cited_plan(plan, research_packet) if is_short else validate_cited_plan(plan, research_packet)
    rights_validation = validate_rights_manifest(rights_manifest, plan=plan)
    subtitle_validation = validate_subtitle_file(subtitle_path, expected_duration=expected_duration)
    checks = {
        "research": research_validation,
        "citations": citation_validation,
        "rights": rights_validation,
        "moving_footage_coverage": validate_moving_footage_coverage(
            plan, rights_manifest, profile=profile, minimum_ratio=_min_moving_footage_ratio()
        ),
        "subtitles": subtitle_validation,
        "scene_visual_alignment": validate_scene_visual_alignment(plan),
    }
    if thumbnail_path is not None:
        checks["thumbnail"] = validate_thumbnail(thumbnail_path, format_type=profile)
    if voice_manifest is not None:
        checks["voice_script"] = validate_voice_script_manifest(voice_manifest, plan)
    errors = [f"{name}: {error}" for name, result in checks.items() for error in result.get("errors", [])]
    return {"ok": not errors, "errors": errors, "checks": checks}


_ALIGNMENT_STOP_WORDS = {
    "about", "after", "again", "also", "among", "because", "before", "being", "between",
    "could", "every", "from", "have", "into", "more", "most", "other", "over", "same",
    "should", "some", "such", "than", "that", "their", "there", "these", "they", "this",
    "those", "through", "under", "very", "were", "what", "when", "where", "which", "while",
    "with", "would", "your", "about", "then", "them", "will", "only", "just", "also",
}


def _meaningful_terms(text: Any) -> set[str]:
    return {
        token.lower()
        for token in re.findall(r"[A-Za-z0-9]+", str(text or ""))
        if len(token) >= 4 and token.lower() not in _ALIGNMENT_STOP_WORDS
    }


def validate_scene_visual_alignment(plan: Any) -> Dict[str, Any]:
    """Check that each scene has a specific visual brief and lexical tie to its narration."""
    errors: List[str] = []
    if not isinstance(plan, dict):
        return {"ok": False, "errors": ["visual alignment requires a documentary plan"], "scene_count": 0}
    scenes = plan.get("scenes") if isinstance(plan.get("scenes"), list) else []
    claims = {str(item.get("claim_id")) for item in (plan.get("claims") or []) if isinstance(item, dict)}
    for index, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            errors.append(f"scene {index} is not a structured scene")
            continue
        scene_id = str(scene.get("scene_number") or index)
        narration = str(scene.get("narration") or "").strip()
        brief = str(scene.get("visual_brief") or "").strip()
        mode = str(scene.get("visual_mode") or "").strip().lower()
        if len(brief) < 18:
            errors.append(f"scene {scene_id} has no specific visual brief")
        if mode not in {"broll", "graphic"}:
            errors.append(f"scene {scene_id} has an unsupported visual mode")
        spoken_terms = _meaningful_terms(narration)
        visual_terms = _meaningful_terms(" ".join((brief, str(scene.get("footage_query") or ""), str(scene.get("on_screen_text") or ""))))
        if spoken_terms and visual_terms and not spoken_terms.intersection(visual_terms):
            errors.append(f"scene {scene_id} visual brief has no shared subject terms with its narration")
        scene_claims = {str(item) for item in (scene.get("claim_ids") or [])}
        visual_claims = {str(item) for item in (scene.get("visual_claim_ids") or [])}
        if scene_claims and not scene_claims.issubset(claims):
            errors.append(f"scene {scene_id} references an unknown narration claim")
        if scene_claims and not scene_claims.issubset(visual_claims):
            errors.append(f"scene {scene_id} does not explicitly map narrated claims to visuals")
        if mode == "broll" and len(str(scene.get("footage_query") or "").split()) < 2:
            errors.append(f"B-roll scene {scene_id} needs a concrete footage query")
    return {"ok": not errors, "errors": errors, "scene_count": len(scenes)}


def validate_thumbnail(path: Any, format_type: str = "long") -> Dict[str, Any]:
    """Check thumbnail file integrity, aspect/dimensions, and gross contrast/complexity defects."""
    errors: List[str] = []
    target = Path(str(path or "")) if path else None
    if target is None or not target.is_file():
        return {"ok": False, "errors": ["thumbnail file is missing"], "details": {}}
    try:
        from PIL import Image, ImageStat
        with Image.open(target) as image:
            image.verify()
        with Image.open(target) as image:
            width, height = image.size
            image_format = str(image.format or "").upper()
            small = image.convert("RGB").resize((128, 72))
            stats = ImageStat.Stat(small)
            brightness_std = round(sum(stats.stddev) / 3.0, 2)
            gray = small.convert("L")
            histogram = gray.histogram()
            total = sum(histogram) or 1
            entropy = -sum((count / total) * math.log2(count / total) for count in histogram if count)
    except Exception as exc:
        return {"ok": False, "errors": [f"thumbnail image is unreadable: {exc}"], "details": {}}
    is_short = str(format_type or "long").strip().lower() in {"short", "reel"}
    expected = (1080, 1920) if is_short else (1280, 720)
    details = {
        "width": width, "height": height, "format": image_format,
        "brightness_stddev": brightness_std, "grayscale_entropy_bits": round(entropy, 3),
        "expected_dimensions": list(expected),
    }
    if image_format not in {"PNG", "JPEG", "WEBP"}:
        errors.append("thumbnail must be PNG, JPEG, or WebP")
    if (width, height) != expected:
        errors.append(f"thumbnail dimensions must be {expected[0]}x{expected[1]}")
    if target.stat().st_size < 4096:
        errors.append("thumbnail file is too small to be a usable visual")
    if brightness_std < 12.0:
        errors.append("thumbnail has insufficient visual contrast; it may appear blank or muddy")
    if entropy < 1.5:
        errors.append("thumbnail has very low image detail/variation")
    return {"ok": not errors, "errors": errors, "details": details}


def validate_voice_script_manifest(manifest: Any, plan: Any) -> Dict[str, Any]:
    """Require an exact normalized transcript from TTS word-boundary metadata for every scene."""
    parsed = _load_json(manifest)
    errors: List[str] = []
    if not isinstance(parsed, dict):
        return {"ok": False, "errors": ["voice/script alignment manifest is missing or invalid"], "scene_count": 0}
    scenes = plan.get("scenes") if isinstance(plan, dict) and isinstance(plan.get("scenes"), list) else []
    voice_scenes = parsed.get("scenes") if isinstance(parsed.get("scenes"), list) else []
    by_id = {str(item.get("scene_id")): item for item in voice_scenes if isinstance(item, dict)}
    checked = 0
    for index, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            continue
        scene_id = str(scene.get("scene_number") or index)
        record = by_id.get(scene_id)
        if not record:
            errors.append(f"scene {scene_id} has no voice/script alignment record")
            continue
        expected = re.findall(r"[a-z0-9']+", str(scene.get("narration") or "").lower())
        observed = re.findall(r"[a-z0-9']+", str(record.get("boundary_transcript") or "").lower())
        if not observed:
            errors.append(f"scene {scene_id} has no TTS word-boundary transcript; script-to-audio match is unverified")
            continue
        checked += 1
        if expected != observed:
            errors.append(f"scene {scene_id} TTS word-boundary transcript does not match the narration script")
    return {"ok": not errors, "errors": errors, "scene_count": len(scenes), "checked_scene_count": checked}

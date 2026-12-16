"""Shared configuration, multi-provider LLM access, video history, and analytics helpers."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "project": {
        "work_dir": "/tmp/docu_work",
    },
    "channel": {
        "niche": "Science, History, Technology, Oceans, Space, and Nature Documentaries",
    },
    "category_mix": {
        "space": 1.2,
        "ancient_history": 1.2,
        "oceans": 1.0,
        "technology_and_ai": 1.2,
        "wildlife": 1.0,
        "war_and_military_history": 1.0,
        "lost_places_and_civilizations": 1.1,
        "business": 1.0,
        "natural_disasters": 1.0,
        "unsolved_mysteries": 1.0,
    },
    "slot_categories": {},
    "documentary": {
        "min_duration_seconds": 480,
        "max_duration_seconds": 720,
        "target_duration_seconds": 600,
        "words_per_second": 2.35,
    },
    "render": {
        "output_width": 1920,
        "output_height": 1080,
        "fps": 30,
        "video_codec": "libx264",
        "audio_codec": "aac",
        "crf": 21,
        "preset": "medium",
        "max_scene_duration_seconds": 65,
        "timeout_seconds": 60,
        "enable_captions": True,
    },
}

_CONFIG_CACHE: Optional[Dict[str, Any]] = None
_LLM_CLIENT_CACHE: Any = None


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _find_config_file() -> Optional[Path]:
    root = Path(__file__).resolve().parent.parent
    candidates = [
        root / "config.yaml",
        root / "config.yml",
        root / "config.json",
        Path("config.yaml"),
        Path("config.json"),
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


def cfg(force_reload: bool = False) -> Dict[str, Any]:
    """Load merged project configuration from YAML/JSON with safe defaults."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None and not force_reload:
        return _CONFIG_CACHE

    loaded: Dict[str, Any] = {}
    cfg_path = _find_config_file()
    if cfg_path:
        try:
            raw_text = cfg_path.read_text(encoding="utf-8")
            if cfg_path.suffix.lower() == ".json":
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    loaded = parsed
            else:
                try:
                    import yaml  # type: ignore

                    parsed = yaml.safe_load(raw_text)
                    if isinstance(parsed, dict):
                        loaded = parsed
                except Exception:
                    pass
        except Exception as exc:
            logger.warning("Failed to load config file '%s': %s", cfg_path, exc)

    _CONFIG_CACHE = _deep_merge(DEFAULT_CONFIG, loaded)
    return _CONFIG_CACHE


def _state_dir() -> Path:
    c = cfg()
    work_dir = Path((c.get("project") or {}).get("work_dir", "/tmp/docu_work"))
    state_path = work_dir / "state"
    state_path.mkdir(parents=True, exist_ok=True)
    return state_path


def load_videos() -> List[Dict[str, Any]]:
    """Load recorded past videos/topics so new runs avoid repetition."""
    ledger_file = _state_dir() / "videos_ledger.json"
    if not ledger_file.exists():
        return []
    try:
        data = json.loads(ledger_file.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if isinstance(data, dict) and isinstance(data.get("videos"), list):
            return [item for item in data["videos"] if isinstance(item, dict)]
    except Exception as exc:
        logger.warning("Failed reading videos ledger: %s", exc)
    return []


def record_video(
    topic: str,
    category: str = "",
    video_path: str = "",
    duration_seconds: float = 0.0,
) -> None:
    """Append a completed documentary run to the local ledger."""
    clean_topic = " ".join(str(topic or "").split()).strip()
    if not clean_topic:
        return
    ledger_file = _state_dir() / "videos_ledger.json"
    existing = load_videos()
    existing.append(
        {
            "topic": clean_topic,
            "category": str(category or "").strip(),
            "video_path": str(video_path or "").strip(),
            "duration_seconds": round(float(duration_seconds or 0.0), 2),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    try:
        ledger_file.write_text(
            json.dumps(existing[-500:], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("Failed writing videos ledger: %s", exc)


def load_insights() -> Dict[str, Any]:
    """Load learned category weights and analytics lessons if present."""
    insights_file = _state_dir() / "insights.json"
    if not insights_file.exists():
        return {"weights": {}, "lessons": []}
    try:
        data = json.loads(insights_file.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            weights = data.get("weights") if isinstance(data.get("weights"), dict) else {}
            lessons = data.get("lessons") if isinstance(data.get("lessons"), list) else []
            return {"weights": weights, "lessons": lessons}
    except Exception:
        pass
    return {"weights": {}, "lessons": []}


def _get_llm_client() -> Any:
    global _LLM_CLIENT_CACHE
    if _LLM_CLIENT_CACHE is not None:
        return _LLM_CLIENT_CACHE
    try:
        from src.llm_client import LLMClient

        _LLM_CLIENT_CACHE = LLMClient(cfg())
        return _LLM_CLIENT_CACHE
    except Exception as exc:
        logger.warning("LLMClient unavailable in common.py: %s", exc)
        return None


def _parse_json_if_possible(text: str) -> Any:
    raw = (text or "").strip()
    if not raw:
        return raw
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, flags=re.IGNORECASE)
    candidate = fenced.group(1).strip() if fenced else raw

    try:
        return json.loads(candidate)
    except Exception:
        pass

    start_obj, end_obj = candidate.find("{"), candidate.rfind("}")
    start_arr, end_arr = candidate.find("["), candidate.rfind("]")
    slices: List[str] = []
    if start_obj != -1 and end_obj > start_obj:
        slices.append(candidate[start_obj : end_obj + 1])
    if start_arr != -1 and end_arr > start_arr:
        slices.append(candidate[start_arr : end_arr + 1])

    for sl in slices:
        try:
            return json.loads(sl)
        except Exception:
            continue
    return raw


def gemini(prompt: str, system_prompt: Optional[str] = None) -> Any:
    """
    Query configured multi-provider LLM failover chain (Gemini / Groq / OpenRouter)
    and return parsed JSON when possible, else clean text.
    """
    client = _get_llm_client()
    if client is None:
        raise RuntimeError("No LLMClient initialized for topic/text generation")

    sys_p = system_prompt or (
        "You are a factual documentary research assistant. "
        "Follow formatting instructions carefully and output valid JSON when requested."
    )
    text_out = client.generate_text(system_prompt=sys_p, user_prompt=prompt)
    return _parse_json_if_possible(text_out)

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict
import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "project": {
        "name": "yt_auto20_teacher_docu",
        "timezone": "Asia/Dhaka",
        "work_dir": "/tmp/docu_work",
        "keep_temp_files": False,
    },
    "google_drive": {
        "root_folder_id": "",
        "folders": {
            "state": "state",
            "inputs": "inputs",
            "assets": "assets",
            "outputs": "outputs",
            "reserve": "reserve",
            "logs": "logs",
        },
        "state_files": {
            "history": "history.json",
            "reserve": "reserve_state.json",
            "media_tracker": "media_tracker.json",
        },
    },
    "retention": {
        "enabled": True,
        "retention_days": 3,
        "target_types": ["video", "thumbnail"],
        "dry_run": False,
    },
    "reserve_buffer": {
        "enabled": True,
        "target_count": 3,
        "min_count": 1,
        "refill_per_run": 1,
        "fallback_on_quota_error": True,
        "fallback_on_render_error": True,
        "start_retention_on_deploy_to_outputs": True,
    },
    "hook_rules": {
        "enabled": True,
        "duration_seconds": 5.0,
        "zero_intro": True,
        "max_visual_interval_seconds": 1.5,
        "max_on_screen_words": 5,
        "allowed_hook_types": [
            "math_shock",
            "board_mystery",
            "live_map_zoom",
            "result_first",
        ],
    },
    "visual_style": {
        "philosophy": "show_dont_tell",
        "teacher_board": {
            "enabled": True,
            "style": "hand_sketch_and_arrows",
            "background_color": "#111827",
            "ink_color": "#F9FAFB",
            "accent_color": "#F59E0B",
            "highlight_color": "#10B981",
        },
        "math_design": {
            "enabled": True,
            "animate_counters": True,
            "animate_charts": True,
            "show_ratios_and_scales": True,
        },
        "scene_types": [
            "board_sketch",
            "math_visual",
            "live_route_map",
            "parallax_25d",
            "render_3d",
        ],
    },
    "render": {
        "two_stage_pipeline": True,
        "output_width": 1920,
        "output_height": 1080,
        "fps": 30,
        "video_codec": "libx264",
        "audio_codec": "aac",
        "crf": 21,
        "preset": "medium",
        "max_scene_duration_seconds": 15,
        "retries_per_step": 2,
        "retry_backoff_seconds": 3,
    },
    "footage": {
        "min_width": 1280,
        "min_height": 720,
        "per_source_limit": 5,
        "timeout_seconds": 20,
        "prefer_landscape": True,
        "search_all_sources_first_match": True,
        "sources": [
            "pexels",
            "pixabay",
            "nasa",
            "wikimedia",
            "internet_archive",
            "inaturalist",
            "openverse",
        ],
    },
    "llm_providers": {
        "failover_order": ["gemini", "groq", "openrouter"],
        "providers": {
            "gemini": {
                "enabled": True,
                "env_var": "GEMINI_API_KEYS",
                "cooldown_seconds": 120,
                "max_retries_per_key": 1,
            },
            "groq": {
                "enabled": True,
                "env_var": "GROQ_API_KEYS",
                "cooldown_seconds": 120,
                "max_retries_per_key": 1,
            },
            "openrouter": {
                "enabled": True,
                "env_var": "OPENROUTER_API_KEYS",
                "cooldown_seconds": 120,
                "max_retries_per_key": 1,
            },
        },
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load config.yaml, merge defaults, apply environment overrides, and validate."""
    path = Path(config_path)
    cfg = _deep_merge(DEFAULT_CONFIG, {})

    if path.exists():
        raw_text = path.read_text(encoding="utf-8")
        loaded = yaml.safe_load(raw_text) or {}
        if isinstance(loaded, dict):
            cfg = _deep_merge(cfg, loaded)

    # Override Drive root folder ID if provided via GitHub Secret / environment variable
    env_root_id = os.getenv("DRIVE_ROOT_FOLDER_ID", "").strip()
    if env_root_id:
        cfg["google_drive"]["root_folder_id"] = env_root_id

    # Normalize & validate key operational values
    cfg["retention"]["retention_days"] = max(1, int(cfg["retention"].get("retention_days", 3)))
    cfg["reserve_buffer"]["target_count"] = max(0, int(cfg["reserve_buffer"].get("target_count", 3)))
    cfg["reserve_buffer"]["min_count"] = max(0, int(cfg["reserve_buffer"].get("min_count", 1)))
    cfg["reserve_buffer"]["refill_per_run"] = max(1, int(cfg["reserve_buffer"].get("refill_per_run", 1)))
    cfg["hook_rules"]["duration_seconds"] = max(1.0, float(cfg["hook_rules"].get("duration_seconds", 5.0)))

    work_dir = Path(str(cfg["project"].get("work_dir", "/tmp/docu_work")))
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg["project"]["work_dir"] = str(work_dir)

    return cfg
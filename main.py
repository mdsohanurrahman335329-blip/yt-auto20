from __future__ import annotations

import argparse
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config_loader import load_config
from src.drive import DriveManager
from src.footage import FootageFetcher
from src.key_manager import KeyManager
from src.llm_client import LLMClient
from src.renderer import DocumentaryRenderer
from src.reserve_manager import ReserveManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("yt_auto20")


def _select_topic(config: Dict[str, Any], drive: DriveManager, explicit_topic: Optional[str]) -> str:
    if explicit_topic and explicit_topic.strip():
        return explicit_topic.strip()

    history = drive.read_json_state("history", default={"used_topics": [], "runs": []})
    used_set = {str(t).strip().lower() for t in history.get("used_topics", []) if str(t).strip()}

    default_topics: List[str] = [
        "How Compound Interest Scales Over Decades",
        "Why Bottlenecks Control Entire Supply Chains",
        "How GPS Signals Calculate Position Using Light Speed",
        "The Physics of Lift and Wing Geometry",
        "How Subsea Cables Carry Global Internet Traffic",
        "Why Small Percentage Shifts Create Massive Gaps",
    ]

    for candidate in default_topics:
        if candidate.lower() not in used_set:
            return candidate

    return f"Visual Breakdown #{len(used_set) + 1}: Systems and Scale"


def _record_history(
    drive: DriveManager,
    topic: str,
    status: str,
    details: Dict[str, Any],
) -> None:
    history = drive.read_json_state("history", default={"used_topics": [], "runs": []})
    used_topics: List[str] = list(history.get("used_topics") or [])
    runs: List[Dict[str, Any]] = list(history.get("runs") or [])

    if status == "completed" and topic not in used_topics:
        used_topics.append(topic)

    runs.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "topic": topic,
            "status": status,
            "details": details,
        }
    )
    history["used_topics"] = used_topics
    history["runs"] = runs[-100:]
    drive.write_json_state("history", history)


def _cleanup_temp(config: Dict[str, Any]) -> None:
    keep_temp = bool(config.get("project", {}).get("keep_temp_files", False))
    if keep_temp:
        return
    work_dir = Path(config.get("project", {}).get("work_dir", "/tmp/docu_work"))
    if work_dir.exists():
        for child in work_dir.iterdir():
            if child.name == "state":
                continue
            try:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
            except Exception as exc:
                logger.warning("Could not remove temp path %s: %s", child, exc)


def run_pipeline(topic: Optional[str] = None, config_path: str = "config.yaml") -> Dict[str, Any]:
    config = load_config(config_path)
    drive = DriveManager(config)
    drive.ensure_workspace()

    # 1. Delete files in 'outputs' older than retention_days (default 3 days)
    deleted_files = drive.cleanup_expired_outputs()
    if deleted_files:
        logger.info("Cleaned up %d expired output files: %s", len(deleted_files), deleted_files)

    key_manager = KeyManager(config)
    llm = LLMClient(config, key_manager=key_manager)
    footage = FootageFetcher(config)
    renderer = DocumentaryRenderer(config, footage=footage)
    reserve = ReserveManager(config, drive=drive)

    chosen_topic = _select_topic(config, drive, topic)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    stem = f"docu_{stamp}"

    logger.info("Starting production run for topic: '%s'", chosen_topic)
    logger.info("API Key summary: %s", key_manager.summary())

    def _build_single_episode(ep_topic: str, ep_stem: str) -> Optional[Dict[str, str]]:
        plan = llm.generate_documentary_plan(ep_topic)
        return renderer.render_documentary(plan, output_stem=ep_stem)

    live_built: Optional[Dict[str, str]] = None
    live_failed = False

    try:
        live_built = _build_single_episode(chosen_topic, stem)
    except Exception as exc:
        live_failed = True
        logger.error("Live generation failed for '%s': %s", chosen_topic, exc)

    now_iso = datetime.now(timezone.utc).isoformat()
    result_summary: Dict[str, Any] = {
        "topic": chosen_topic,
        "deleted_expired_outputs": deleted_files,
        "deployed_from_reserve": False,
        "reserve_refilled_count": 0,
    }

    if live_built and Path(live_built["video_path"]).exists():
        out_vid_name = f"{stem}.mp4"
        out_thumb_name = f"{stem}.png"

        drive.upload_file(
            local_path=live_built["video_path"],
            folder_key="outputs",
            remote_name=out_vid_name,
            mime_type="video/mp4",
            app_properties={"deployed_at": now_iso, "from_reserve": "false"},
            overwrite=False,
        )
        if live_built.get("thumbnail_path") and Path(live_built["thumbnail_path"]).exists():
            drive.upload_file(
                local_path=live_built["thumbnail_path"],
                folder_key="outputs",
                remote_name=out_thumb_name,
                mime_type="image/png",
                app_properties={"deployed_at": now_iso, "from_reserve": "false"},
                overwrite=False,
            )

        _record_history(
            drive,
            topic=chosen_topic,
            status="completed",
            details={"output_video": out_vid_name, "output_thumbnail": out_thumb_name},
        )
        result_summary["output_video"] = out_vid_name
        result_summary["output_thumbnail"] = out_thumb_name
    else:
        # Fallback to reserve buffer if live generation or render failed
        if reserve.enabled and (
            (live_failed and (reserve.fallback_on_quota_error or reserve.fallback_on_render_error))
            or live_built is None
        ):
            deployed = reserve.deploy_from_reserve(config["project"]["work_dir"])
            if deployed:
                result_summary["deployed_from_reserve"] = True
                result_summary["reserve_item_id"] = deployed.get("id")
                _record_history(
                    drive,
                    topic=chosen_topic,
                    status="fallback_reserve",
                    details={"reserve_id": deployed.get("id")},
                )
            else:
                _record_history(
                    drive,
                    topic=chosen_topic,
                    status="failed",
                    details={"reason": "live_failed_and_reserve_empty"},
                )

    # Top up reserve buffer gradually if below target_count
    def _reserve_generator() -> Optional[Dict[str, Any]]:
        res_stem = f"reserve_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        res_topic = _select_topic(config, drive, None)
        return _build_single_episode(res_topic, res_stem)

    try:
        refilled = reserve.refill_if_needed(_reserve_generator)
        result_summary["reserve_refilled_count"] = refilled
    except Exception as exc:
        logger.warning("Reserve refill skipped due to error: %s", exc)

    _cleanup_temp(config)
    logger.info("Run finished: %s", result_summary)
    return result_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="yt-auto20 Automated Documentary Orchestrator")
    parser.add_argument("--topic", type=str, default=None, help="Optional documentary topic")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    run_pipeline(topic=args.topic, config_path=args.config)


if __name__ == "__main__":
    main()

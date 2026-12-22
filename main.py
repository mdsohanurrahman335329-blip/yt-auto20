from __future__ import annotations

import argparse
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from autonomous_publisher.engine import AutonomousSuite
from src.config_loader import load_config
from src.drive import DriveManager
from src.footage import FootageFetcher
from src.key_system import KeySystem
from src.llm_client import LLMClient
from src.quality_gate import validate_video
from src.research import ResearchClient
from src.renderer import DocumentaryRenderer
from src.reserve_manager import ReserveManager

try:
    from src.common import record_video as _record_common_video
except Exception:
    _record_common_video = None

try:
    from src.topic import choose_topic as _choose_smart_topic
except Exception:
    _choose_smart_topic = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("yt_auto20")


def _select_topic(
    config: Dict[str, Any],
    drive: DriveManager,
    explicit_topic: Optional[str],
    extra_used: Optional[List[str]] = None,
) -> str:
    if explicit_topic and explicit_topic.strip():
        return explicit_topic.strip()

    history = drive.read_json_state("history", default={"used_topics": [], "runs": []})
    history_used = [str(t).strip() for t in (history.get("used_topics") or []) if str(t).strip()]
    blocked_list = history_used + [str(t).strip() for t in (extra_used or []) if str(t).strip()]
    used_set = {t.lower() for t in blocked_list}

    if callable(_choose_smart_topic):
        try:
            picked = _choose_smart_topic(allow_builtin_fallback=True)
            if isinstance(picked, dict):
                candidate_topic = str(picked.get("topic") or "").strip()
                if candidate_topic and candidate_topic.lower() not in used_set:
                    return candidate_topic
        except Exception as exc:
            logger.warning("Smart topic selector fallback to local pool: %s", exc)

    default_topics: List[str] = [
        "How Compound Interest Scales Over Decades",
        "Why Bottlenecks Control Entire Supply Chains",
        "How GPS Signals Calculate Position Using Light Speed",
        "The Physics of Lift and Wing Geometry",
        "How Subsea Cables Carry Global Internet Traffic",
        "Why Small Percentage Shifts Create Massive Gaps",
        "How Deep-Sea Hydrothermal Vents Sustained Early Life",
        "Why Orbital Mechanics Makes Lagrange Points Valuable",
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

    if status == "completed" and callable(_record_common_video):
        try:
            _record_common_video(
                topic=topic,
                video_path=str(details.get("output_video") or ""),
                duration_seconds=float(details.get("duration_seconds") or 0.0),
            )
        except Exception as exc:
            logger.warning("Could not record video in common ledger: %s", exc)


def _sync_key_reports_to_drive(
    key_system: KeySystem,
    drive: DriveManager,
    config: Dict[str, Any],
) -> None:
    """
    Upload/update masked key health & active model reports into Google Drive's
    `key_reports` folder without crashing the pipeline if Drive attributes differ.
    """
    try:
        key_system.write_local_reports()
    except Exception as exc:
        logger.warning("Could not write local key reports: %s", exc)

    drive_service = (
        getattr(drive, "service", None)
        or getattr(drive, "drive_service", None)
        or getattr(drive, "_service", None)
    )
    root_folder_id = (
        getattr(drive, "root_folder_id", None)
        or getattr(drive, "folder_id", None)
        or (config.get("drive") or {}).get("root_folder_id")
        or (config.get("google_drive") or {}).get("root_folder_id")
    )

    if drive_service and root_folder_id:
        synced_id = key_system.sync_to_drive(
            drive_service=drive_service,
            root_folder_id=str(root_folder_id),
            report_folder_name="key_reports",
        )
        if synced_id:
            logger.info("Synced API key health report to Google Drive folder 'key_reports'.")
    else:
        logger.info("Local key health report saved at: %s", key_system.local_report_dir)


def _cleanup_temp(config: Dict[str, Any]) -> None:
    keep_temp = bool(config.get("project", {}).get("keep_temp_files", False))
    if keep_temp:
        return
    work_dir = Path(config.get("project", {}).get("work_dir", "/tmp/docu_work"))
    if work_dir.exists():
        for child in work_dir.iterdir():
            if child.name in ("state", "footage_cache", "ai_thumb_cache", "voice_cache"):
                continue
            try:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
            except Exception as exc:
                logger.warning("Could not remove temp path %s: %s", child, exc)


def _run_autonomous_daily_suite(
    config: Dict[str, Any],
    key_system: KeySystem,
    drive: DriveManager,
    explicit_topic: Optional[str],
    llm: Optional[LLMClient] = None,
) -> Dict[str, Any]:
    """Runs per-run Long & Short publishing + retention learning without overloading a single runner."""
    long_count = max(0, int(os.environ.get("LONG_VIDEOS_PER_RUN", os.environ.get("LONG_VIDEOS_PER_DAY", "1")) or "1"))
    short_count = max(0, int(os.environ.get("SHORT_VIDEOS_PER_RUN", os.environ.get("SHORT_VIDEOS_PER_DAY", "1")) or "1"))

    try:
        suite = AutonomousSuite(config=config, key_manager=key_system, llm_client=llm)
    except TypeError:
        suite = AutonomousSuite(config=config, key_manager=key_system)

    if explicit_topic and explicit_topic.strip():
        suite.set_explicit_topic(explicit_topic)

    daily_summary = suite.run_daily_schedule(
        long_count=long_count,
        short_count=short_count,
    )

    for item in (daily_summary.get("long_videos") or []) + (daily_summary.get("short_videos") or []):
        if not isinstance(item, dict):
            continue
        v_path = str(item.get("video_path") or "")
        t_path = str(item.get("thumbnail_path") or "")
        if v_path and Path(v_path).exists():
            content_qc = item.get("content_qc") if isinstance(item.get("content_qc"), dict) else {"ok": False}
            if not content_qc.get("ok"):
                logger.error("Drive storage blocked by content-package gate for %s", Path(v_path).name)
                continue
            qc = validate_video(v_path, profile=str(item.get("format") or "long"), config=config)
            if not qc.get("ok"):
                logger.error("Drive storage blocked by quality gate for %s: %s", Path(v_path).name, qc.get("errors"))
                continue
            try:
                drive.upload_file(
                    local_path=v_path,
                    folder_key="outputs",
                    remote_name=Path(v_path).name,
                    mime_type="video/mp4",
                    app_properties={
                        "format": str(item.get("format") or "long"),
                        "autonomous_suite": "true",
                    },
                    overwrite=False,
                )
            except Exception as exc:
                logger.warning("Drive upload skipped for %s: %s", Path(v_path).name, exc)
            for artifact_field, mime_type in (
                ("research_packet_path", "application/json"),
                ("rights_manifest_path", "application/json"),
                ("subtitle_path", "text/plain"),
                ("voice_manifest_path", "application/json"),
                ("timeline_path", "application/json"),
            ):
                artifact_path = str(item.get(artifact_field) or "")
                if artifact_path and Path(artifact_path).is_file():
                    try:
                        drive.upload_file(
                            local_path=artifact_path,
                            folder_key="outputs",
                            remote_name=Path(artifact_path).name,
                            mime_type=mime_type,
                            app_properties={"format": str(item.get("format") or "long"), "artifact_type": artifact_field},
                            overwrite=False,
                        )
                    except Exception as exc:
                        logger.warning("Drive artifact upload skipped for %s: %s", artifact_path, exc)
        if t_path and Path(t_path).exists():
            try:
                drive.upload_file(
                    local_path=t_path,
                    folder_key="outputs",
                    remote_name=Path(t_path).name,
                    mime_type="image/png",
                    app_properties={
                        "format": str(item.get("format") or "long"),
                        "autonomous_suite": "true",
                    },
                    overwrite=False,
                )
            except Exception as exc:
                logger.warning("Drive thumbnail upload skipped for %s: %s", Path(t_path).name, exc)

    return daily_summary


def run_pipeline(topic: Optional[str] = None, config_path: str = "config.yaml") -> Dict[str, Any]:
    config = load_config(config_path)
    _ratio = (config.get("documentary") or {}).get("min_moving_footage_ratio")
    if _ratio is not None:
        os.environ["MIN_MOVING_FOOTAGE_RATIO"] = str(_ratio)
    work_dir = str(config.get("project", {}).get("work_dir", "/tmp/docu_work"))
    drive = DriveManager(config)
    drive.ensure_workspace()

    deleted_files = drive.cleanup_expired_outputs()
    if deleted_files:
        logger.info("Cleaned up %d expired output files: %s", len(deleted_files), deleted_files)

    key_system = KeySystem(config, work_dir=work_dir, logger=logger)
    llm = LLMClient(config, key_manager=key_system)
    footage = FootageFetcher(config)
    renderer = DocumentaryRenderer(config, footage=footage)
    reserve = ReserveManager(config, drive=drive)

    primary_enabled = bool((config.get("pipeline") or {}).get("primary_episode_enabled", True))
    chosen_topic = _select_topic(config, drive, topic) if primary_enabled else str(topic or "").strip()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    stem = f"docu_{stamp}"

    logger.info("Starting production run for topic: '%s'", chosen_topic)
    logger.info("API Key summary: %s", key_system.summary())

    result_summary: Dict[str, Any] = {
        "topic": chosen_topic,
        "deleted_expired_outputs": deleted_files,
        "deployed_from_reserve": False,
        "reserve_refilled_count": 0,
    }

    if not primary_enabled:
        logger.info("Primary episode disabled by config; running the autonomous suite only.")
    if primary_enabled:
        now_iso = datetime.now(timezone.utc).isoformat()
        def _build_single_episode(ep_topic: str, ep_stem: str) -> Optional[Dict[str, Any]]:
            research_packet = ResearchClient(config).build_packet(ep_topic)
            plan = llm.generate_documentary_plan(ep_topic, research_packet=research_packet)
            built = renderer.render_documentary(plan, output_stem=ep_stem)
            video_path = str((built or {}).get("video_path") or "")
            qc = validate_video(video_path, profile="long", config=config)
            if not qc.get("ok"):
                raise RuntimeError("Primary render failed quality checks: " + "; ".join(qc.get("errors") or []))
            content_qc = built.get("content_qc") if isinstance(built, dict) else None
            if not isinstance(content_qc, dict) or not content_qc.get("ok"):
                raise RuntimeError("Primary render has no passing evidence/rights/subtitle package QC")
            built["plan"] = plan
            return built

        live_built: Optional[Dict[str, str]] = None
        live_failed = False

        try:
            live_built = _build_single_episode(chosen_topic, stem)
        except Exception as exc:
            live_failed = True
            logger.error("Live generation failed for '%s': %s", chosen_topic, exc)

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

            for artifact_field, mime_type in (
                ("research_packet_path", "application/json"),
                ("rights_manifest_path", "application/json"),
                ("subtitle_path", "text/plain"),
                ("voice_manifest_path", "application/json"),
                ("timeline_path", "application/json"),
            ):
                artifact_path = str(live_built.get(artifact_field) or "")
                if artifact_path and Path(artifact_path).is_file():
                    drive.upload_file(
                        local_path=artifact_path,
                        folder_key="outputs",
                        remote_name=Path(artifact_path).name,
                        mime_type=mime_type,
                        app_properties={"deployed_at": now_iso, "from_reserve": "false", "artifact_type": artifact_field},
                        overwrite=False,
                    )

            _record_history(
                drive,
                topic=chosen_topic,
                status="completed",
                details={
                    "output_video": out_vid_name,
                    "output_thumbnail": out_thumb_name,
                    "content_qc": live_built.get("content_qc"),
                },
            )
            result_summary["output_video"] = out_vid_name
            result_summary["output_thumbnail"] = out_thumb_name
        else:
            if reserve.enabled and (
                (live_failed and (reserve.fallback_on_quota_error or reserve.fallback_on_render_error))
                or live_built is None
            ):
                deployed = reserve.deploy_from_reserve(work_dir)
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

        def _reserve_generator() -> Optional[Dict[str, Any]]:
            res_stem = f"reserve_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
            res_topic = _select_topic(config, drive, None, extra_used=[chosen_topic])
            return _build_single_episode(res_topic, res_stem)

        try:
            refilled = reserve.refill_if_needed(_reserve_generator)
            result_summary["reserve_refilled_count"] = refilled
        except Exception as exc:
            logger.warning("Reserve refill skipped due to error: %s", exc)

    try:
        suite_summary = _run_autonomous_daily_suite(
            config=config,
            key_system=key_system,
            drive=drive,
            explicit_topic=topic,
            llm=llm,
        )
        result_summary["autonomous_suite"] = {
            "long_videos_produced": suite_summary.get("long_videos_produced", 0),
            "short_videos_produced": suite_summary.get("short_videos_produced", 0),
            "youtube_published": suite_summary.get("youtube_published", 0),
            "facebook_published": suite_summary.get("facebook_published", 0),
            "quality_blocked_items": suite_summary.get("quality_blocked_items", 0),
            "active_fixes": suite_summary.get("active_fixes"),
        }
    except Exception as exc:
        logger.warning("Autonomous daily suite skipped/fallback due to error: %s", exc)

    _sync_key_reports_to_drive(key_system=key_system, drive=drive, config=config)

    _cleanup_temp(config)
    logger.info("Run finished: %s", result_summary)
    return result_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="yt-auto20 Automated Documentary Orchestrator")
    parser.add_argument("--topic", type=str, default=None, help="Optional documentary topic")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    result = run_pipeline(topic=args.topic, config_path=args.config)
    suite = result.get("autonomous_suite") if isinstance(result.get("autonomous_suite"), dict) else {}
    has_checked_output = bool(
        result.get("output_video")
        or result.get("deployed_from_reserve")
        or int(suite.get("long_videos_produced") or 0) > 0
        or int(suite.get("short_videos_produced") or 0) > 0
    )
    if not has_checked_output:
        raise SystemExit("No quality-checked documentary or Short was produced; stopping the workflow.")


if __name__ == "__main__":
    main()

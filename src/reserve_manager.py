from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.drive import DriveManager
from src.quality_gate import validate_video
from src.content_quality import validate_content_package, validate_thumbnail

logger = logging.getLogger(__name__)


class ReserveManager:
    """
    Maintains a ready-to-deploy reserve buffer of videos (and optional thumbnails)
    in Google Drive's 'reserve' folder. If live generation hits quota or render
    failures, promotes a reserve item into 'outputs' so output continuity never breaks.
    """

    def __init__(self, config: Dict[str, Any], drive: DriveManager) -> None:
        self.config = config
        self.drive = drive

        rb_cfg = config.get("reserve_buffer", {})
        self.enabled: bool = bool(rb_cfg.get("enabled", True))
        self.target_count: int = max(0, int(rb_cfg.get("target_count", 3)))
        self.min_count: int = max(0, int(rb_cfg.get("min_count", 1)))
        self.refill_per_run: int = max(1, int(rb_cfg.get("refill_per_run", 1)))
        self.fallback_on_quota_error: bool = bool(rb_cfg.get("fallback_on_quota_error", True))
        self.fallback_on_render_error: bool = bool(rb_cfg.get("fallback_on_render_error", True))
        self.start_retention_on_deploy: bool = bool(
            rb_cfg.get("start_retention_on_deploy_to_outputs", True)
        )

        self.state: Dict[str, Any] = self.drive.read_json_state(
            "reserve",
            default={"items": []},
        )
        if not isinstance(self.state.get("items"), list):
            self.state["items"] = []

    def _save_state(self) -> None:
        self.drive.write_json_state("reserve", self.state)

    def available_items(self) -> List[Dict[str, Any]]:
        return [
            it for it in self.state.get("items", []) if it.get("status") == "ready"
        ]

    def count_ready(self) -> int:
        return len(self.available_items())

    def add_to_reserve(
        self,
        video_local_path: str,
        thumbnail_local_path: Optional[str] = None,
        title: str = "Reserve Documentary",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Upload a pre-rendered reserve video (and optional thumbnail) to Drive 'reserve'."""
        if not self.enabled:
            return None

        vid_path = Path(video_local_path)
        if not vid_path.exists():
            logger.warning("Cannot add to reserve; video missing: %s", video_local_path)
            return None
        thumbnail_path = Path(str(thumbnail_local_path or ""))
        thumbnail_qc = validate_thumbnail(thumbnail_path, format_type="long")
        if not thumbnail_qc.get("ok"):
            logger.error("Reserve upload blocked by thumbnail quality gate: %s", thumbnail_qc.get("errors"))
            return None
        qc = validate_video(str(vid_path), profile="long", config=self.config)
        if not qc.get("ok"):
            logger.error("Reserve upload blocked by quality gate: %s", qc.get("errors"))
            return None

        metadata = metadata or {}
        plan = metadata.get("plan") if isinstance(metadata.get("plan"), dict) else None
        content_qc = validate_content_package(
            plan=plan,
            research_packet=(plan or {}).get("research_packet"),
            rights_manifest=metadata.get("rights_manifest_path"),
            subtitle_path=metadata.get("subtitle_path"),
            expected_duration=(qc.get("details") or {}).get("duration_seconds"),
            profile="long",
            thumbnail_path=str(thumbnail_path),
            voice_manifest=metadata.get("voice_manifest_path"),
        )
        if not content_qc.get("ok"):
            logger.error("Reserve upload blocked by content-package gate: %s", content_qc.get("errors"))
            return None

        now_iso = datetime.now(timezone.utc).isoformat()
        item_id = f"res_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        remote_vid_name = f"{item_id}_{vid_path.name}"

        uploaded_vid = self.drive.upload_file(
            local_path=str(vid_path),
            folder_key="reserve",
            remote_name=remote_vid_name,
            mime_type="video/mp4",
            app_properties={"reserved_at": now_iso, "role": "reserve_video"},
            overwrite=False,
        )
        if not isinstance(uploaded_vid, dict) or not uploaded_vid.get("id"):
            logger.error("Reserve upload did not return a Drive file ID; item was not marked ready")
            return None

        uploaded_thumb = None
        if thumbnail_local_path and Path(thumbnail_local_path).exists():
            t_path = Path(thumbnail_local_path)
            remote_thumb_name = f"{item_id}_{t_path.name}"
            uploaded_thumb = self.drive.upload_file(
                local_path=str(t_path),
                folder_key="reserve",
                remote_name=remote_thumb_name,
                mime_type="image/png",
                app_properties={"reserved_at": now_iso, "role": "reserve_thumbnail"},
                overwrite=False,
            )

        uploaded_artifacts: Dict[str, Dict[str, Any]] = {}
        for field in ("research_packet_path", "rights_manifest_path", "subtitle_path", "voice_manifest_path"):
            artifact_path = Path(str(metadata.get(field) or ""))
            if not artifact_path.is_file():
                logger.error("Reserve package artifact is missing: %s", field)
                return None
            uploaded = self.drive.upload_file(
                local_path=str(artifact_path),
                folder_key="reserve",
                remote_name=f"{item_id}_{artifact_path.name}",
                mime_type="text/plain" if field == "subtitle_path" else "application/json",
                app_properties={"reserved_at": now_iso, "role": field},
                overwrite=False,
            )
            if not isinstance(uploaded, dict) or not uploaded.get("id"):
                logger.error("Reserve package artifact upload failed: %s", field)
                return None
            uploaded_artifacts[field] = {"file_id": uploaded.get("id"), "file_name": f"{item_id}_{artifact_path.name}"}

        record: Dict[str, Any] = {
            "id": item_id,
            "title": title,
            "status": "ready",
            "reserved_at": now_iso,
            "deployed_at": None,
            "video_file_id": (uploaded_vid or {}).get("id"),
            "video_name": remote_vid_name,
            "thumbnail_file_id": (uploaded_thumb or {}).get("id"),
            "thumbnail_name": remote_thumb_name if uploaded_thumb else None,
            "metadata": {"title": title},
            "content_qc": content_qc,
            "artifacts": uploaded_artifacts,
        }
        self.state["items"].append(record)
        self._save_state()
        logger.info("Added reserve item '%s' (%s)", item_id, title)
        return record

    def deploy_from_reserve(self, work_dir: str) -> Optional[Dict[str, Any]]:
        """
        Promote the oldest ready reserve item into 'outputs' folder.
        The 3-day retention timer starts upon deployment to 'outputs'.
        """
        if not self.enabled:
            return None

        ready_list = self.available_items()
        if not ready_list:
            logger.warning("Reserve buffer is empty; cannot deploy fallback item.")
            return None

        item = ready_list[0]
        content_qc = item.get("content_qc") if isinstance(item.get("content_qc"), dict) else {}
        artifact_records = item.get("artifacts") if isinstance(item.get("artifacts"), dict) else {}
        required_artifacts = {"research_packet_path", "rights_manifest_path", "subtitle_path", "voice_manifest_path"}
        if not content_qc.get("ok") or not required_artifacts.issubset(set(artifact_records)):
            item["status"] = "blocked_quality"
            item["quality_check"] = {"ok": False, "errors": ["reserve item lacks a passing evidence/rights/subtitle package"]}
            self._save_state()
            logger.error("Reserve item %s lacks a validated content package; refusing deployment", item.get("id"))
            return None
        now_iso = datetime.now(timezone.utc).isoformat()
        tmp_path = Path(work_dir) / "reserve_deploy"
        tmp_path.mkdir(parents=True, exist_ok=True)

        deployed_files: List[str] = []
        video_deployed = False

        # Promote the validated sidecar package with its video.
        for field, artifact in artifact_records.items():
            if not isinstance(artifact, dict) or not artifact.get("file_id") or not artifact.get("file_name"):
                continue
            local_artifact = tmp_path / str(artifact["file_name"])
            downloaded_artifact = self.drive.download_file(str(artifact["file_id"]), str(local_artifact))
            if not downloaded_artifact or not Path(downloaded_artifact).is_file():
                item["status"] = "blocked_quality"
                self._save_state()
                logger.error("Reserve item %s sidecar could not be downloaded", item.get("id"))
                return None
            out_name = f"deployed_{artifact['file_name']}"
            uploaded_artifact = self.drive.upload_file(
                local_path=str(downloaded_artifact),
                folder_key="outputs",
                remote_name=out_name,
                mime_type="text/plain" if field == "subtitle_path" else "application/json",
                app_properties={"deployed_at": now_iso, "from_reserve": "true", "reserve_id": item["id"], "artifact_type": field},
                overwrite=False,
            )
            if not isinstance(uploaded_artifact, dict) or not uploaded_artifact.get("id"):
                item["status"] = "blocked_quality"
                self._save_state()
                logger.error("Reserve item %s sidecar could not be promoted", item.get("id"))
                return None
            deployed_files.append(out_name)

        # Download and validate the video only after every package sidecar is ready.
        if item.get("video_file_id") and item.get("video_name"):
            local_vid = tmp_path / item["video_name"]
            downloaded = self.drive.download_file(item["video_file_id"], str(local_vid))
            if downloaded and Path(downloaded).exists():
                qc = validate_video(str(downloaded), profile="long", config=self.config)
                if not qc.get("ok"):
                    item["status"] = "blocked_quality"
                    item["quality_check"] = qc
                    self._save_state()
                    logger.error("Reserve item %s failed quality checks and was not deployed", item.get("id"))
                    return None
                out_vid_name = f"deployed_{item['video_name']}"
                up_out = self.drive.upload_file(
                    local_path=downloaded,
                    folder_key="outputs",
                    remote_name=out_vid_name,
                    mime_type="video/mp4",
                    app_properties={"deployed_at": now_iso, "from_reserve": "true", "reserve_id": item["id"]},
                    overwrite=False,
                )
                if isinstance(up_out, dict) and up_out.get("id"):
                    deployed_files.append(out_vid_name)
                    video_deployed = True

        # Download & deploy thumbnail if present
        if item.get("thumbnail_file_id") and item.get("thumbnail_name"):
            local_thumb = tmp_path / item["thumbnail_name"]
            downloaded_t = self.drive.download_file(item["thumbnail_file_id"], str(local_thumb))
            if downloaded_t and Path(downloaded_t).exists():
                out_thumb_name = f"deployed_{item['thumbnail_name']}"
                up_thumb = self.drive.upload_file(
                    local_path=downloaded_t,
                    folder_key="outputs",
                    remote_name=out_thumb_name,
                    mime_type="image/png",
                    app_properties={
                        "deployed_at": now_iso,
                        "from_reserve": "true",
                        "reserve_id": item["id"],
                    },
                    overwrite=False,
                )
                if isinstance(up_thumb, dict) and up_thumb.get("id"):
                    deployed_files.append(out_thumb_name)

        if not video_deployed:
            logger.error("Reserve item %s was not uploaded to outputs; keeping it ready", item.get("id"))
            return None

        item["status"] = "deployed"
        item["deployed_at"] = now_iso
        item["deployed_files"] = deployed_files
        self._save_state()

        logger.info("Deployed reserve item '%s' to outputs at %s", item["id"], now_iso)
        return item

    def refill_if_needed(
        self,
        generator_fn: Callable[[], Optional[Dict[str, Any]]],
    ) -> int:
        """
        Refill reserve buffer up to target_count (e.g. 3), generating at most
        refill_per_run items per execution so each run stays fast and safe.
        """
        if not self.enabled or self.target_count <= 0:
            return 0

        current = self.count_ready()
        if current >= self.target_count:
            return 0

        needed = min(self.refill_per_run, self.target_count - current)
        added = 0

        for _ in range(needed):
            built = generator_fn()
            if not built or not built.get("video_path"):
                break
            reserve_metadata = dict(built.get("metadata") or {})
            reserve_metadata.update({
                "plan": built.get("plan"),
                "content_qc": built.get("content_qc"),
                "research_packet_path": built.get("research_packet_path"),
                "rights_manifest_path": built.get("rights_manifest_path"),
                "subtitle_path": built.get("subtitle_path"),
                "voice_manifest_path": built.get("voice_manifest_path"),
            })
            rec = self.add_to_reserve(
                video_local_path=built["video_path"],
                thumbnail_local_path=built.get("thumbnail_path"),
                title=built.get("title", "Reserve Episode"),
                metadata=reserve_metadata,
            )
            if rec:
                added += 1

        return added

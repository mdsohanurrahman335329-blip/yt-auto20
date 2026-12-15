from __future__ import annotations

import io
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

logger = logging.getLogger(__name__)

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.file"]


class DriveManager:
    """
    Manages Google Drive folders, JSON state files, media uploads/downloads,
    reserve buffer tracking, and 3-day retention cleanup for deployed outputs.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        drive_cfg = config.get("google_drive", {})
        self.root_folder_id: str = str(drive_cfg.get("root_folder_id") or "").strip()

        self.folders_cfg: Dict[str, str] = dict(
            drive_cfg.get(
                "folders",
                {
                    "state": "state",
                    "inputs": "inputs",
                    "assets": "assets",
                    "outputs": "outputs",
                    "reserve": "reserve",
                    "logs": "logs",
                },
            )
        )
        self.state_files_cfg: Dict[str, str] = dict(
            drive_cfg.get(
                "state_files",
                {
                    "history": "history.json",
                    "reserve": "reserve_state.json",
                    "media_tracker": "media_tracker.json",
                },
            )
        )

        retention_cfg = config.get("retention", {})
        self.retention_enabled: bool = bool(retention_cfg.get("enabled", True))
        self.retention_days: int = max(1, int(retention_cfg.get("retention_days", 3)))
        self.retention_dry_run: bool = bool(retention_cfg.get("dry_run", False))

        self.folder_ids: Dict[str, str] = {}
        self.service = self._build_service()

    def _load_oauth_credentials(self, raw_or_path: str) -> Optional[Credentials]:
        """Load OAuth 2.0 user credentials from JSON string or file path and refresh if needed."""
        info: Optional[Dict[str, Any]] = None
        if raw_or_path.startswith("{"):
            info = json.loads(raw_or_path)
        elif Path(raw_or_path).exists():
            info = json.loads(Path(raw_or_path).read_text(encoding="utf-8"))

        if not info:
            return None

        scopes = info.get("scopes") or DRIVE_SCOPES
        creds = Credentials.from_authorized_user_info(info, scopes=scopes)

        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            logger.info("Refreshed Google OAuth 2.0 access token.")

        return creds

    def _build_service(self):
        """
        Authenticate using GOOGLE_OAUTH_TOKEN_JSON (preferred, raw JSON string or file path),
        falling back to GOOGLE_SERVICE_ACCOUNT_JSON or GOOGLE_APPLICATION_CREDENTIALS.
        Returns None if not configured yet.
        """
        oauth_raw = os.getenv("GOOGLE_OAUTH_TOKEN_JSON", "").strip()
        sa_raw = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
        sa_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()

        creds = None
        try:
            if oauth_raw:
                creds = self._load_oauth_credentials(oauth_raw)
            elif sa_raw:
                if sa_raw.startswith("{"):
                    info = json.loads(sa_raw)
                    creds = service_account.Credentials.from_service_account_info(
                        info, scopes=DRIVE_SCOPES
                    )
                elif Path(sa_raw).exists():
                    creds = service_account.Credentials.from_service_account_file(
                        sa_raw, scopes=DRIVE_SCOPES
                    )
            elif sa_path and Path(sa_path).exists():
                creds = service_account.Credentials.from_service_account_file(
                    sa_path, scopes=DRIVE_SCOPES
                )
        except Exception as exc:
            logger.warning("Failed to load Google Drive credentials: %s", exc)
            creds = None

        if creds is None:
            logger.info("Drive credentials not set yet; running in local/offline fallback mode.")
            return None

        return build("drive", "v3", credentials=creds, cache_discovery=False)

    def _escape_q(self, text: str) -> str:
        return text.replace("\\", "\\\\").replace("'", "\\'")

    def ensure_folder(self, name: str, parent_id: Optional[str] = None) -> Optional[str]:
        """Find an existing folder by name under parent_id or create it."""
        if self.service is None:
            return None

        q_parts = [
            f"name = '{self._escape_q(name)}'",
            "mimeType = 'application/vnd.google-apps.folder'",
            "trashed = false",
        ]
        if parent_id:
            q_parts.append(f"'{parent_id}' in parents")

        query = " and ".join(q_parts)
        resp = (
            self.service.files()
            .list(q=query, fields="files(id, name)", pageSize=10)
            .execute()
        )
        files = resp.get("files", [])
        if files:
            return files[0]["id"]

        metadata: Dict[str, Any] = {
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
        }
        if parent_id:
            metadata["parents"] = [parent_id]

        created = self.service.files().create(body=metadata, fields="id").execute()
        return created.get("id")

    def ensure_workspace(self) -> Dict[str, str]:
        """Ensure root and all sub-folders exist in Google Drive."""
        if self.service is None:
            return {}

        if not self.root_folder_id:
            root_id = self.ensure_folder("yt_auto20_workspace", parent_id=None)
            if root_id:
                self.root_folder_id = root_id

        for key, folder_name in self.folders_cfg.items():
            fid = self.ensure_folder(folder_name, parent_id=self.root_folder_id or None)
            if fid:
                self.folder_ids[key] = fid

        return self.folder_ids

    def find_file_in_folder(self, name: str, folder_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if self.service is None or not folder_id:
            return None

        q = (
            f"name = '{self._escape_q(name)}' "
            f"and '{folder_id}' in parents "
            "and trashed = false"
        )
        resp = (
            self.service.files()
            .list(
                q=q,
                fields="files(id, name, modifiedTime, createdTime, appProperties)",
                pageSize=10,
            )
            .execute()
        )
        files = resp.get("files", [])
        return files[0] if files else None

    def upload_file(
        self,
        local_path: str,
        folder_key: str,
        remote_name: Optional[str] = None,
        mime_type: str = "application/octet-stream",
        app_properties: Optional[Dict[str, str]] = None,
        overwrite: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Upload a local file to a configured Drive folder (creating or updating)."""
        src_path = Path(local_path)
        if not src_path.exists():
            logger.warning("Upload skipped; local file missing: %s", local_path)
            return None

        if self.service is None:
            return {"id": None, "name": remote_name or src_path.name, "local_path": str(src_path)}

        if not self.folder_ids:
            self.ensure_workspace()

        folder_id = self.folder_ids.get(folder_key) or self.root_folder_id
        target_name = remote_name or src_path.name
        media = MediaFileUpload(str(src_path), mimetype=mime_type, resumable=True)

        existing = self.find_file_in_folder(target_name, folder_id) if overwrite else None
        body: Dict[str, Any] = {"name": target_name}
        if app_properties:
            body["appProperties"] = app_properties

        if existing and overwrite:
            updated = (
                self.service.files()
                .update(
                    fileId=existing["id"],
                    body=body,
                    media_body=media,
                    fields="id, name, modifiedTime, appProperties",
                )
                .execute()
            )
            return updated

        if folder_id:
            body["parents"] = [folder_id]
        created = (
            self.service.files()
            .create(body=body, media_body=media, fields="id, name, createdTime, appProperties")
            .execute()
        )
        return created

    def download_file(self, file_id: str, dest_path: str) -> Optional[str]:
        if self.service is None or not file_id:
            return None

        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        request = self.service.files().get_media(fileId=file_id)
        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()

        target.write_bytes(buf.getvalue())
        return str(target)

    def read_json_state(self, state_key: str, default: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Read a JSON state file from Drive 'state' folder (with local fallback)."""
        fallback = dict(default) if isinstance(default, dict) else {}
        filename = self.state_files_cfg.get(state_key, f"{state_key}.json")

        work_dir = Path(self.config.get("project", {}).get("work_dir", "/tmp/docu_work"))
        local_state_path = work_dir / "state" / filename
        local_state_path.parent.mkdir(parents=True, exist_ok=True)

        if self.service is not None:
            if not self.folder_ids:
                self.ensure_workspace()
            state_folder_id = self.folder_ids.get("state")
            remote_file = self.find_file_in_folder(filename, state_folder_id)
            if remote_file:
                downloaded = self.download_file(remote_file["id"], str(local_state_path))
                if downloaded and Path(downloaded).exists():
                    try:
                        return json.loads(Path(downloaded).read_text(encoding="utf-8"))
                    except Exception:
                        pass

        if local_state_path.exists():
            try:
                return json.loads(local_state_path.read_text(encoding="utf-8"))
            except Exception:
                return fallback

        return fallback

    def write_json_state(self, state_key: str, data: Dict[str, Any]) -> bool:
        """Save JSON state locally and sync to Drive 'state' folder."""
        filename = self.state_files_cfg.get(state_key, f"{state_key}.json")
        work_dir = Path(self.config.get("project", {}).get("work_dir", "/tmp/docu_work"))
        local_state_path = work_dir / "state" / filename
        local_state_path.parent.mkdir(parents=True, exist_ok=True)
        local_state_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if self.service is None:
            return True

        uploaded = self.upload_file(
            local_path=str(local_state_path),
            folder_key="state",
            remote_name=filename,
            mime_type="application/json",
            overwrite=True,
        )
        return uploaded is not None

    def cleanup_expired_outputs(self) -> List[str]:
        """
        Delete files in 'outputs' folder that have been in outputs longer than
        retention_days (default 3 days). Reserve items only start this clock
        once deployed/moved to 'outputs'.
        """
        if not self.retention_enabled or self.service is None:
            return []

        if not self.folder_ids:
            self.ensure_workspace()

        outputs_folder_id = self.folder_ids.get("outputs")
        if not outputs_folder_id:
            return []

        cutoff = datetime.now(timezone.utc) - timedelta(days=self.retention_days)
        q = f"'{outputs_folder_id}' in parents and trashed = false"
        resp = (
            self.service.files()
            .list(
                q=q,
                fields="files(id, name, createdTime, modifiedTime, appProperties)",
                pageSize=100,
            )
            .execute()
        )

        deleted_names: List[str] = []
        for f in resp.get("files", []):
            props = f.get("appProperties") or {}
            deployed_at_str = props.get("deployed_at")
            ref_dt: Optional[datetime] = None

            if deployed_at_str:
                try:
                    ref_dt = datetime.fromisoformat(deployed_at_str.replace("Z", "+00:00"))
                except Exception:
                    ref_dt = None

            if ref_dt is None:
                raw_ts = f.get("createdTime") or f.get("modifiedTime")
                if raw_ts:
                    try:
                        ref_dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
                    except Exception:
                        ref_dt = None

            if ref_dt and ref_dt.tzinfo is None:
                ref_dt = ref_dt.replace(tzinfo=timezone.utc)

            if ref_dt and ref_dt <= cutoff:
                if self.retention_dry_run:
                    logger.info("[DRY-RUN] Would delete expired output: %s", f["name"])
                    deleted_names.append(f["name"])
                else:
                    self.service.files().delete(fileId=f["id"]).execute()
                    logger.info("Deleted expired output (> %d days): %s", self.retention_days, f["name"])
                    deleted_names.append(f["name"])

        return deleted_names

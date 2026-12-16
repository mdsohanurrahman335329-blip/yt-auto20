"""Cross-platform publisher for YouTube and Facebook Page with offline/dry-run queue fallback."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

try:
    import requests
except Exception:
    requests = None  # type: ignore

logger = logging.getLogger("yt_auto20.social_publisher")


class SocialPublisher:
    """Publishes or queues Long & Short videos + metadata + thumbnails for YouTube and Facebook Page."""

    def __init__(self, config: Dict[str, Any], queue_dir: Path) -> None:
        self.config = config or {}
        self.queue_dir = Path(queue_dir)
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.outbox_log = self.queue_dir / "publish_outbox.jsonl"

        pub_cfg = self.config.get("publishing") if isinstance(self.config.get("publishing"), dict) else {}
        self.yt_enabled = bool(pub_cfg.get("youtube_enabled", True))
        self.fb_enabled = bool(pub_cfg.get("facebook_enabled", True))
        self.fb_page_id = str(pub_cfg.get("facebook_page_id") or os.environ.get("FB_PAGE_ID") or "").strip()
        self.fb_token = str(pub_cfg.get("facebook_page_token") or os.environ.get("FB_PAGE_ACCESS_TOKEN") or "").strip()

    def _append_outbox(self, record: Dict[str, Any]) -> None:
        with open(self.outbox_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _publish_facebook_video(self, video_path: str, title: str, description: str, is_short: bool) -> Dict[str, Any]:
        if not self.fb_enabled:
            return {"platform": "facebook", "status": "disabled"}
        if not self.fb_page_id or not self.fb_token or requests is None or not os.path.exists(video_path):
            return {"platform": "facebook", "status": "queued_ready", "reason": "missing_token_or_dry_run"}

        endpoint = (
            f"https://graph.facebook.com/v21.0/{self.fb_page_id}/video_reels"
            if is_short
            else f"https://graph.facebook.com/v21.0/{self.fb_page_id}/videos"
        )
        try:
            with open(video_path, "rb") as vf:
                resp = requests.post(
                    endpoint,
                    data={
                        "access_token": self.fb_token,
                        "title": title[:120],
                        "description": description[:2000],
                    },
                    files={"source": (os.path.basename(video_path), vf, "video/mp4")},
                    timeout=180,
                )
            if resp.status_code in (200, 201):
                return {"platform": "facebook", "status": "published", "response": resp.json()}
            return {"platform": "facebook", "status": "queued_retry", "http_status": resp.status_code}
        except Exception as exc:
            return {"platform": "facebook", "status": "queued_retry", "error": str(exc)}

    def _publish_youtube_video(self, video_path: str, title: str, description: str, tags: list, thumb_path: str) -> Dict[str, Any]:
        if not self.yt_enabled:
            return {"platform": "youtube", "status": "disabled"}
        client_id = os.environ.get("YOUTUBE_CLIENT_ID", "").strip()
        client_secret = os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip()
        refresh_token = os.environ.get("YOUTUBE_REFRESH_TOKEN", "").strip()
        if not (client_id and client_secret and refresh_token) or requests is None or not os.path.exists(video_path):
            return {
                "platform": "youtube",
                "status": "queued_ready",
                "reason": "oauth_env_not_set_or_staged",
                "title": title,
                "tags_count": len(tags or []),
                "has_thumbnail": bool(thumb_path and os.path.exists(thumb_path)),
            }

        try:
            tok_resp = requests.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                },
                timeout=30,
            )
            if tok_resp.status_code != 200:
                return {"platform": "youtube", "status": "queued_retry", "reason": "token_refresh_failed"}
            access_token = tok_resp.json().get("access_token", "")
            meta_payload = {
                "snippet": {
                    "title": title[:100],
                    "description": description[:4900],
                    "tags": (tags or [])[:25],
                    "categoryId": "27",
                },
                "status": {"privacyStatus": "public", "selfDeclaredMadeForKids": False},
            }
            up_resp = requests.post(
                "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=multipart&part=snippet,status",
                headers={"Authorization": f"Bearer {access_token}"},
                files={
                    "metadata": ("metadata.json", json.dumps(meta_payload), "application/json"),
                    "video": (os.path.basename(video_path), open(video_path, "rb"), "video/mp4"),
                },
                timeout=300,
            )
            if up_resp.status_code in (200, 201):
                yt_id = up_resp.json().get("id")
                return {"platform": "youtube", "status": "published", "video_id": yt_id}
            return {"platform": "youtube", "status": "queued_retry", "http_status": up_resp.status_code}
        except Exception as exc:
            return {"platform": "youtube", "status": "queued_retry", "error": str(exc)}

    def publish_asset(self, item: Dict[str, Any]) -> Dict[str, Any]:
        meta = item.get("metadata") or {}
        title = str(meta.get("title") or "Documentary Episode")
        desc = str(meta.get("description") or "")
        tags = list(meta.get("tags") or [])
        v_path = str(item.get("video_path") or "")
        t_path = str(item.get("thumbnail_path") or "")
        is_short = str(item.get("format") or "long") == "short"

        yt_res = self._publish_youtube_video(v_path, title, desc, tags, t_path)
        fb_res = self._publish_facebook_video(v_path, title, desc, is_short=is_short)

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "format": item.get("format"),
            "slot": item.get("slot"),
            "title": title,
            "video_path": v_path,
            "thumbnail_path": t_path,
            "youtube": yt_res,
            "facebook": fb_res,
        }
        self._append_outbox(entry)
        return entry

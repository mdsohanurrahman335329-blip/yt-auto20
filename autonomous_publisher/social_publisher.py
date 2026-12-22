"""Cross-platform publisher for YouTube and Facebook Page with dedicated SEO & thumbnails."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    import requests
except Exception:
    requests = None  # type: ignore

from autonomous_publisher.fb_seo import generate_facebook_metadata
from autonomous_publisher.thumbnail import ThumbnailEngine
from autonomous_publisher.yt_seo import generate_youtube_metadata
from src.quality_gate import validate_video
from src.content_quality import validate_content_package

logger = logging.getLogger("yt_auto20.social_publisher")


def _is_transient_pipe_err(exc: BaseException) -> bool:
    if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, ConnectionError, TimeoutError)):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("broken pipe", "errno 32", "connection reset", "connection aborted", "timed out", "timeout"))


def _youtube_privacy() -> str:
    """Safe default: uploads stay private until the operator sets YOUTUBE_PRIVACY_STATUS=public (or unlisted)."""
    value = os.environ.get("YOUTUBE_PRIVACY_STATUS", "private").strip().lower()
    return value if value in {"private", "unlisted", "public"} else "private"


class SocialPublisher:
    """Publishes or queues Long & Short videos + platform SEO + thumbnails for YouTube and Facebook Page."""

    def __init__(self, config: Dict[str, Any], queue_dir: Path, llm_client: Any = None) -> None:
        self.config = config or {}
        self.queue_dir = Path(queue_dir)
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.outbox_log = self.queue_dir / "publish_outbox.jsonl"
        self.published_index_file = self.queue_dir / "published_index.json"
        self.llm_client = llm_client

        pub_cfg = self.config.get("publishing") if isinstance(self.config.get("publishing"), dict) else {}
        self.yt_enabled = bool(pub_cfg.get("youtube_enabled", True))
        self.fb_enabled = bool(pub_cfg.get("facebook_enabled", True))
        self.publish_authorized = os.environ.get("ENABLE_PUBLIC_PUBLISHING", "").strip().lower() in {"1", "true", "yes"}
        self.fb_page_id = str(pub_cfg.get("facebook_page_id") or os.environ.get("FB_PAGE_ID") or "").strip()
        self.fb_token = str(pub_cfg.get("facebook_page_token") or os.environ.get("FB_PAGE_ACCESS_TOKEN") or "").strip()

        self.thumbnail_engine = ThumbnailEngine(config=self.config)
        self._published_index: Dict[str, Any] = self._load_published_index()

    def _load_published_index(self) -> Dict[str, Any]:
        if self.published_index_file.exists():
            try:
                data = json.loads(self.published_index_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def _save_published_index(self) -> None:
        try:
            self.published_index_file.write_text(
                json.dumps(self._published_index, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Failed to save published index: %s", exc)

    def _dedup_key(self, platform: str, video_path: str, title: str) -> str:
        raw = f"{platform}|{os.path.abspath(video_path) if video_path else ''}|{title.strip().lower()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _append_outbox(self, record: Dict[str, Any]) -> None:
        with open(self.outbox_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _post_with_retry(self, send_fn: Callable[[], Any], retries: int = 2, delay_sec: float = 1.5) -> Any:
        last_exc: Optional[BaseException] = None
        for attempt in range(retries):
            try:
                return send_fn()
            except BaseException as exc:
                last_exc = exc
                if _is_transient_pipe_err(exc) and attempt < retries - 1:
                    logger.warning("Transient upload pipe/network error (%s), retrying...", exc)
                    time.sleep(delay_sec * (attempt + 1))
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        return None

    def _resolve_platform_thumbnail(
        self,
        platform: str,
        topic: str,
        plan: Optional[Dict[str, Any]],
        existing_thumb: str,
        is_short: bool,
        hook_style: str,
    ) -> str:
        target = self.thumbnail_engine.out_dir / f"thumb_{platform}_{hashlib.md5(f'{topic}_{is_short}'.encode()).hexdigest()[:10]}.png"
        if existing_thumb and os.path.exists(existing_thumb) and os.path.getsize(existing_thumb) > 4096:
            return existing_thumb

        built: Optional[str] = None
        if platform == "facebook":
            built = self.thumbnail_engine.build_for_facebook(
                topic=topic,
                out_path=str(target),
                plan=plan,
                is_reel=is_short,
                hook_style=hook_style,
            )
        else:
            built = self.thumbnail_engine.build_for_youtube(
                topic=topic,
                out_path=str(target),
                plan=plan,
                is_short=is_short,
                hook_style=hook_style,
            )
        return built or existing_thumb or ""

    @staticmethod
    def _append_source_credits(description: str, plan: Optional[Dict[str, Any]], rights_manifest_path: Any, limit: int) -> str:
        lines: List[str] = []
        packet = plan.get("research_packet") if isinstance(plan, dict) else None
        for source in (packet.get("sources") or []) if isinstance(packet, dict) else []:
            if not isinstance(source, dict):
                continue
            title = " ".join(str(source.get("title") or "Research source").split())[:120]
            url = str(source.get("url") or "").strip()
            if url.startswith("https://"):
                lines.append(f"Research: {title} — {url}")
        try:
            manifest = json.loads(Path(str(rights_manifest_path)).read_text(encoding="utf-8"))
            for asset in manifest.get("assets") or []:
                if not isinstance(asset, dict):
                    continue
                url = str(asset.get("source_url") or "").strip()
                license_url = str(asset.get("license_url") or "").strip()
                creator = " ".join(str(asset.get("creator") or asset.get("provider") or "Visual asset").split())[:100]
                if url.startswith("https://") and license_url.startswith("https://"):
                    lines.append(f"Visual: {creator} — {url} (License: {license_url})")
        except (OSError, ValueError, TypeError):
            pass
        if not lines:
            return str(description or "")[:limit]
        footer = "\n\nSources and visual credits:\n" + "\n".join(lines)
        base = str(description or "").strip()
        if len(footer) >= limit:
            return footer[:limit]
        return base[: max(0, limit - len(footer))] + footer

    def _publish_facebook_video(
        self,
        video_path: str,
        title: str,
        description: str,
        is_short: bool,
    ) -> Dict[str, Any]:
        if not self.fb_enabled:
            return {"platform": "facebook", "status": "disabled"}
        if not self.publish_authorized:
            return {"platform": "facebook", "status": "blocked_approval", "reason": "ENABLE_PUBLIC_PUBLISHING is not enabled"}

        dkey = self._dedup_key("facebook", video_path, title)
        if dkey in self._published_index:
            previous = self._published_index[dkey]
            if isinstance(previous, dict) and previous.get("status") == "unknown_outcome":
                return {"platform": "facebook", "status": "unknown_outcome", "reason": "manual reconciliation required"}
            return {"platform": "facebook", "status": "skipped_duplicate", "prev": previous}

        if not self.fb_page_id or not self.fb_token or requests is None or not os.path.exists(video_path):
            return {
                "platform": "facebook",
                "status": "queued_ready",
                "reason": "missing_token_or_dry_run",
                "title": title,
            }

        endpoint = (
            f"https://graph.facebook.com/v21.0/{self.fb_page_id}/video_reels"
            if is_short
            else f"https://graph.facebook.com/v21.0/{self.fb_page_id}/videos"
        )

        def _send_fb() -> Any:
            with open(video_path, "rb") as vf:
                return requests.post(
                    endpoint,
                    data={
                        "access_token": self.fb_token,
                        "title": title[:120],
                        "description": description[:2000],
                    },
                    files={"source": (os.path.basename(video_path), vf, "video/mp4")},
                    timeout=240,
                )

        try:
            resp = self._post_with_retry(_send_fb, retries=1, delay_sec=2.0)
            if resp.status_code in (200, 201):
                body = resp.json()
                self._published_index[dkey] = {
                    "published_at": datetime.now(timezone.utc).isoformat(),
                    "title": title,
                    "response": body,
                }
                self._save_published_index()
                return {"platform": "facebook", "status": "published", "title": title, "response": body}
            return {"platform": "facebook", "status": "queued_retry", "http_status": resp.status_code, "title": title}
        except BaseException as exc:
            self._published_index[dkey] = {
                "status": "unknown_outcome",
                "attempted_at": datetime.now(timezone.utc).isoformat(),
                "title": title,
            }
            self._save_published_index()
            return {"platform": "facebook", "status": "unknown_outcome", "reason": "manual reconciliation required", "error": str(exc), "title": title}

    def _upload_youtube_thumbnail(self, access_token: str, video_id: str, thumb_path: str) -> bool:
        if not (access_token and video_id and thumb_path and os.path.exists(thumb_path) and requests is not None):
            return False

        def _send_thumb() -> Any:
            with open(thumb_path, "rb") as tf:
                return requests.post(
                    f"https://www.googleapis.com/upload/youtube/v3/thumbnails/set?videoId={video_id}",
                    headers={
                        "Authorization": f"Bearer {access_token}",
                        "Content-Type": "image/png",
                    },
                    data=tf.read(),
                    timeout=90,
                )

        try:
            resp = self._post_with_retry(_send_thumb, retries=2, delay_sec=1.0)
            return resp.status_code in (200, 201)
        except BaseException:
            return False

    def _publish_youtube_video(
        self,
        video_path: str,
        title: str,
        description: str,
        tags: List[str],
        thumb_path: str,
    ) -> Dict[str, Any]:
        if not self.yt_enabled:
            return {"platform": "youtube", "status": "disabled"}
        if not self.publish_authorized:
            return {"platform": "youtube", "status": "blocked_approval", "reason": "ENABLE_PUBLIC_PUBLISHING is not enabled"}

        dkey = self._dedup_key("youtube", video_path, title)
        if dkey in self._published_index:
            previous = self._published_index[dkey]
            if isinstance(previous, dict) and previous.get("status") == "unknown_outcome":
                return {"platform": "youtube", "status": "unknown_outcome", "reason": "manual reconciliation required"}
            return {"platform": "youtube", "status": "skipped_duplicate", "prev": previous}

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
            tok_resp = self._post_with_retry(
                lambda: requests.post(
                    "https://oauth2.googleapis.com/token",
                    data={
                        "client_id": client_id,
                        "client_secret": client_secret,
                        "refresh_token": refresh_token,
                        "grant_type": "refresh_token",
                    },
                    timeout=45,
                ),
                retries=2,
                delay_sec=1.0,
            )
            if tok_resp.status_code != 200:
                return {"platform": "youtube", "status": "queued_retry", "reason": "token_refresh_failed", "title": title}
            access_token = tok_resp.json().get("access_token", "")
            meta_payload = {
                "snippet": {
                    "title": title[:100],
                    "description": description[:4900],
                    "tags": (tags or [])[:25],
                    "categoryId": "27",
                },
                "status": {"privacyStatus": _youtube_privacy(), "selfDeclaredMadeForKids": False},
            }

            def _send_yt() -> Any:
                with open(video_path, "rb") as vf:
                    return requests.post(
                        "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=multipart&part=snippet,status",
                        headers={"Authorization": f"Bearer {access_token}"},
                        files={
                            "metadata": ("metadata.json", json.dumps(meta_payload), "application/json"),
                            "video": (os.path.basename(video_path), vf, "video/mp4"),
                        },
                        timeout=360,
                    )

            up_resp = self._post_with_retry(_send_yt, retries=1, delay_sec=2.0)
            if up_resp.status_code in (200, 201):
                yt_id = up_resp.json().get("id")
                thumb_uploaded = self._upload_youtube_thumbnail(access_token, str(yt_id or ""), thumb_path)
                self._published_index[dkey] = {
                    "published_at": datetime.now(timezone.utc).isoformat(),
                    "title": title,
                    "video_id": yt_id,
                }
                self._save_published_index()
                return {
                    "platform": "youtube",
                    "status": "published",
                    "title": title,
                    "video_id": yt_id,
                    "thumbnail_uploaded": thumb_uploaded,
                }
            return {"platform": "youtube", "status": "queued_retry", "http_status": up_resp.status_code, "title": title}
        except BaseException as exc:
            self._published_index[dkey] = {
                "status": "unknown_outcome",
                "attempted_at": datetime.now(timezone.utc).isoformat(),
                "title": title,
            }
            self._save_published_index()
            return {"platform": "youtube", "status": "unknown_outcome", "reason": "manual reconciliation required", "error": str(exc), "title": title}

    def publish_asset(self, item: Dict[str, Any]) -> Dict[str, Any]:
        topic = str(item.get("topic") or (item.get("metadata") or {}).get("title") or "Documentary Episode")
        plan = item.get("plan") if isinstance(item.get("plan"), dict) else None
        hook_style = str(item.get("hook_style") or "high_tension")
        is_short = str(item.get("format") or "long") == "short"
        v_path = str(item.get("video_path") or "")
        qc = validate_video(v_path, profile="short" if is_short else "long", config=self.config)
        if not qc.get("ok"):
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "format": item.get("format"),
                "slot": item.get("slot"),
                "topic": topic,
                "video_path": v_path,
                "quality_check": qc,
                "youtube": {"platform": "youtube", "status": "blocked_quality"},
                "facebook": {"platform": "facebook", "status": "blocked_quality"},
            }
            self._append_outbox(entry)
            return entry

        packet = plan.get("research_packet") if isinstance(plan, dict) else None
        content_qc = validate_content_package(
            plan=plan,
            research_packet=packet,
            rights_manifest=item.get("rights_manifest_path"),
            subtitle_path=item.get("subtitle_path"),
            expected_duration=(qc.get("details") or {}).get("duration_seconds"),
            profile="short" if is_short else "long",
        )
        if not content_qc.get("ok"):
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "format": item.get("format"),
                "slot": item.get("slot"),
                "topic": topic,
                "video_path": v_path,
                "quality_check": qc,
                "content_quality_check": content_qc,
                "youtube": {"platform": "youtube", "status": "blocked_quality"},
                "facebook": {"platform": "facebook", "status": "blocked_quality"},
            }
            self._append_outbox(entry)
            return entry

        provided_meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        yt_meta = item.get("yt_metadata") if isinstance(item.get("yt_metadata"), dict) else None
        fb_meta = item.get("fb_metadata") if isinstance(item.get("fb_metadata"), dict) else None

        if yt_meta is None:
            yt_meta = generate_youtube_metadata(
                topic=topic,
                plan=plan,
                llm_client=self.llm_client,
                is_short=is_short,
                hook_style=hook_style,
            )
            if provided_meta.get("title") and not item.get("topic"):
                yt_meta["title"] = str(provided_meta["title"])[:98]

        if fb_meta is None:
            fb_meta = generate_facebook_metadata(
                topic=topic,
                plan=plan,
                llm_client=self.llm_client,
                is_reel=is_short,
                hook_style=hook_style,
            )

        yt_meta["description"] = self._append_source_credits(
            yt_meta.get("description") or "", plan, item.get("rights_manifest_path"), 4900,
        )
        fb_meta["description"] = self._append_source_credits(
            fb_meta.get("description") or "", plan, item.get("rights_manifest_path"), 2000,
        )

        raw_thumb = str(item.get("thumbnail_path") or "")
        yt_thumb = self._resolve_platform_thumbnail(
            platform="youtube",
            topic=topic,
            plan=plan,
            existing_thumb=raw_thumb,
            is_short=is_short,
            hook_style=hook_style,
        )
        fb_thumb = self._resolve_platform_thumbnail(
            platform="facebook",
            topic=topic,
            plan=plan,
            existing_thumb="",
            is_short=is_short,
            hook_style=hook_style,
        )

        yt_res = self._publish_youtube_video(
            video_path=v_path,
            title=str(yt_meta.get("title") or topic),
            description=str(yt_meta.get("description") or ""),
            tags=list(yt_meta.get("tags") or []),
            thumb_path=yt_thumb,
        )
        fb_res = self._publish_facebook_video(
            video_path=v_path,
            title=str(fb_meta.get("title") or topic),
            description=str(fb_meta.get("description") or ""),
            is_short=is_short,
        )

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "format": item.get("format"),
            "slot": item.get("slot"),
            "topic": topic,
            "video_path": v_path,
            "quality_check": qc,
            "content_quality_check": content_qc,
            "youtube_thumbnail": yt_thumb,
            "facebook_thumbnail": fb_thumb,
            "youtube_seo": yt_meta,
            "facebook_seo": fb_meta,
            "youtube": yt_res,
            "facebook": fb_res,
        }
        self._append_outbox(entry)
        return entry

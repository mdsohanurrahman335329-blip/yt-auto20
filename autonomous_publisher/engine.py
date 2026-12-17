"""Top-level autonomous orchestrator for Long + Short daily videos + retention self-tuning."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from autonomous_publisher.media_factory import MediaFactory
from autonomous_publisher.metadata_studio import MetadataAndThumbnailStudio
from autonomous_publisher.retention_brain import RetentionBrain
from autonomous_publisher.social_publisher import SocialPublisher

try:
    from src.llm_client import LLMClient
except Exception:
    LLMClient = None  # type: ignore

logger = logging.getLogger("yt_auto20.autonomous_suite")


class AutonomousSuite:
    """
    Fully autonomous daily publisher:
    - Picks highest-retention topics & formats
    - Produces Long videos (8-12 min) + Shorts across daily runs
    - Generates SEO title, description, tags, and custom thumbnail for each item
    - Publishes to YouTube & Facebook Page (with staged outbox fallback)
    - Diagnoses viewer drop-off & adapts rules for future videos automatically
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        key_manager: Any = None,
        llm_client: Any = None,
    ) -> None:
        self.config: Dict[str, Any] = config or {}
        p_cfg = self.config.get("project") if isinstance(self.config.get("project"), dict) else {}
        self.work_dir = Path(str(p_cfg.get("work_dir") or "/tmp/docu_work"))
        self.state_dir = self.work_dir / "state"
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.llm = (
            llm_client
            if llm_client is not None
            else (LLMClient(self.config, key_manager=key_manager) if LLMClient is not None else None)
        )
        self.brain = RetentionBrain(self.state_dir)
        self.studio = MetadataAndThumbnailStudio(config=self.config, llm_client=self.llm)
        self.factory = MediaFactory(self.config, self.work_dir, self.brain, self.studio)
        self.publisher = SocialPublisher(self.config, self.state_dir / "publish_queue", llm_client=self.llm)

    def _plan_for_topic(self, topic_bundle: Dict[str, Any]) -> Dict[str, Any]:
        topic = str(topic_bundle.get("topic") or "Documentary Breakdown")
        plan: Dict[str, Any] = {}
        if self.llm is not None and hasattr(self.llm, "generate_documentary_plan"):
            try:
                plan = self.llm.generate_documentary_plan(topic) or {}
            except Exception as exc:
                logger.warning("LLM plan fallback in AutonomousSuite for '%s': %s", topic, exc)

        if not isinstance(plan, dict) or not plan.get("scenes"):
            plan = {
                "title": topic_bundle.get("title") or topic,
                "topic": topic,
                "hook": topic_bundle.get("hook") or f"Look closely at {topic}.",
                "scenes": [
                    {
                        "scene_number": i,
                        "stage": "evidence",
                        "visual_type": topic_bundle.get("visual_style") or "board_sketch",
                        "duration_seconds": 45,
                        "narration": (
                            f"{topic_bundle.get('hook') or ''} In part {i} of {topic}, "
                            f"observable facts show why small changes create big real-world shifts."
                        ),
                        "on_screen_text": f"{topic[:30]} #{i}",
                        "footage_query": topic_bundle.get("footage_query") or "science engineering documentary",
                        "fallback_queries": ["nature documentary landscape", "industrial technology"],
                    }
                    for i in range(1, 15)
                ],
            }
        else:
            plan.setdefault("topic", topic)
            plan.setdefault("title", topic_bundle.get("title") or topic)
            plan.setdefault("hook", topic_bundle.get("hook") or f"Inside {topic}.")
        return plan

    def _enrich_asset_for_publish(
        self,
        built: Dict[str, Any],
        topic_bundle: Dict[str, Any],
        plan: Dict[str, Any],
    ) -> Dict[str, Any]:
        meta = built.get("metadata") if isinstance(built.get("metadata"), dict) else {}
        hook_style = str(topic_bundle.get("hook_style") or plan.get("hook_style") or "high_tension")
        enriched = dict(built)
        enriched.setdefault("topic", str(topic_bundle.get("topic") or plan.get("topic") or meta.get("title") or "Documentary"))
        enriched.setdefault("plan", plan)
        enriched.setdefault("hook_style", hook_style)
        if isinstance(meta.get("yt_metadata"), dict):
            enriched.setdefault("yt_metadata", meta["yt_metadata"])
        if isinstance(meta.get("fb_metadata"), dict):
            enriched.setdefault("fb_metadata", meta["fb_metadata"])
        return enriched

    def run_daily_schedule(
        self,
        long_count: int = 1,
        short_count: int = 1,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        long_results: List[Dict[str, Any]] = []
        short_results: List[Dict[str, Any]] = []
        diagnostics: List[Dict[str, Any]] = []

        safe_long_count = max(0, int(long_count))
        safe_short_count = max(0, int(short_count))

        for idx in range(1, safe_long_count + 1):
            pick = self.brain.pick_highest_retention_topic(seed_index=idx * 3)
            plan = self._plan_for_topic(pick)
            diag = self.brain.diagnose_and_adapt(plan, metrics=metrics)
            diagnostics.append(diag)

            stem = f"long_{stamp}_{idx}"
            built = self.factory.build_long_video(plan, stem=stem, slot_index=idx)
            publish_item = self._enrich_asset_for_publish(built, pick, plan)
            pub = self.publisher.publish_asset(publish_item)
            if (pub.get("quality_check") or {}).get("ok"):
                self.brain.mark_topic_used(pick["topic"])
            long_results.append({**publish_item, "publish": pub, "topic_bundle": pick})

        anchor_entry = long_results[0] if long_results else None
        for s_idx in range(1, safe_short_count + 1):
            if anchor_entry and s_idx == 1 and isinstance(anchor_entry.get("plan"), dict):
                pick = anchor_entry["topic_bundle"]
                plan = anchor_entry["plan"]
            else:
                pick = self.brain.pick_highest_retention_topic(seed_index=50 + s_idx * 5)
                plan = self._plan_for_topic(pick)
            s_stem = f"short_{stamp}_{s_idx}"
            s_built = self.factory.build_short_video(plan, stem=s_stem, slot_index=s_idx)
            s_publish_item = self._enrich_asset_for_publish(s_built, pick, plan)
            s_pub = self.publisher.publish_asset(s_publish_item)
            if (s_pub.get("quality_check") or {}).get("ok"):
                self.brain.mark_topic_used(pick["topic"])
            short_results.append({**s_publish_item, "publish": s_pub, "topic_bundle": pick})

        all_results = long_results + short_results
        youtube_published = sum(1 for item in all_results if ((item.get("publish") or {}).get("youtube") or {}).get("status") == "published")
        facebook_published = sum(1 for item in all_results if ((item.get("publish") or {}).get("facebook") or {}).get("status") == "published")
        quality_blocked = sum(
            1 for item in all_results
            if any(((item.get("publish") or {}).get(platform) or {}).get("status") == "blocked_quality" for platform in ("youtube", "facebook"))
        )

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "long_videos_produced": len(long_results),
            "short_videos_produced": len(short_results),
            "youtube_published": youtube_published,
            "facebook_published": facebook_published,
            "quality_blocked_items": quality_blocked,
            "long_videos": long_results,
            "short_videos": short_results,
            "retention_diagnostics": diagnostics,
            "active_fixes": self.brain.state.get("active_fixes"),
        }

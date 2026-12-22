"""Top-level autonomous orchestrator for Long + Short daily videos + retention self-tuning."""

from __future__ import annotations

import json
import logging
import time
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from autonomous_publisher.media_factory import MediaFactory
from autonomous_publisher.metadata_studio import MetadataAndThumbnailStudio
from autonomous_publisher.retention_brain import RetentionBrain
from autonomous_publisher.social_publisher import SocialPublisher
from src.research import ResearchClient

try:
    from src.llm_client import LLMClient
except Exception:
    LLMClient = None  # type: ignore

try:
    from src.topic import choose_topic as _choose_topic
except Exception:  # pragma: no cover - topic selector is optional
    _choose_topic = None  # type: ignore

try:
    from src.common import record_video as _record_video
except Exception:  # pragma: no cover
    _record_video = None  # type: ignore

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
        self.explicit_topic: Optional[str] = None
        self._failed_topics: set = set()

    def set_explicit_topic(self, topic: Optional[str]) -> None:
        """Force every Long slot of this run to use one operator-chosen topic."""
        clean = " ".join(str(topic or "").split()).strip()
        self.explicit_topic = clean or None

    def _pick_topic(self, slot_index: int) -> Dict[str, Any]:
        """Operator topic > niche-aware topic selector (history/war mix) > retention-brain archetypes."""
        if self.explicit_topic:
            topic = self.explicit_topic
            return {
                "topic": topic,
                "title": topic[:95],
                "hook_style": "high_tension",
                "visual_style": "parallax_25d",
                "footage_query": topic,
                "archetype": "explicit_topic",
                "category": "operator",
            }
        if callable(_choose_topic):
            try:
                picked = {}
                topic = ""
                for _ in range(4):
                    picked = _choose_topic(allow_builtin_fallback=True)
                    topic = " ".join(str((picked or {}).get("topic") or "").split()).strip()
                    if topic.lower() not in self._failed_topics:
                        break
                    topic = ""
                if topic and not self.brain.is_topic_used(topic):
                    return {
                        "topic": topic,
                        "title": topic[:95],
                        "angle": str((picked or {}).get("angle") or ""),
                        "category": str((picked or {}).get("category") or ""),
                        "hook_style": "high_tension",
                        "visual_style": "parallax_25d",
                        "footage_query": topic,
                        "archetype": "topic_selector",
                    }
            except Exception as exc:
                logger.warning("Topic selector failed, using retention-brain fallback: %s", exc)
        return self.brain.pick_highest_retention_topic(seed_index=slot_index * 3)

    def _plan_for_topic(self, topic_bundle: Dict[str, Any]) -> Dict[str, Any]:
        topic = str(topic_bundle.get("topic") or "Documentary Breakdown")
        if self.llm is None or not hasattr(self.llm, "generate_documentary_plan"):
            raise RuntimeError("Evidence-backed LLM planner is unavailable; synthetic fallback plan is disabled")
        packet_key = hashlib.sha256(topic.casefold().encode("utf-8")).hexdigest()[:16]
        packet_path = self.work_dir / "research" / (packet_key + "_packet.json")
        cache_path = self.state_dir / "plans" / (packet_key + "_plan.json")
        cached = self._load_cached_plan(cache_path)
        if cached is not None:
            logger.info("Reusing saved research and script for '%s' (skipping LLM work)", topic)
            ResearchClient.save_packet(cached.get("research_packet") or {}, packet_path)
            cached["research_packet_path"] = str(packet_path)
            return cached
        packet = ResearchClient(self.config).build_packet(topic)
        ResearchClient.save_packet(packet, packet_path)
        plan = self.llm.generate_documentary_plan(topic, research_packet=packet)
        if not isinstance(plan, dict) or not plan.get("scenes"):
            raise RuntimeError("Evidence-backed LLM planner returned no usable scenes")
        plan["topic"] = topic
        plan.setdefault("title", topic_bundle.get("title") or topic)
        plan["research_packet_path"] = str(packet_path)
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:  # caching is best-effort
            logger.warning("Could not save plan checkpoint: %s", exc)
        return plan

    @staticmethod
    def _load_cached_plan(path: Path, max_age_seconds: int = 3 * 24 * 3600) -> Optional[Dict[str, Any]]:
        """A validated plan saved by an earlier attempt/run (so a render failure never costs a re-write)."""
        try:
            if not path.exists() or time.time() - path.stat().st_mtime > max_age_seconds:
                return None
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("scenes") and isinstance(data.get("research_packet"), dict):
                return data
        except Exception:
            return None
        return None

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
        production_errors: List[Dict[str, Any]] = []

        safe_long_count = max(0, int(long_count))
        safe_short_count = max(0, int(short_count))

        pipeline_cfg = self.config.get("pipeline") if isinstance(self.config.get("pipeline"), dict) else {}
        max_attempts = max(1, min(5, int(pipeline_cfg.get("max_topic_attempts") or 5)))
        time_budget = max(10, int(pipeline_cfg.get("retry_time_budget_minutes") or 75)) * 60
        run_started = time.monotonic()

        for idx in range(1, safe_long_count + 1):
            for attempt in range(1, max_attempts + 1):
                pick = self._pick_topic(idx)
                try:
                    plan = self._plan_for_topic(pick)
                    diag = self.brain.diagnose_and_adapt(plan, metrics=metrics)
                    diagnostics.append(diag)
                    stem = f"long_{stamp}_{idx}_a{attempt}"
                    built = self.factory.build_long_video(plan, stem=stem, slot_index=idx)
                    publish_item = self._enrich_asset_for_publish(built, pick, plan)
                    pub = self.publisher.publish_asset(publish_item)
                    if (pub.get("quality_check") or {}).get("ok"):
                        self.brain.mark_topic_used(pick["topic"])
                        if callable(_record_video):
                            try:
                                _record_video(
                                    topic=pick["topic"],
                                    category=str(pick.get("category") or ""),
                                    video_path=str(built.get("video_path") or ""),
                                    duration_seconds=float(built.get("duration_seconds") or 0.0),
                                )
                            except Exception as exc:
                                logger.warning("Could not record video in topic ledger: %s", exc)
                    long_results.append({**publish_item, "publish": pub, "topic_bundle": pick})
                    break
                except Exception as exc:
                    logger.error("Long slot %d attempt %d/%d blocked before publication: %s", idx, attempt, max_attempts, exc)
                    production_errors.append({"format": "long", "slot": idx, "attempt": attempt, "topic": pick.get("topic"), "status": "blocked_quality", "error": str(exc)})
                    self._failed_topics.add(str(pick.get("topic") or "").strip().lower())
                    if time.monotonic() - run_started > time_budget:
                        logger.warning("Retry time budget used up; not trying another topic in this run")
                        break

        anchor_entry = long_results[0] if long_results else None
        for s_idx in range(1, safe_short_count + 1):
            if anchor_entry and isinstance(anchor_entry.get("plan"), dict):
                pick = anchor_entry["topic_bundle"]
                plan = anchor_entry["plan"]
                try:
                    s_stem = f"short_{stamp}_{s_idx}"
                    s_built = self.factory.build_short_from_long(anchor_entry, plan, stem=s_stem, slot_index=s_idx)
                    s_publish_item = self._enrich_asset_for_publish(s_built, pick, plan)
                    s_publish_item["format"] = "short"
                    s_pub = self.publisher.publish_asset(s_publish_item)
                    if (s_pub.get("quality_check") or {}).get("ok"):
                        self.brain.mark_topic_used(pick["topic"])
                    short_results.append({**s_publish_item, "publish": s_pub, "topic_bundle": pick})
                except Exception as exc:
                    logger.error("Short slot %d blocked: %s", s_idx, exc)
                    production_errors.append({"format": "short", "slot": s_idx, "topic": pick.get("topic"), "status": "blocked_quality", "error": str(exc)})
            else:
                production_errors.append({"format": "short", "slot": s_idx, "status": "blocked_quality", "error": "No successful Long source exists; standalone Short generation is disabled"})

        all_results = long_results + short_results
        youtube_published = sum(1 for item in all_results if ((item.get("publish") or {}).get("youtube") or {}).get("status") == "published")
        facebook_published = sum(1 for item in all_results if ((item.get("publish") or {}).get("facebook") or {}).get("status") == "published")
        quality_blocked = len(production_errors) + sum(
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
            "production_errors": production_errors,
            "long_videos": long_results,
            "short_videos": short_results,
            "retention_diagnostics": diagnostics,
            "active_fixes": self.brain.state.get("active_fixes"),
        }

"""Self-learning retention diagnostics, curiosity/topic scoring, and next-episode auto-correction."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


HIGH_RETENTION_ARCHETYPES: List[Dict[str, Any]] = [
    {
        "archetype": "hidden_mechanism_scale",
        "hook_style": "scale_shock",
        "title_pattern": "Why {subject} Breaks Once It Passes {threshold} (And What Nobody Notices)",
        "hook_line": "In the first 4 seconds, look at what happens when {subject} crosses {threshold}—almost everyone misreads the curve.",
        "visual_style": "math_visual",
        "base_query": "data graph scale comparison engineering",
        "retention_score": 92.0,
    },
    {
        "archetype": "counterintuitive_cause_effect",
        "hook_style": "curiosity_gap",
        "title_pattern": "The Quiet Bottleneck Behind {subject} That Changes Everything",
        "hook_line": "Most explanations of {subject} blame the obvious part—while the real choke point sits hidden in plain sight.",
        "visual_style": "board_sketch",
        "base_query": "industrial bottleneck logistics infrastructure",
        "retention_score": 90.5,
    },
    {
        "archetype": "geography_and_corridor",
        "hook_style": "high_tension",
        "title_pattern": "How One Narrow Corridor Controls {subject} Across the Map",
        "hook_line": "Zoom into this single geographic corridor and watch how {subject} becomes a high-stakes survival game.",
        "visual_style": "live_route_map",
        "base_query": "aerial coastline shipping route map",
        "retention_score": 89.0,
    },
    {
        "archetype": "near_collapse_turning_point",
        "hook_style": "high_tension",
        "title_pattern": "Inside the Moment {subject} Almost Collapsed—And How It Survived",
        "hook_line": "One small miscalculation pushed {subject} to the edge—here is the exact chain reaction that followed.",
        "visual_style": "parallax_25d",
        "base_query": "dramatic storm ocean waves landscape",
        "retention_score": 91.5,
    },
    {
        "archetype": "precision_engineering_secret",
        "hook_style": "curiosity_gap",
        "title_pattern": "How {subject} Works Under Extreme Pressure Without Failing",
        "hook_line": "At extreme pressure, ordinary materials fail fast—watch how {subject} holds together millimeter by millimeter.",
        "visual_style": "render_3d",
        "base_query": "precision mechanical engineering turbine",
        "retention_score": 88.5,
    },
]

CURIOSITY_SUBJECTS: List[Tuple[str, str, str]] = [
    ("Subsea Internet Cables", "1,000x faster than satellite", "undersea cable ocean ship"),
    ("Compound Scaling in Supply Chains", "a 3% delay", "cargo port container ship logistics"),
    ("Deep Ocean Pressure & Hydrothermal Vents", "400 atmospheres", "deep sea hydrothermal vent ocean"),
    ("GPS Atomic Clock Drift", "a billionth of a second", "satellite earth orbit space"),
    ("Jet Engine Turbine Heat", "above metal melting points", "jet turbine engine aerospace"),
    ("Grid Frequency & Blackout Cascades", "0.2 hertz", "high voltage power grid substation"),
    ("Port Chokepoints & Maritime Routes", "a single canal blockage", "container ship strait aerial"),
    ("Semiconductor Lithography Tolerance", "a few nanometers", "cleanroom silicon wafer microchip"),
    ("Desalination Membrane Backpressure", "60 bar osmotic push", "water treatment plant industrial"),
    ("High-Speed Rail Aerodynamic Drag", "350 km/h tunnel pressure", "high speed train railway track"),
    ("Data Center Thermal Density", "100 kilowatts per rack", "server room data center hardware"),
    ("Hydroelectric Dam Head Pressure", "200 meters of water column", "hydroelectric dam reservoir water"),
]


class RetentionBrain:
    """Analyzes retention signals, diagnoses drop-off causes, and writes corrective rules for future videos."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.memory_path = self.state_dir / "retention_brain.json"
        self.state = self._load()

    def _default_state(self) -> Dict[str, Any]:
        return {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "style_scores": {
                "math_visual": 1.15,
                "board_sketch": 1.12,
                "live_route_map": 1.10,
                "parallax_25d": 1.08,
                "render_3d": 1.05,
            },
            "active_fixes": {
                "hook_max_seconds": 4.5,
                "max_words_per_sentence": 16,
                "visual_refresh_seconds": 8.0,
                "ban_abstract_queries": True,
                "enforce_curiosity_gap": True,
                "caption_max_chars": 72,
            },
            "diagnosis_history": [],
            "published_topics": [],
        }

    def _load(self) -> Dict[str, Any]:
        if self.memory_path.exists():
            try:
                data = json.loads(self.memory_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    base = self._default_state()
                    base.update({k: v for k, v in data.items() if v is not None})
                    if isinstance(data.get("style_scores"), dict):
                        base["style_scores"].update(data["style_scores"])
                    if isinstance(data.get("active_fixes"), dict):
                        base["active_fixes"].update(data["active_fixes"])
                    return base
            except Exception:
                pass
        return self._default_state()

    def save(self) -> None:
        self.state["updated_at"] = datetime.now(timezone.utc).isoformat()
        try:
            tmp_path = self.memory_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_path.replace(self.memory_path)
        except Exception:
            try:
                self.memory_path.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

    def mark_topic_used(self, topic: str) -> None:
        clean = " ".join(str(topic or "").split()).strip()
        if not clean:
            return
        used = list(self.state.get("published_topics") or [])
        if clean.lower() not in {u.lower() for u in used}:
            used.append(clean)
        self.state["published_topics"] = used[-500:]
        self.save()

    def is_topic_used(self, topic: str) -> bool:
        clean = " ".join(str(topic or "").split()).strip().lower()
        if not clean:
            return False
        return clean in {str(u).strip().lower() for u in (self.state.get("published_topics") or [])}

    def diagnose_and_adapt(
        self,
        plan: Dict[str, Any],
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        m = metrics or {}
        avg_view_pct = float(m.get("avg_percentage_viewed") or 46.0)
        hook_hold_pct = float(m.get("hook_retention_pct") or 58.0)

        scenes = list(plan.get("scenes") or [])
        issues: List[str] = []
        fixes_applied: List[str] = []

        hook_scene = scenes[0] if scenes else {}
        hook_words = len(str(hook_scene.get("narration") or "").split())
        if hook_hold_pct < 62.0 or hook_words > 24:
            issues.append("Weak early hook or too many setup words before the core payoff.")
            self.state["active_fixes"]["hook_max_seconds"] = 4.0
            self.state["active_fixes"]["enforce_curiosity_gap"] = True
            fixes_applied.append("Tightened opening hook to <= 4.0s with immediate curiosity gap and concrete visual.")

        long_sentences = 0
        for sc in scenes:
            narr = str(sc.get("narration") or "")
            for sent in re.split(r"[.!?]+", narr):
                if len(sent.split()) > 18:
                    long_sentences += 1
        if long_sentences >= 4 or avg_view_pct < 48.0:
            issues.append(f"Detected {long_sentences} dense/long sentences causing mid-video drop-off.")
            self.state["active_fixes"]["max_words_per_sentence"] = 14
            fixes_applied.append("Enforced punchy <= 14-word clauses with clear cause-and-effect transitions.")

        queries = [str(sc.get("footage_query") or "").strip().lower() for sc in scenes if sc.get("footage_query")]
        unique_ratio = (len(set(queries)) / max(1, len(queries))) if queries else 0.0
        abstract_hits = sum(
            1 for q in queries if any(tok in q for tok in ("concept", "idea", "abstract", "3d model", "animation"))
        )
        if unique_ratio < 0.75 or abstract_hits > 0:
            issues.append("Repetitive or abstract visual queries reduce visual-narration match.")
            self.state["active_fixes"]["visual_refresh_seconds"] = 7.0
            self.state["active_fixes"]["ban_abstract_queries"] = True
            fixes_applied.append("Switched to concrete, physical search queries and 7.0s visual refresh cadence.")

        if not issues:
            issues.append("Healthy baseline pacing; reinforcing high-performing visual archetypes.")
            fixes_applied.append("Boosted weight of top-performing visual style and maintained crisp pacing.")

        style_scores = self.state["style_scores"]
        for sc in scenes:
            vt = str(sc.get("visual_type") or "")
            if vt in style_scores:
                delta = 0.04 if avg_view_pct >= 50.0 else -0.02
                style_scores[vt] = round(max(0.75, min(1.6, float(style_scores[vt]) + delta)), 3)

        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "topic": plan.get("topic") or plan.get("title") or "Untitled",
            "avg_percentage_viewed": avg_view_pct,
            "hook_retention_pct": hook_hold_pct,
            "diagnosed_reasons": issues,
            "applied_fixes": fixes_applied,
        }
        hist = list(self.state.get("diagnosis_history") or [])
        hist.append(report)
        self.state["diagnosis_history"] = hist[-50:]
        self.save()
        return report

    def pick_highest_retention_topic(self, seed_index: int = 0) -> Dict[str, Any]:
        style_scores = self.state.get("style_scores") or {}
        ranked_archetypes = sorted(
            HIGH_RETENTION_ARCHETYPES,
            key=lambda a: float(a.get("retention_score", 80.0)) * float(style_scores.get(a.get("visual_style", ""), 1.0)),
            reverse=True,
        )

        for offset in range(len(CURIOSITY_SUBJECTS) * len(ranked_archetypes)):
            subj_tuple = CURIOSITY_SUBJECTS[(seed_index + offset) % len(CURIOSITY_SUBJECTS)]
            arch = ranked_archetypes[(seed_index // len(CURIOSITY_SUBJECTS) + offset) % len(ranked_archetypes)]
            subject, threshold, query = subj_tuple
            topic = f"{subject}: Why {threshold.capitalize()} Changes Everything"
            if not self.is_topic_used(topic):
                title = arch["title_pattern"].format(subject=subject, threshold=threshold)
                hook = arch["hook_line"].format(subject=subject, threshold=threshold)
                return {
                    "topic": topic,
                    "title": title[:95],
                    "hook": hook,
                    "visual_style": arch["visual_style"],
                    "hook_style": arch.get("hook_style", "high_tension"),
                    "footage_query": query,
                    "archetype": arch["archetype"],
                    "predicted_retention_score": round(
                        min(99.0, float(arch["retention_score"]) * float(style_scores.get(arch["visual_style"], 1.0))),
                        1,
                    ),
                }

        idx = len(self.state.get("published_topics") or []) + seed_index + 1
        arch = ranked_archetypes[idx % len(ranked_archetypes)]
        subj, thresh, q = CURIOSITY_SUBJECTS[idx % len(CURIOSITY_SUBJECTS)]
        angles = ["Failure Modes", "Cost Curve", "System Limits", "Hidden Trade-Offs"]
        angle = angles[idx % len(angles)]
        topic = f"{subj} ({angle}): {thresh.capitalize()}"
        return {
            "topic": topic,
            "title": arch["title_pattern"].format(subject=subj, threshold=thresh)[:95],
            "hook": arch["hook_line"].format(subject=subj, threshold=thresh),
            "visual_style": arch["visual_style"],
            "hook_style": arch.get("hook_style", "high_tension"),
            "footage_query": q,
            "archetype": arch["archetype"],
            "predicted_retention_score": 88.0,
        }

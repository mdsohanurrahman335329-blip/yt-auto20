"""Select diverse, evidence-rich 8-12 minute documentary subjects without repeating recent topics."""

from __future__ import annotations

import json
import math
import os
import random
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from .common import cfg as _common_cfg
    from .common import gemini as _common_gemini
    from .common import load_insights as _common_load_insights
    from .common import load_videos as _common_load_videos
except Exception:
    try:
        from common import cfg as _common_cfg
        from common import gemini as _common_gemini
        from common import load_insights as _common_load_insights
        from common import load_videos as _common_load_videos
    except Exception:
        _common_cfg = None
        _common_gemini = None
        _common_load_insights = None
        _common_load_videos = None

QUEUE_FILE = Path(__file__).resolve().parent.parent / "topics_queue.json"
NO_QUEUE_ENV = "YT_AUTO24_NO_TOPIC_QUEUE"  # set by test package so Gemini-path tests stay hermetic

DEFAULT_CATEGORY_MIX: Dict[str, float] = {
    "space": 1.2,
    "ancient_history": 1.2,
    "oceans": 1.0,
    "technology_and_ai": 1.2,
    "wildlife": 1.0,
    "war_and_military_history": 1.0,
    "lost_places_and_civilizations": 1.1,
    "business": 1.0,
    "natural_disasters": 1.0,
    "unsolved_mysteries": 1.0,
}

BUILTIN_DOCUMENTARY_BANK: List[Dict[str, Any]] = [
    {
        "topic": "Operation Mincemeat: The Corpse That Helped Deceive the Axis",
        "angle": "How British planners built a false identity for a dead man to mislead German intelligence about the invasion of Sicily.",
        "category": "war_and_military_history",
        "search_demand": 9,
        "uniqueness": 7,
        "evidence_depth": 9,
    },
    {
        "topic": "The Ghost Army: The Deception Unit of World War II",
        "angle": "How a small US unit used inflatable tanks, sound recordings and radio tricks to fool German forces.",
        "category": "war_and_military_history",
        "search_demand": 8,
        "uniqueness": 8,
        "evidence_depth": 9,
    },
    {
        "topic": "The Zimmermann Telegram and America's Road to World War I",
        "angle": "How one intercepted and decoded message changed US public opinion.",
        "category": "war_and_military_history",
        "search_demand": 8,
        "uniqueness": 8,
        "evidence_depth": 9,
    },
    {
        "topic": "The Christmas Truce of 1914: What Actually Happened",
        "angle": "What letters and diaries from the trenches show about a spontaneous pause in the fighting.",
        "category": "war_and_military_history",
        "search_demand": 9,
        "uniqueness": 7,
        "evidence_depth": 9,
    },
    {
        "topic": "Vasili Arkhipov and the Submarine That Almost Started a Nuclear War",
        "angle": "What happened aboard Soviet submarine B-59 during the Cuban Missile Crisis.",
        "category": "war_and_military_history",
        "search_demand": 9,
        "uniqueness": 8,
        "evidence_depth": 8,
    },
    {
        "topic": "The Navajo Code Talkers of World War II",
        "angle": "How an unwritten language became a code the Japanese never broke.",
        "category": "war_and_military_history",
        "search_demand": 9,
        "uniqueness": 7,
        "evidence_depth": 9,
    },
    {
        "topic": "The Battle of the Teutoburg Forest: The Ambush That Stopped Rome",
        "angle": "How archaeology at Kalkriese changed what we know about the destruction of three Roman legions.",
        "category": "ancient_history",
        "search_demand": 8,
        "uniqueness": 8,
        "evidence_depth": 9,
    },
    {
        "topic": "The Bronze Age Collapse: Who Were the Sea Peoples?",
        "angle": "What Egyptian inscriptions and archaeology say about the sudden fall of Mediterranean powers.",
        "category": "ancient_history",
        "search_demand": 8,
        "uniqueness": 8,
        "evidence_depth": 8,
    },
    {
        "topic": "The Lost Colony of Roanoke: The Settlers Who Vanished",
        "angle": "What archaeology and colonial records suggest happened to the 1587 colonists.",
        "category": "unsolved_mysteries",
        "search_demand": 9,
        "uniqueness": 7,
        "evidence_depth": 8,
    },
    {
        "topic": "The Siege of Leningrad: How a City Survived 872 Days",
        "angle": "How rationing, the Road of Life and civilian effort kept the city alive.",
        "category": "war_and_military_history",
        "search_demand": 8,
        "uniqueness": 7,
        "evidence_depth": 9,
    },
    {
        "topic": "How Deep-Sea Hydrothermal Vents Sustained Early Life",
        "angle": "How extreme mineral-rich ocean vents powered chemical reactions before sunlight mattered.",
        "category": "oceans",
        "search_demand": 8,
        "uniqueness": 8,
        "evidence_depth": 9,
    },
    {
        "topic": "The Engineering Behind Bronze Age Shipwrecks in the Mediterranean",
        "angle": "What sunken cargo reveals about ancient trade routes, metallurgy, and maritime navigation.",
        "category": "ancient_history",
        "search_demand": 8,
        "uniqueness": 8,
        "evidence_depth": 9,
    },
    {
        "topic": "Why Orbital Mechanics Makes Lagrange Points Valuable",
        "angle": "How gravitational balance creates stable parking spots for deep-space observatories.",
        "category": "space",
        "search_demand": 8,
        "uniqueness": 8,
        "evidence_depth": 9,
    },
    {
        "topic": "How Submarine Fiber-Optic Cables Carry Global Internet Traffic",
        "angle": "How thin glass strands across ocean floors survive pressure, anchors, and fault lines.",
        "category": "technology_and_ai",
        "search_demand": 9,
        "uniqueness": 7,
        "evidence_depth": 9,
    },
    {
        "topic": "The Rise and Collapse of Pre-Columbian Earthwork Cities",
        "angle": "What lidar mapping and soil science reveal about large-scale ancient urban planning.",
        "category": "lost_places_and_civilizations",
        "search_demand": 8,
        "uniqueness": 9,
        "evidence_depth": 8,
    },
    {
        "topic": "How Migratory Birds Navigate Across Continents Without Maps",
        "angle": "How magnetic sensing, star patterns, and wind currents guide long-distance migration.",
        "category": "wildlife",
        "search_demand": 8,
        "uniqueness": 7,
        "evidence_depth": 9,
    },
    {
        "topic": "Logistics and Supply Chains That Decided Major Campaigns",
        "angle": "Why fuel, rail capacity, and weather often shaped outcomes more than battlefield tactics.",
        "category": "war_and_military_history",
        "search_demand": 8,
        "uniqueness": 8,
        "evidence_depth": 9,
    },
    {
        "topic": "How Standard Shipping Containers Reshaped Global Trade",
        "angle": "How a single uniform box cut freight costs and transformed ports and manufacturing.",
        "category": "business",
        "search_demand": 8,
        "uniqueness": 8,
        "evidence_depth": 9,
    },
    {
        "topic": "What Triggers Sudden Megathrust Earthquakes and Tsunamis",
        "angle": "How locked tectonic plates build stress over centuries before releasing in minutes.",
        "category": "natural_disasters",
        "search_demand": 9,
        "uniqueness": 7,
        "evidence_depth": 9,
    },
    {
        "topic": "Unexplained Acoustic Signals Recorded in Earth's Oceans",
        "angle": "How hydrophone arrays separate icequakes and marine life from genuine mysteries.",
        "category": "unsolved_mysteries",
        "search_demand": 9,
        "uniqueness": 8,
        "evidence_depth": 8,
    },
]


def _safe_cfg() -> Dict[str, Any]:
    if callable(_common_cfg):
        try:
            loaded = _common_cfg()
            if isinstance(loaded, dict):
                return loaded
        except Exception:
            pass
    return {
        "channel": {"niche": "Science, History, Technology, and Nature Documentaries"},
        "category_mix": dict(DEFAULT_CATEGORY_MIX),
    }


def _safe_load_videos() -> List[Dict[str, Any]]:
    if callable(_common_load_videos):
        try:
            rows = _common_load_videos()
            if isinstance(rows, list):
                return [r for r in rows if isinstance(r, dict)]
        except Exception:
            pass
    return []


def _safe_load_insights() -> Dict[str, Any]:
    if callable(_common_load_insights):
        try:
            data = _common_load_insights()
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"weights": {}, "lessons": []}


def _call_topic_model(prompt: str) -> Any:
    if not callable(_common_gemini):
        raise RuntimeError("No gemini provider callable available")
    raw = _common_gemini(prompt)
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("Empty response from topic model")
        fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
        candidate = fenced.group(1).strip() if fenced else text
        try:
            return json.loads(candidate)
        except Exception:
            start_obj, end_obj = candidate.find("{"), candidate.rfind("}")
            start_arr, end_arr = candidate.find("["), candidate.rfind("]")
            slices: List[str] = []
            if start_obj != -1 and end_obj > start_obj:
                slices.append(candidate[start_obj : end_obj + 1])
            if start_arr != -1 and end_arr > start_arr:
                slices.append(candidate[start_arr : end_arr + 1])
            for sl in slices:
                try:
                    return json.loads(sl)
                except Exception:
                    continue
            raise ValueError("Unable to parse JSON from topic model response")
    raise ValueError(f"Unsupported response type: {type(raw).__name__}")


def _normalise_topic(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value or "").casefold()))


def _topic_is_duplicate(candidate: Any, used: Iterable[Any], threshold: float = 0.78) -> bool:
    norm_cand = _normalise_topic(candidate)
    if not norm_cand:
        return True
    for prior in (_normalise_topic(item) for item in used):
        if not prior:
            continue
        if norm_cand == prior or SequenceMatcher(None, norm_cand, prior).ratio() >= threshold:
            return True
    return False


def _clamp_rating(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
        if not math.isfinite(num):
            return default
        return max(0.0, min(10.0, num))
    except (TypeError, ValueError):
        return default


def _score_idea(idea: Dict[str, Any]) -> float:
    demand = _clamp_rating(idea.get("search_demand"), 0.0)
    uniqueness = _clamp_rating(idea.get("uniqueness"), 0.0)
    depth = _clamp_rating(idea.get("evidence_depth"), 0.0)
    return demand + (1.2 * uniqueness) + (1.5 * depth)


def _format_topic_record(
    item: Dict[str, Any],
    category: str,
    source: str,
) -> Dict[str, Any]:
    topic_str = " ".join(str(item.get("topic") or "").split()).strip()
    angle_str = " ".join(str(item.get("angle") or "").split()).strip()
    if not angle_str:
        angle_str = f"What key mechanisms and historical or scientific evidence explain {topic_str}?"
    cat_str = str(item.get("category") or category or "general").strip()

    demand = _clamp_rating(item.get("search_demand"), 8.0)
    uniqueness = _clamp_rating(item.get("uniqueness"), 8.0)
    depth = _clamp_rating(item.get("evidence_depth"), 8.5)

    return {
        "topic": topic_str,
        "angle": angle_str,
        "category": cat_str,
        "search_demand": demand,
        "uniqueness": uniqueness,
        "evidence_depth": depth,
        "suggested_duration_minutes": "9-12",
        "source": source,
    }


def slot_categories() -> Optional[List[str]]:
    """Categories allowed for this run's daily slot (env YT_AUTO24_SLOT), or None for all."""
    try:
        slot = int(os.environ.get("YT_AUTO24_SLOT", "0"))
    except ValueError:
        return None
    c = _safe_cfg()
    mapping = c.get("slot_categories") or {}
    if not isinstance(mapping, dict):
        return None
    allowed = mapping.get(slot, mapping.get(str(slot)))
    base = c.get("category_mix") or DEFAULT_CATEGORY_MIX
    if not isinstance(base, dict):
        return None
    filtered = [cat for cat in (allowed or []) if cat in base]
    return filtered or None


def pick_category(exclude: Sequence[str] = ()) -> str:
    """Blend configured exploration weights with analytics without dropping new categories."""
    c = _safe_cfg()
    raw_base = c.get("category_mix")
    base = raw_base if isinstance(raw_base, dict) and raw_base else DEFAULT_CATEGORY_MIX

    insights = _safe_load_insights()
    raw_learned = insights.get("weights")
    learned = raw_learned if isinstance(raw_learned, dict) else {}

    observed = [
        float(val)
        for val in learned.values()
        if isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0
    ]
    baseline = (sum(observed) / len(observed)) if observed else 1.0

    categories: List[str] = []
    weights: List[float] = []
    excluded = set(exclude or ())
    allowed = slot_categories()

    for category, prior in base.items():
        if category in excluded:
            continue
        if allowed is not None and category not in allowed:
            continue
        try:
            prior_f = float(prior)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(prior_f) or prior_f <= 0:
            continue

        perf_raw = learned.get(category, baseline)
        try:
            perf_f = float(perf_raw)
        except (TypeError, ValueError):
            perf_f = baseline
        if not math.isfinite(perf_f) or perf_f <= 0:
            perf_f = baseline

        categories.append(str(category))
        weights.append(max(1e-6, prior_f * perf_f / baseline))

    if not categories:
        raise RuntimeError("category_mix has no positive finite category weights")
    return random.choices(categories, weights=weights, k=1)[0]


def queued_topic(
    used: Iterable[Any],
    allowed: Optional[Sequence[str]] = None,
    path: Optional[Path | str] = None,
) -> Optional[Dict[str, Any]]:
    """Next hand-curated topic not yet used (ledger = past videos), matching this slot's categories."""
    if not path and os.environ.get(NO_QUEUE_ENV):
        return None
    target_path = Path(path) if path else QUEUE_FILE
    try:
        queue = json.loads(target_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

    if not isinstance(queue, list):
        return None

    used_list = list(used)
    for item in queue:
        if not isinstance(item, dict):
            continue
        raw_topic = str(item.get("topic") or "").strip()
        if not raw_topic:
            continue
        if allowed and item.get("category") not in allowed:
            continue
        if _topic_is_duplicate(raw_topic, used_list):
            continue
        return _format_topic_record(
            item=item,
            category=str(item.get("category") or ""),
            source="queue",
        )
    return None


def _bank_fallback_topic(used: Iterable[Any], allowed: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    used_list = list(used)
    pool = list(BUILTIN_DOCUMENTARY_BANK)
    random.shuffle(pool)

    if allowed:
        preferred = [entry for entry in pool if entry.get("category") in allowed]
        ordered_pool = preferred + [entry for entry in pool if entry not in preferred]
    else:
        mix = _safe_cfg().get("category_mix")
        mix = mix if isinstance(mix, dict) else {}

        def _weight(entry: Dict[str, Any]) -> float:
            try:
                return float(mix.get(entry.get("category"), 0.5))
            except (TypeError, ValueError):
                return 0.5

        ordered_pool = sorted(pool, key=_weight, reverse=True)  # stable: shuffled order kept within a weight

    for entry in ordered_pool:
        if not _topic_is_duplicate(entry["topic"], used_list):
            return _format_topic_record(
                item=entry,
                category=str(entry.get("category") or "general"),
                source="builtin_bank",
            )

    chosen = ordered_pool[0] if ordered_pool else BUILTIN_DOCUMENTARY_BANK[0]
    base_title = str(chosen["topic"]).strip()
    suffix = f" (Deep Dive {len(used_list) + 1})"
    modified = dict(chosen)
    modified["topic"] = f"{base_title}{suffix}"
    return _format_topic_record(
        item=modified,
        category=str(modified.get("category") or "general"),
        source="builtin_bank_extended",
    )


def choose_topic(allow_builtin_fallback: bool = True) -> Dict[str, Any]:
    """Choose a well-evidenced 9-12 minute documentary topic with queue, LLM, and safe fallback."""
    c = _safe_cfg()
    all_used = [v.get("topic") for v in _safe_load_videos() if isinstance(v, dict) and v.get("topic")]
    allowed_cats = slot_categories()

    queued = queued_topic(all_used, allowed_cats)
    if queued:
        print("topic from curated queue:", queued["topic"])
        return queued

    recent_used = all_used[-160:]
    insights = _safe_load_insights()
    raw_lessons = insights.get("lessons") if isinstance(insights.get("lessons"), list) else []
    lessons = "\n".join("- " + str(item).strip() for item in raw_lessons if str(item).strip())

    channel_cfg = c.get("channel") if isinstance(c.get("channel"), dict) else {}
    niche = str(channel_cfg.get("niche") or "Factual Documentary Channel").strip()

    attempted_categories: List[str] = []
    feedback = ""

    for attempt in range(1, 5):
        try:
            cat = pick_category(exclude=tuple(attempted_categories))
        except RuntimeError:
            break
        attempted_categories.append(cat)

        rejection_note = (
            f"Previous attempt rejected: {feedback}. Address this issue and return a different, valid set of ideas."
            if feedback
            else ""
        )
        prompt = (
            f"You are the research editor for a universal factual documentary channel: {niche}.\n"
            f"Category for this video: {cat}. Pick a specific, well-documented subject within this category.\n"
            "The audience is in the United States. Stay inside the given category and vary the subject from recent videos.\n"
            "Prefer one specific, well-documented real event, operation, person, expedition or mystery with a clear\n"
            "human story, a turning point and primary-source or scholarly evidence, rather than a broad survey.\n"
            "Good topics have a surprising question at their core (what really happened, who decided, why it worked).\n"
            "Propose 8 distinct topic ideas suitable for an original 9-12 minute documentary. For each give:\n"
            "topic, angle (the question the video answers), search_demand (1-10),\n"
            "uniqueness (1-10), evidence_depth (1-10: enough reliable material for a 9-12 minute story).\n"
            "Rules: real and well documented; no conspiracy theories presented as fact; no private living\n"
            f"individuals; no exploiting recent tragedies. Do NOT repeat or lightly rephrase these used topics: {recent_used}\n"
            "Lessons learned from our analytics (apply them):\n"
            f"{lessons or '- none yet'}\n"
            f" {rejection_note}\n"
            'Return JSON object with an ideas array or a top-level JSON list of ideas:\n'
            '{"ideas":[{"topic":"","angle":"","search_demand":0,"uniqueness":0,"evidence_depth":0}]}'
        )

        try:
            response = _call_topic_model(prompt)
        except Exception as exc:
            feedback = (
                f"response_shape=provider_error:{type(exc).__name__}; "
                "idea_count=0; duplicate_count=0; low_score_count=0"
            )
            print(f"topic attempt {attempt}/4 rejected: {feedback}")
            continue

        if isinstance(response, list):
            ideas, response_shape = response, "top_level_list"
        elif isinstance(response, dict) and isinstance(response.get("ideas"), list):
            ideas, response_shape = response["ideas"], "object_ideas_list"
        elif isinstance(response, dict):
            ideas, response_shape = [], "object_missing_ideas_list"
        else:
            ideas, response_shape = [], f"unsupported_{type(response).__name__}"

        candidates = [
            idea
            for idea in ideas
            if isinstance(idea, dict) and str(idea.get("topic") or "").strip()
        ]
        duplicate_count = sum(_topic_is_duplicate(idea.get("topic"), recent_used) for idea in candidates)
        fresh = [idea for idea in candidates if not _topic_is_duplicate(idea.get("topic"), recent_used)]
        low_score_count = sum(
            not str(idea.get("angle") or "").strip() or _score_idea(idea) < 5.0
            for idea in fresh
        )
        valid = [
            idea
            for idea in fresh
            if str(idea.get("angle") or "").strip() and _score_idea(idea) >= 5.0
        ]
        invalid_count = len(ideas) - len(candidates)

        if valid:
            best = max(valid, key=_score_idea)
            return _format_topic_record(item=best, category=cat, source="llm")

        feedback = (
            f"response_shape={response_shape}; idea_count={len(ideas)}; "
            f"duplicate_count={duplicate_count}; low_score_count={low_score_count}; "
            f"invalid_count={invalid_count}"
        )
        print(f"topic attempt {attempt}/4 rejected: {feedback}")

    if allow_builtin_fallback:
        fallback_item = _bank_fallback_topic(all_used, allowed_cats)
        print("topic from built-in documentary bank:", fallback_item["topic"])
        return fallback_item

    raise RuntimeError(
        "topic provider returned no valid non-duplicate documentary ideas after "
        f"{len(attempted_categories)} attempts; last rejection: {feedback or 'no eligible categories'}"
    )

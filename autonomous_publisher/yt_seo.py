"""Dedicated YouTube SEO & metadata generator for Long-form documentaries and Shorts."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional


def _clean_text(value: Any) -> str:
    txt = str(value or "")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _clean_hashtag(raw_tag: Any) -> str:
    s = _clean_text(raw_tag).lstrip("#")
    s = re.sub(r"[^A-Za-z0-9_]+", "", s)
    if not s or len(s) < 2:
        return ""
    return f"#{s}"


def _extract_json(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, flags=re.IGNORECASE)
    cand = fenced.group(1).strip() if fenced else raw.strip()
    try:
        obj = json.loads(cand)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start, end = cand.find("{"), cand.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cand[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def _keywords_from_topic(topic: str, scenes: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    blob = f"{topic} " + " ".join(
        str(s.get("on_screen_text") or s.get("stage") or "") for s in (scenes or [])[:8]
    )
    tokens = re.findall(r"[A-Za-z0-9]+", blob.lower())
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "into", "when", "where",
        "what", "which", "have", "has", "had", "were", "was", "are", "is", "been",
        "their", "there", "about", "after", "before", "over", "under", "through",
        "why", "how", "inside", "hidden", "truth", "video", "shorts", "part", "story",
    }
    freq: Dict[str, int] = {}
    for tok in tokens:
        if len(tok) >= 3 and tok not in stop:
            freq[tok] = freq.get(tok, 0) + 1
    ranked = sorted(freq.keys(), key=lambda k: (-freq[k], -len(k), k))
    return ranked[:12]


def _build_chapters(scenes: List[Dict[str, Any]], is_short: bool) -> str:
    if is_short or not scenes:
        return ""
    lines: List[str] = ["", "Chapters:"]
    cursor_sec = 0
    used_times = set()
    for idx, sc in enumerate(scenes[:10], start=1):
        if idx == 1:
            cursor_sec = 0
        mm = cursor_sec // 60
        ss = cursor_sec % 60
        stamp = f"{mm:02d}:{ss:02d}"
        if stamp in used_times:
            cursor_sec += max(20, int(sc.get("duration_seconds") or 30))
            mm = cursor_sec // 60
            ss = cursor_sec % 60
            stamp = f"{mm:02d}:{ss:02d}"
            if stamp in used_times:
                continue
        used_times.add(stamp)
        raw_label = _clean_text(sc.get("on_screen_text") or sc.get("stage") or f"Part {idx}")
        raw_label = re.sub(r"[^A-Za-z0-9\s:_-]", "", raw_label).strip()[:42] or f"Segment {idx}"
        lines.append(f"{stamp} {raw_label}")
        dur = int(sc.get("duration_seconds") or 35)
        cursor_sec += max(15, min(120, dur))
    return "\n".join(lines) if len(lines) > 2 else ""


def _fit_youtube_tags(raw_tags: List[str], topic: str, is_short: bool) -> List[str]:
    base_pool = [
        topic,
        f"{topic} documentary",
        f"{topic} explained",
        "documentary",
        "science documentary",
        "hidden facts",
        "deep dive",
    ]
    if is_short:
        base_pool.extend(["shorts", "youtube shorts", "facts shorts", "quick breakdown"])
    else:
        base_pool.extend(["full documentary", "visual breakdown", "history and science"])

    combined: List[str] = []
    seen = set()
    for item in list(raw_tags) + base_pool:
        clean = re.sub(r"[#<>]", "", _clean_text(item))
        clean = clean[:48].strip(" ,-")
        if len(clean) < 2:
            continue
        low = clean.lower()
        if low in seen:
            continue
        # YouTube total tag string limit is ~500 chars; keep safe margin at 430 chars
        projected_len = sum(len(t) + 1 for t in combined) + len(clean) + 1
        if projected_len > 430:
            break
        seen.add(low)
        combined.append(clean)
        if len(combined) >= 18:
            break
    return combined


def generate_youtube_metadata(
    topic: str,
    plan: Optional[Dict[str, Any]] = None,
    llm_client: Any = None,
    is_short: bool = False,
    hook_style: str = "high_tension",
) -> Dict[str, Any]:
    """Generates #1-grade YouTube Title, Description (with chapters), Tags, and Hashtags."""
    clean_topic = _clean_text(topic) or "Hidden Systems and Scale"
    p_dict = plan if isinstance(plan, dict) else {}
    scenes = p_dict.get("scenes") if isinstance(p_dict.get("scenes"), list) else []
    plan_hook = _clean_text(p_dict.get("hook"))
    kw_list = _keywords_from_topic(clean_topic, scenes)

    if is_short:
        default_title = f"{clean_topic[:72]} | Quick Breakdown" if len(clean_topic) <= 72 else f"{clean_topic[:88]}..."
        default_title = default_title[:100]
        hook_line = (
            plan_hook[:170]
            if len(plan_hook) >= 15
            else f"Most people miss what happens inside {clean_topic} in the first few seconds."
        )
        body_line = (
            f"A fast, clear visual breakdown of {clean_topic}—focusing on the key turning point, "
            f"real numbers, and why it matters."
        )
        hashtags = ["#Shorts", "#Documentary", "#Facts", "#Explained"]
    else:
        if hook_style == "curiosity_gap":
            default_title = f"Why {clean_topic} Works Differently Than You Think"
        elif hook_style == "scale_shock":
            default_title = f"The True Scale of {clean_topic} (Visual Breakdown)"
        else:
            default_title = f"{clean_topic}: What Actually Happens Beneath the Surface"
        default_title = default_title[:98]
        hook_line = (
            plan_hook[:200]
            if len(plan_hook) >= 15
            else f"What happens when you look closely at {clean_topic}? Behind the surface lies a chain "
            f"of real-world forces that explain the outcome."
        )
        body_line = (
            f"In this breakdown of {clean_topic}, we trace how key variables interact, where common "
            f"assumptions break down, and what the evidence shows step by step."
        )
        hashtags = ["#Documentary", "#Explained", "#Science", "#DeepDive"]

    chapters_block = _build_chapters(scenes, is_short=is_short)
    default_desc = (
        f"{hook_line}\n\n"
        f"{body_line}"
        f"{chapters_block}\n\n"
        f"{' '.join(hashtags)}"
    ).strip()[:4800]
    default_tags = _fit_youtube_tags(kw_list, clean_topic, is_short=is_short)

    if llm_client is not None and hasattr(llm_client, "generate_text"):
        try:
            fmt_label = "YouTube Short (<60s)" if is_short else "YouTube Long-form Documentary (8-12 min)"
            sys_p = (
                "You are a top YouTube retention and SEO strategist. Write high-CTR titles without clickbait "
                "lies, strong first-two-line descriptions, and accurate search tags. Output JSON only."
            )
            usr_p = (
                f"Format: {fmt_label}\n"
                f"Topic: {clean_topic}\n"
                f"Hook style: {hook_style}\n"
                f"Top keywords: {', '.join(kw_list[:8])}\n"
                "Return JSON with keys: 'title' (<=95 chars), 'hook_line', 'summary_line', "
                "'tags' (list of 10-15 short phrases), 'hashtags' (list of 3-5 hashtags starting with #)."
            )
            raw_out = llm_client.generate_text(system_prompt=sys_p, user_prompt=usr_p)
            parsed = _extract_json(raw_out)
            if parsed:
                ai_title = _clean_text(parsed.get("title"))[:98]
                ai_hook = _clean_text(parsed.get("hook_line"))
                ai_sum = _clean_text(parsed.get("summary_line"))
                ai_tags = parsed.get("tags") if isinstance(parsed.get("tags"), list) else []
                ai_tags = [_clean_text(t) for t in ai_tags if _clean_text(t)]
                raw_hash = parsed.get("hashtags") if isinstance(parsed.get("hashtags"), list) else []
                ai_hash = [h for h in (_clean_hashtag(x) for x in raw_hash) if h][:5]

                final_title = ai_title if len(ai_title) >= 8 else default_title
                final_hook = ai_hook if len(ai_hook) >= 12 else hook_line
                final_sum = ai_sum if len(ai_sum) >= 15 else body_line
                final_tags = _fit_youtube_tags(ai_tags + kw_list, clean_topic, is_short=is_short)
                final_hash = ai_hash if ai_hash else hashtags
                if is_short and "#Shorts" not in {x.lower() for x in final_hash}:
                    final_hash = ["#Shorts"] + final_hash[:4]

                final_desc = (
                    f"{final_hook}\n\n"
                    f"{final_sum}"
                    f"{chapters_block}\n\n"
                    f"{' '.join(final_hash)}"
                ).strip()[:4800]

                return {
                    "platform": "youtube",
                    "format": "short" if is_short else "long",
                    "title": final_title,
                    "description": final_desc,
                    "tags": final_tags,
                    "hashtags": final_hash,
                }
        except Exception:
            pass

    return {
        "platform": "youtube",
        "format": "short" if is_short else "long",
        "title": default_title,
        "description": default_desc,
        "tags": default_tags,
        "hashtags": hashtags,
    }

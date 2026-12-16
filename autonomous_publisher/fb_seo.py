"""Dedicated Facebook Page SEO, caption & metadata generator for Reels and Long/Mid videos."""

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


def _build_fb_hashtags(topic: str, is_reel: bool) -> List[str]:
    words = [w for w in re.findall(r"[A-Za-z0-9]+", (topic or "").lower()) if len(w) >= 4]
    stop = {"with", "from", "into", "what", "when", "where", "why", "how", "this", "that", "your"}
    picked: List[str] = []
    for w in words:
        if w not in stop:
            tag = _clean_hashtag(w.capitalize())
            if tag and tag not in picked:
                picked.append(tag)
        if len(picked) >= 2:
            break

    base = ["#Reels", "#FacebookReels", "#ViralFacts", "#Storytelling"] if is_reel else [
        "#Documentary", "#Storytime", "#DidYouKnow", "#VisualStory"
    ]
    out: List[str] = []
    seen = set()
    for h in picked + base:
        low = h.lower()
        if low not in seen:
            seen.add(low)
            out.append(h)
        if len(out) >= 5:
            break
    return out


def generate_facebook_metadata(
    topic: str,
    plan: Optional[Dict[str, Any]] = None,
    llm_client: Any = None,
    is_reel: bool = False,
    hook_style: str = "high_tension",
) -> Dict[str, Any]:
    """Generates Facebook Page title, above-the-fold caption, engagement prompt, tags & hashtags."""
    clean_topic = _clean_text(topic) or "Hidden Real-World Mystery"
    p_dict = plan if isinstance(plan, dict) else {}
    scenes = p_dict.get("scenes") if isinstance(p_dict.get("scenes"), list) else []
    plan_hook = _clean_text(p_dict.get("hook"))

    if is_reel:
        title = clean_topic[:85]
        opener = plan_hook[:160] if len(plan_hook) >= 15 else f"Wait until you see what happens inside {clean_topic}."
        story_line = "Every detail shifts the picture faster than most people expect."
        discussion_q = "Would you have spotted this earlier? Drop your thoughts below."
    else:
        if hook_style == "curiosity_gap":
            title = f"The Hidden Side of {clean_topic}"
        elif hook_style == "scale_shock":
            title = f"How Big Is {clean_topic} Really?"
        else:
            title = f"Inside {clean_topic}: What Most People Miss"
        title = title[:95]
        opener = (
            plan_hook[:180]
            if len(plan_hook) >= 15
            else f"Look closely at {clean_topic}—there is more going on beneath the surface than it seems."
        )
        story_line = (
            f"We break down {clean_topic} step by step with clear visuals so you can see how the "
            f"key forces connect."
        )
        discussion_q = "Which part surprised you most? Share this with someone who loves deep stories."

    hashtags = _build_fb_hashtags(clean_topic, is_reel=is_reel)
    tags = [h.lstrip("#") for h in hashtags] + [clean_topic[:45], "documentary", "storytelling"]
    dedup_tags: List[str] = []
    seen_t = set()
    for t in tags:
        ct = _clean_text(t)
        if ct and ct.lower() not in seen_t:
            seen_t.add(ct.lower())
            dedup_tags.append(ct)
        if len(dedup_tags) >= 12:
            break

    description = (
        f"{opener}\n"
        f"{story_line}\n\n"
        f"{discussion_q}\n\n"
        f"{' '.join(hashtags)}"
    ).strip()[:1950]

    if llm_client is not None and hasattr(llm_client, "generate_text"):
        try:
            fmt_label = "Facebook Reel (short vertical video)" if is_reel else "Facebook Page video"
            sys_p = (
                "You are a Facebook Page growth editor. Write scroll-stopping openers for the first two "
                "lines before 'See more', clear conversational storytelling, and a natural comment prompt. "
                "Output JSON only."
            )
            usr_p = (
                f"Format: {fmt_label}\n"
                f"Topic: {clean_topic}\n"
                f"Hook style: {hook_style}\n"
                f"Scene count: {len(scenes)}\n"
                "Return JSON with keys: 'title' (<=90 chars), 'opener', 'story_line', "
                "'discussion_question', 'hashtags' (list of 3-5 hashtags starting with #)."
            )
            raw_out = llm_client.generate_text(system_prompt=sys_p, user_prompt=usr_p)
            parsed = _extract_json(raw_out)
            if parsed:
                ai_title = _clean_text(parsed.get("title"))[:95]
                ai_open = _clean_text(parsed.get("opener"))
                ai_story = _clean_text(parsed.get("story_line"))
                ai_q = _clean_text(parsed.get("discussion_question"))
                raw_hash = parsed.get("hashtags") if isinstance(parsed.get("hashtags"), list) else []
                ai_hash = [h for h in (_clean_hashtag(x) for x in raw_hash) if h][:5]

                f_title = ai_title if len(ai_title) >= 6 else title
                f_open = ai_open if len(ai_open) >= 10 else opener
                f_story = ai_story if len(ai_story) >= 12 else story_line
                f_q = ai_q if len(ai_q) >= 10 else discussion_q
                f_hash = ai_hash if ai_hash else hashtags
                if is_reel and "#Reels" not in {x.lower() for x in f_hash}:
                    f_hash = ["#Reels"] + f_hash[:4]

                f_desc = (
                    f"{f_open}\n"
                    f"{f_story}\n\n"
                    f"{f_q}\n\n"
                    f"{' '.join(f_hash)}"
                ).strip()[:1950]

                return {
                    "platform": "facebook",
                    "format": "reel" if is_reel else "video",
                    "title": f_title,
                    "description": f_desc,
                    "tags": dedup_tags,
                    "hashtags": f_hash,
                }
        except Exception:
            pass

    return {
        "platform": "facebook",
        "format": "reel" if is_reel else "video",
        "title": title,
        "description": description,
        "tags": dedup_tags,
        "hashtags": hashtags,
    }

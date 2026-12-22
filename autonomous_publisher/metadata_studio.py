"""SEO title, description, tags, and high-CTR thumbnail generator for Longs & Shorts."""

from __future__ import annotations

import json

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore
    ImageFont = None  # type: ignore

try:
    from autonomous_publisher.fb_seo import generate_facebook_metadata
except Exception:
    generate_facebook_metadata = None  # type: ignore

try:
    from autonomous_publisher.yt_seo import generate_youtube_metadata
except Exception:
    generate_youtube_metadata = None  # type: ignore

try:
    from autonomous_publisher.thumbnail import ThumbnailEngine
except Exception:
    ThumbnailEngine = None  # type: ignore


def _load_font(size: int) -> Any:
    if ImageFont is None:
        return None
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "arial.ttf",
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default()
    except Exception:
        return None


def _clean_keywords(text: str) -> List[str]:
    words = [
        w.lower()
        for w in re.findall(r"[A-Za-z0-9]+", str(text or ""))
        if len(w) > 2
    ]
    dedup: List[str] = []
    for w in words:
        if w not in dedup:
            dedup.append(w)
    return dedup


class MetadataAndThumbnailStudio:
    """Generates platform-ready titles, descriptions, tags, and thumbnails for Long and Short videos."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, llm_client: Any = None) -> None:
        self.config: Dict[str, Any] = config or {}
        self.llm_client = llm_client
        self.thumb_engine = ThumbnailEngine(config=self.config) if ThumbnailEngine is not None else None

    def build_package(
        self,
        plan: Dict[str, Any],
        format_type: str = "long",
        slot_index: int = 1,
    ) -> Dict[str, Any]:
        topic = str(plan.get("topic") or "Documentary Breakdown").strip()
        base_title = str(plan.get("title") or topic).strip()
        kw_list = _clean_keywords(f"{topic} {base_title}")
        primary_kw = " ".join(kw_list[:3]) if kw_list else "documentary science"
        is_short = str(format_type or "long").strip().lower() == "short"
        hook_style = str(plan.get("hook_style") or "high_tension")

        if is_short:
            fallback_title = f"{primary_kw.title()} Explained in 45s #{slot_index}"[:95]
            fallback_tags = (kw_list[:8] + ["shorts", "history", "documentary", "true story", "facts"])[:15]
            fallback_desc = (
                f"{fallback_title}\n\n"
                f"Watch the visual breakdown of {topic}—built to show the exact cause and effect in seconds.\n\n"
                f"#Shorts #{''.join(kw_list[:2]).title()} #History #Documentary #TrueStory"
            )
        else:
            fallback_title = base_title if len(base_title) <= 92 else f"{base_title[:88]}..."
            scenes = list(plan.get("scenes") or [])
            chapters: List[str] = ["00:00 Hook & Core Mystery"]
            cur_sec = 0
            for idx, sc in enumerate(scenes[:8], start=1):
                dur = int(float(sc.get("duration_seconds") or 45))
                if idx > 1:
                    mm = cur_sec // 60
                    ss = cur_sec % 60
                    stage_lbl = str(sc.get("stage") or f"Part {idx}").replace("_", " ").title()
                    chapters.append(f"{mm:02d}:{ss:02d} {stage_lbl}")
                cur_sec += dur

            fallback_tags = (
                kw_list[:10]
                + [
                    "documentary",
                    "history",
                    "untold stories",
                    "true story",
                    "deep dive",
                ]
            )[:18]

            fallback_desc = (
                f"{fallback_title}\n\n"
                f"An in-depth documentary exploring {topic}. Every claim is backed by cited sources, and every scene "
                f"pairs clear narration with licensed archival footage and photographs.\n\n"
                "Chapters:\n"
                + "\n".join(chapters)
                + "\n\n"
                + " ".join(f"#{t}" for t in fallback_tags[:6])
            )

        yt_meta: Dict[str, Any] = {
            "platform": "youtube",
            "format": "short" if is_short else "long",
            "title": fallback_title,
            "description": fallback_desc,
            "tags": fallback_tags,
        }
        if callable(generate_youtube_metadata):
            try:
                generated_yt = generate_youtube_metadata(
                    topic=topic,
                    plan=plan,
                    llm_client=self.llm_client,
                    is_short=is_short,
                    hook_style=hook_style,
                )
                if isinstance(generated_yt, dict) and generated_yt.get("title"):
                    yt_meta = generated_yt
            except Exception:
                pass

        fb_meta: Dict[str, Any] = {
            "platform": "facebook",
            "format": "reel" if is_short else "video",
            "title": fallback_title[:95],
            "description": fallback_desc[:1950],
            "tags": fallback_tags[:12],
        }
        if callable(generate_facebook_metadata):
            try:
                generated_fb = generate_facebook_metadata(
                    topic=topic,
                    plan=plan,
                    llm_client=self.llm_client,
                    is_reel=is_short,
                    hook_style=hook_style,
                )
                if isinstance(generated_fb, dict) and generated_fb.get("title"):
                    fb_meta = generated_fb
            except Exception:
                pass

        title_options: List[str] = []
        if not is_short and self.llm_client is not None and hasattr(self.llm_client, "generate_text"):
            try:
                raw = self.llm_client.generate_text(
                    system_prompt="You write honest, curiosity-driven YouTube titles for history documentaries. Output JSON only.",
                    user_prompt=(
                        f"Topic: {topic}\nHook: {plan.get('hook') or ''}\n"
                        "Give 4 alternative YouTube titles (max 70 characters each). Each must promise only what the video "
                        "delivers: no false claims, no ALL CAPS, no clickbait lies. Mix a question, a surprising fact, and a "
                        'story framing. Return JSON: {"titles":["..."]}'
                    ),
                )
                match = re.search(r"\{[\s\S]*\}", str(raw or ""))
                data = json.loads(match.group(0)) if match else {}
                title_options = [" ".join(str(t).split())[:95] for t in (data.get("titles") or []) if str(t).strip()][:4]
            except Exception:
                title_options = []

        return {
            "title_options": title_options,
            "title": str(yt_meta.get("title") or fallback_title),
            "description": str(yt_meta.get("description") or fallback_desc),
            "tags": list(yt_meta.get("tags") or fallback_tags),
            "primary_keyword": primary_kw,
            "yt_metadata": yt_meta,
            "fb_metadata": fb_meta,
        }

    def render_thumbnail(
        self,
        title_text: str,
        out_path: Path,
        format_type: str = "long",
        badge_text: str = "SHOW DON'T TELL",
        plan: Optional[Dict[str, Any]] = None,
        platform: str = "youtube",
    ) -> str:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        is_short = str(format_type or "long").strip().lower() == "short"

        if self.thumb_engine is not None and not is_short:
            try:
                built = self.thumb_engine.generate_thumbnail(
                    topic=str(title_text or "Documentary Breakdown"),
                    out_path=str(out_path),
                    plan=plan,
                    platform=platform,
                    is_short=False,
                    hook_style=str((plan or {}).get("hook_style") or "high_tension"),
                )
                if built and os.path.exists(built) and os.path.getsize(built) > 4096:
                    return built
            except Exception:
                pass

        if Image is None or ImageDraw is None:
            return ""

        w, h = (1080, 1920) if is_short else (1280, 720)
        img = Image.new("RGB", (w, h), color=(11, 17, 30))
        draw = ImageDraw.Draw(img)

        if is_short:
            for y in range(h):
                t = y / max(1, h - 1)
                color = (int(7 + 8 * t), int(13 + 13 * t), int(31 + 28 * t))
                draw.line((0, y, w, y), fill=color)
            for index in range(96):
                x = (index * 211 + 97) % w
                y = (index * 487 + 137) % h
                radius = 1 + (1 if index % 11 == 0 else 0)
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(102, 151, 205))
            # A simple local orbital-galaxy illustration adds subject-specific visual structure
            # without fetching stock imagery or relying on a paid image service.
            center_x, center_y = 540, 1350
            for index in range(11):
                rx = 390 - index * 23
                ry = 220 - index * 12
                color = (35 + index * 5, 85 + index * 7, 170 + index * 6)
                draw.arc(
                    (center_x - rx, center_y - ry, center_x + rx, center_y + ry),
                    start=12 + index * 7,
                    end=315 + index * 3,
                    fill=color,
                    width=3 + (index % 3),
                )
            draw.ellipse((448, 1258, 632, 1442), fill=(24, 38, 76), outline=(244, 194, 72), width=5)
            draw.ellipse((488, 1298, 592, 1402), fill=(244, 194, 72))

        draw.rectangle([28, 28, w - 28, h - 28], outline=(245, 158, 11), width=6)
        draw.rectangle([60, 64, 430, 118], fill=(239, 68, 68))

        badge_font = _load_font(26 if not is_short else 30)
        headline_font = _load_font(56 if not is_short else 64)
        sub_font = _load_font(28)

        draw.text((78, 76), badge_text[:24], fill=(255, 255, 255), font=badge_font)

        clean_words = [re.sub(r"[^A-Za-z0-9+%-]", "", wrd) for wrd in str(title_text).split()]
        clean_words = [wr for wr in clean_words if wr]
        punch = " ".join(clean_words[:4]).upper() or "HIDDEN TRUTH"

        lines: List[str] = []
        cur = ""
        max_chars = 16 if not is_short else 12
        for wr in punch.split():
            cand = f"{cur} {wr}".strip()
            if len(cand) <= max_chars:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = wr
        if cur:
            lines.append(cur)

        y_top = 185 if not is_short else 420
        for ln in lines[:4]:
            draw.text((68, y_top), ln, fill=(250, 204, 21), font=headline_font)
            y_top += 76 if not is_short else 84

        draw.text(
            (68, h - 105),
            "EVIDENCE, NOT A PHOTOGRAPH" if is_short else "FULL VISUAL BREAKDOWN",
            fill=(16, 185, 129),
            font=sub_font,
        )
        img.save(str(out_path))
        return str(out_path)

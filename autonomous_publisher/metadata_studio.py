"""SEO title, description, tags, and high-CTR thumbnail generator for Longs & Shorts."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore
    ImageFont = None  # type: ignore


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

        if format_type == "short":
            title = f"{primary_kw.title()} Explained in 45s #{slot_index}"[:95]
            tags = (kw_list[:8] + ["shorts", "documentary", "explained", "science", "facts"])[:15]
            description = (
                f"{title}\n\n"
                f"Watch the visual breakdown of {topic}—built to show the exact cause and effect in seconds.\n\n"
                f"#Shorts #{''.join(kw_list[:2]).title()} #Documentary #Science #Explained"
            )
        else:
            title = base_title if len(base_title) <= 92 else f"{base_title[:88]}..."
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

            tags = (
                kw_list[:10]
                + [
                    "documentary",
                    "visual essay",
                    "how it works",
                    "science documentary",
                    "deep dive",
                ]
            )[:18]

            description = (
                f"{title}\n\n"
                f"An in-depth visual documentary exploring {topic}. Every scene pairs clear narration "
                f"with real-world footage, diagrams, and quantitative scale so you can see how the system works.\n\n"
                "Chapters:\n"
                + "\n".join(chapters)
                + "\n\n"
                + " ".join(f"#{t}" for t in tags[:6])
            )

        return {
            "title": title,
            "description": description,
            "tags": tags,
            "primary_keyword": primary_kw,
        }

    def render_thumbnail(
        self,
        title_text: str,
        out_path: Path,
        format_type: str = "long",
        badge_text: str = "SHOW DON'T TELL",
    ) -> str:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if Image is None or ImageDraw is None:
            return ""

        w, h = (1080, 1920) if format_type == "short" else (1280, 720)
        img = Image.new("RGB", (w, h), color=(11, 17, 30))
        draw = ImageDraw.Draw(img)

        draw.rectangle([28, 28, w - 28, h - 28], outline=(245, 158, 11), width=6)
        draw.rectangle([60, 64, 430, 118], fill=(239, 68, 68))

        badge_font = _load_font(26 if format_type == "long" else 30)
        headline_font = _load_font(56 if format_type == "long" else 64)
        sub_font = _load_font(28)

        draw.text((78, 76), badge_text[:24], fill=(255, 255, 255), font=badge_font)

        clean_words = [re.sub(r"[^A-Za-z0-9+%-]", "", wrd) for wrd in str(title_text).split()]
        clean_words = [wr for wr in clean_words if wr]
        punch = " ".join(clean_words[:4]).upper() or "HIDDEN TRUTH"

        lines: List[str] = []
        cur = ""
        max_chars = 16 if format_type == "long" else 12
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

        y_top = 185 if format_type == "long" else 420
        for ln in lines[:4]:
            draw.text((68, y_top), ln, fill=(250, 204, 21), font=headline_font)
            y_top += 76 if format_type == "long" else 84

        draw.text(
            (68, h - 105),
            "FULL VISUAL BREAKDOWN",
            fill=(16, 185, 129),
            font=sub_font,
        )
        img.save(str(out_path))
        return str(out_path)

"""A-to-Z autonomous thumbnail generator for YouTube and Facebook Page."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

logger = logging.getLogger(__name__)

_FONT_CANDIDATES: List[str] = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
]

_THEME_PALETTES: List[Dict[str, Any]] = [
    {
        "name": "ocean_cyan",
        "keywords": ("maldives", "ocean", "sea", "water", "wave", "reef", "atoll", "island", "underwater", "deep", "tide", "marine"),
        "bg_top": (7, 24, 42),
        "bg_bottom": (3, 10, 20),
        "accent": (0, 229, 255),
        "secondary": (255, 196, 0),
        "badge_bg": (0, 145, 185),
    },
    {
        "name": "mystery_crimson",
        "keywords": ("mystery", "secret", "hidden", "dark", "unknown", "threat", "danger", "collapse", "warning", "unsolved", "twist"),
        "bg_top": (34, 9, 16),
        "bg_bottom": (10, 4, 8),
        "accent": (255, 64, 92),
        "secondary": (255, 210, 63),
        "badge_bg": (185, 28, 52),
    },
    {
        "name": "science_electric",
        "keywords": ("science", "physics", "space", "orbit", "quantum", "data", "math", "energy", "ai", "tech", "system", "scale"),
        "bg_top": (12, 18, 46),
        "bg_bottom": (5, 8, 22),
        "accent": (99, 179, 255),
        "secondary": (52, 235, 180),
        "badge_bg": (37, 99, 235),
    },
    {
        "name": "nature_emerald",
        "keywords": ("forest", "jungle", "wildlife", "nature", "earth", "climate", "valley", "mountain", "animal", "ecosystem"),
        "bg_top": (9, 31, 22),
        "bg_bottom": (4, 13, 10),
        "accent": (45, 235, 145),
        "secondary": (255, 204, 51),
        "badge_bg": (16, 138, 86),
    },
    {
        "name": "history_amber",
        "keywords": ("history", "ancient", "empire", "civilization", "ruins", "war", "king", "era", "century", "artifact"),
        "bg_top": (42, 24, 8),
        "bg_bottom": (15, 9, 4),
        "accent": (255, 178, 36),
        "secondary": (255, 92, 64),
        "badge_bg": (180, 96, 12),
    },
]


def _clean_line(txt: Any) -> str:
    s = re.sub(r"\s+", " ", str(txt or "")).strip()
    s = re.sub(r"[^\x20-\x7E]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        return max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    except Exception:
        return max(1, len(text) * 10), 20


def _select_palette(topic: str, hook_style: str = "high_tension") -> Dict[str, Any]:
    low = f"{topic} {hook_style}".lower()
    tokens = set(re.findall(r"[a-z0-9]+", low))
    best: Optional[Dict[str, Any]] = None
    best_score = 0
    for pal in _THEME_PALETTES:
        score = sum(1 for kw in pal["keywords"] if kw in tokens or kw in low)
        if score > best_score:
            best_score = score
            best = pal
    if best and best_score > 0:
        return best
    digest = hashlib.md5(low.encode("utf-8")).hexdigest()
    return _THEME_PALETTES[int(digest[:4], 16) % len(_THEME_PALETTES)]


def _extract_punchy_headline(topic: str, plan: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """Returns (kicker_badge, punchy_2_to_4_word_headline) for high-CTR visual clarity."""
    clean_t = _clean_line(topic) or "HIDDEN SYSTEM"
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "into", "when", "where",
        "what", "which", "have", "has", "had", "were", "was", "are", "is", "been",
        "their", "there", "about", "after", "before", "over", "under", "through",
        "why", "how", "of", "in", "on", "at", "to", "a", "an",
    }
    words = [w.upper() for w in re.findall(r"[A-Za-z0-9]+", clean_t) if len(w) >= 2]
    meaningful = [w for w in words if w.lower() not in stop]

    if len(meaningful) >= 3:
        headline = " ".join(meaningful[:3])
    elif len(meaningful) >= 1:
        headline = " ".join(meaningful[:2])
    else:
        headline = " ".join(words[:3]) or "DEEP DIVE"

    if len(headline) > 22:
        headline = headline[:22].rsplit(" ", 1)[0].strip() or headline[:20]

    # Kicker badge (short 1-2 word tag)
    kicker = "REVEALED"
    if isinstance(plan, dict):
        p_title = _clean_line(plan.get("title"))
        if any(k in p_title.lower() for k in ("secret", "hidden", "mystery")):
            kicker = "HIDDEN TRUTH"
        elif any(k in p_title.lower() for k in ("scale", "numbers", "risk", "danger")):
            kicker = "HIGH STAKES"
        elif any(k in p_title.lower() for k in ("how", "inside", "works")):
            kicker = "INSIDE LOOK"
    return kicker, headline


def _find_best_visual_asset(
    plan: Optional[Dict[str, Any]],
    work_dir: Path,
) -> Optional[Path]:
    """Finds a usable image/frame already fetched or rendered in work_dir."""
    candidates: List[Path] = []
    if isinstance(plan, dict):
        for sc in plan.get("scenes") or []:
            if isinstance(sc, dict):
                for key in ("image_path", "frame_path", "visual_path", "media_path"):
                    val = sc.get(key)
                    if val:
                        p = Path(str(val))
                        if p.exists() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                            candidates.append(p)

    for folder_name in ("footage_cache", "build/frames", "build", "render_cache"):
        d = work_dir / folder_name
        if d.exists() and d.is_dir():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                found = sorted(d.glob(ext), key=lambda x: x.stat().st_size if x.exists() else 0, reverse=True)
                for f in found[:6]:
                    if f not in candidates and f.stat().st_size > 15_000:
                        candidates.append(f)

    for c in candidates:
        try:
            with Image.open(c) as im:
                w, h = im.size
                if w >= 320 and h >= 200:
                    return c
        except Exception:
            continue
    return None


def _make_gradient_bg(width: int, height: int, top_rgb: Tuple[int, int, int], bot_rgb: Tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (width, height), top_rgb)
    px = img.load()
    for y in range(height):
        t = y / max(1, height - 1)
        r = int(round(top_rgb[0] * (1.0 - t) + bot_rgb[0] * t))
        g = int(round(top_rgb[1] * (1.0 - t) + bot_rgb[1] * t))
        b = int(round(top_rgb[2] * (1.0 - t) + bot_rgb[2] * t))
        for x in range(width):
            px[x, y] = (r, g, b)
    return img


def _draw_outlined_text(
    draw: ImageDraw.ImageDraw,
    pos: Tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int],
    outline: Tuple[int, int, int] = (0, 0, 0),
    stroke_width: int = 5,
) -> None:
    x, y = pos
    for dx in range(-stroke_width, stroke_width + 1):
        for dy in range(-stroke_width, stroke_width + 1):
            if dx == 0 and dy == 0:
                continue
            if dx * dx + dy * dy <= stroke_width * stroke_width + 1:
                draw.text((x + dx, y + dy), text, font=font, fill=outline)
    draw.text((x, y), text, font=font, fill=fill)


def _wrap_lines_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 3,
) -> List[str]:
    words = text.split()
    if not words:
        return []
    lines: List[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip() if cur else w
        tw, _ = _text_size(draw, cand, font)
        if tw <= max_width or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    return lines


def _is_valid_png(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 4096:
        return False
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


class ThumbnailEngine:
    """
    Autonomous high-CTR thumbnail generator for YouTube (Long & Shorts) and Facebook Page (Reels & Video).
    Adapts palette, focal accents, and typography layout automatically from topic & platform.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config: Dict[str, Any] = config or {}
        p_cfg = self.config.get("project") if isinstance(self.config.get("project"), dict) else {}
        self.work_dir = Path(str(p_cfg.get("work_dir") or "/tmp/docu_work"))
        self.out_dir = self.work_dir / "build" / "thumbnails"
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def generate_thumbnail(
        self,
        topic: str,
        out_path: str,
        plan: Optional[Dict[str, Any]] = None,
        platform: str = "youtube",
        is_short: bool = False,
        hook_style: str = "high_tension",
    ) -> Optional[str]:
        """Builds a crisp, platform-tuned 1280x720 PNG thumbnail and returns its path."""
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        width, height = 1280, 720
        plat = (platform or "youtube").strip().lower()
        pal = _select_palette(topic=topic, hook_style=hook_style)
        kicker, headline = _extract_punchy_headline(topic=topic, plan=plan)

        try:
            canvas = _make_gradient_bg(width, height, pal["bg_top"], pal["bg_bottom"])
            asset = _find_best_visual_asset(plan=plan, work_dir=self.work_dir)

            if asset and asset.exists():
                try:
                    with Image.open(asset) as raw_img:
                        rgb = raw_img.convert("RGB")
                        # Fill left/hero region or full bleed with subtle contrast boost
                        scale = max(width / max(1, rgb.width), height / max(1, rgb.height))
                        nw = max(width, int(round(rgb.width * scale)))
                        nh = max(height, int(round(rgb.height * scale)))
                        resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                        left_x = max(0, (nw - width) // 2)
                        top_y = max(0, (nh - height) // 2)
                        cropped = resized.crop((left_x, top_y, left_x + width, top_y + height))
                        cropped = ImageEnhance.Contrast(cropped).enhance(1.22)
                        cropped = ImageEnhance.Color(cropped).enhance(1.18)
                        cropped = cropped.filter(ImageFilter.SHARPEN)
                        canvas.paste(cropped, (0, 0))
                except Exception:
                    pass

            # Create RGBA overlay for dramatic split/vignette & high-contrast typography panel
            overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            odraw = ImageDraw.Draw(overlay)

            # Edge vignette
            odraw.rectangle([0, 0, width, height], fill=(4, 8, 16, 75))

            if plat == "facebook":
                # Facebook Page layout: clean bottom-left & top-left safe framing so feed UI doesn't clip
                odraw.rectangle([0, height - 290, width, height], fill=(6, 10, 18, 215))
                odraw.rectangle([0, height - 296, width, height - 290], fill=(*pal["accent"], 235))
                panel_x0, panel_y0 = 56, height - 255
                panel_w = width - 112
                title_size = 76 if not is_short else 68
                kicker_size = 28
            else:
                # YouTube layout: high-impact right/left split panel for instant CTR readability
                panel_left = int(width * 0.44)
                odraw.polygon(
                    [
                        (panel_left - 55, 0),
                        (width, 0),
                        (width, height),
                        (panel_left - 125, height),
                    ],
                    fill=(7, 11, 20, 224),
                )
                odraw.line(
                    [(panel_left - 55, 0), (panel_left - 125, height)],
                    fill=(*pal["accent"], 240),
                    width=8,
                )
                panel_x0, panel_y0 = panel_left + 12, 125
                panel_w = width - panel_x0 - 48
                title_size = 84 if not is_short else 74
                kicker_size = 30

            # Decorative radar/accent ring on left visual area
            ring_cx = 230 if plat != "facebook" else width - 165
            ring_cy = 340 if plat != "facebook" else 155
            for rad, alpha, w_line in [(140, 65, 3), (95, 110, 2), (45, 150, 2)]:
                odraw.ellipse(
                    [ring_cx - rad, ring_cy - rad, ring_cx + rad, ring_cy + rad],
                    outline=(*pal["accent"], alpha),
                    width=w_line,
                )

            # Kicker pill badge
            k_font = _load_font(kicker_size)
            kw_box, kh_box = _text_size(odraw, kicker, k_font)
            pill_w = kw_box + 36
            pill_h = kh_box + 18
            odraw.rounded_rectangle(
                [panel_x0, panel_y0, panel_x0 + pill_w, panel_y0 + pill_h],
                radius=10,
                fill=(*pal["badge_bg"], 245),
                outline=(*pal["accent"], 220),
                width=2,
            )
            odraw.text(
                (panel_x0 + 18, panel_y0 + 7),
                kicker,
                font=k_font,
                fill=(255, 255, 255, 255),
            )

            # Main headline lines (auto-fit font size if needed)
            h_font = _load_font(title_size)
            lines = _wrap_lines_to_width(odraw, headline, h_font, max_width=panel_w, max_lines=3)
            if not lines:
                lines = [headline[:20]]

            line_y = panel_y0 + pill_h + 24
            line_step = int(round(title_size * 1.12))
            for idx, ln in enumerate(lines):
                color_rgba = (*pal["secondary"], 255) if idx == len(lines) - 1 else (255, 255, 255, 255)
                _draw_outlined_text(
                    odraw,
                    pos=(panel_x0, line_y),
                    text=ln,
                    font=h_font,
                    fill=color_rgba[:3],
                    outline=(5, 8, 15),
                    stroke_width=6,
                )
                line_y += line_step

            # Subtle accent bar below headline
            bar_w = min(panel_w, max(140, int(panel_w * 0.55)))
            odraw.rounded_rectangle(
                [panel_x0, line_y + 10, panel_x0 + bar_w, line_y + 20],
                radius=5,
                fill=(*pal["accent"], 255),
            )

            # Bottom corner platform indicator tag
            tag_label = "FB REEL" if (plat == "facebook" and is_short) else (
                "FACEBOOK PAGE" if plat == "facebook" else ("YT SHORTS" if is_short else "YOUTUBE")
            )
            s_font = _load_font(22)
            sw, sh = _text_size(odraw, tag_label, s_font)
            odraw.rounded_rectangle(
                [width - sw - 54, height - sh - 34, width - 26, height - 16],
                radius=8,
                fill=(15, 23, 42, 210),
                outline=(*pal["accent"], 170),
                width=2,
            )
            odraw.text((width - sw - 40, height - sh - 27), tag_label, font=s_font, fill=(*pal["accent"], 255))

            composited = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
            composited = ImageEnhance.Sharpness(composited).enhance(1.15)
            composited.save(str(target), format="PNG", optimize=True)

            if _is_valid_png(target):
                return str(target)
        except Exception as exc:
            logger.warning("Primary thumbnail generation failed (%s): %s", plat, exc)

        # Emergency ultra-safe fallback PNG so pipeline never fails on thumbnail
        try:
            fb_img = Image.new("RGB", (width, height), (12, 18, 32))
            fdraw = ImageDraw.Draw(fb_img)
            ffont = _load_font(56)
            _draw_outlined_text(fdraw, (80, 260), headline[:32], font=ffont, fill=(255, 255, 255), stroke_width=4)
            fb_img.save(str(target), format="PNG")
            if _is_valid_png(target):
                return str(target)
        except Exception:
            pass

        return None

    def build_for_youtube(
        self,
        topic: str,
        out_path: str,
        plan: Optional[Dict[str, Any]] = None,
        is_short: bool = False,
        hook_style: str = "high_tension",
    ) -> Optional[str]:
        return self.generate_thumbnail(
            topic=topic,
            out_path=out_path,
            plan=plan,
            platform="youtube",
            is_short=is_short,
            hook_style=hook_style,
        )

    def build_for_facebook(
        self,
        topic: str,
        out_path: str,
        plan: Optional[Dict[str, Any]] = None,
        is_reel: bool = False,
        hook_style: str = "high_tension",
    ) -> Optional[str]:
        return self.generate_thumbnail(
            topic=topic,
            out_path=out_path,
            plan=plan,
            platform="facebook",
            is_short=is_reel,
            hook_style=hook_style,
        )

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


class VisualGenerator:
    """
    Generates 'show, don't tell' teacher-style visuals:
    - Hand-sketched board diagrams with arrows and highlights (Pillow)
    - Math charts, ratios, and comparison visuals (matplotlib)
    - Route / connection maps with waypoints and directional paths
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        render_cfg = config.get("render", {})
        self.width: int = int(render_cfg.get("output_width", 1920))
        self.height: int = int(render_cfg.get("output_height", 1080))

        board_cfg = config.get("visual_style", {}).get("teacher_board", {})
        self.bg_color: str = str(board_cfg.get("background_color", "#111827"))
        self.ink_color: str = str(board_cfg.get("ink_color", "#F9FAFB"))
        self.accent_color: str = str(board_cfg.get("accent_color", "#F59E0B"))
        self.highlight_color: str = str(board_cfg.get("highlight_color", "#10B981"))

        work_dir = config.get("project", {}).get("work_dir", "/tmp/docu_work")
        self.out_dir = Path(work_dir) / "visuals"
        self.out_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
            if bold
            else "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
        for path_str in candidates:
            p = Path(path_str)
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), size=size)
                except Exception:
                    pass
        return ImageFont.load_default()

    def _draw_hand_arrow(
        self,
        draw: ImageDraw.ImageDraw,
        start: Tuple[int, int],
        end: Tuple[int, int],
        color: str,
        width: int = 6,
    ) -> None:
        x1, y1 = start
        x2, y2 = end
        # Slight hand-drawn bow offset at midpoint
        mid_x = (x1 + x2) / 2.0 + (y2 - y1) * 0.04
        mid_y = (y1 + y2) / 2.0 - (x2 - x1) * 0.04
        pts = [
            (int(x1), int(y1)),
            (int(mid_x), int(mid_y)),
            (int(x2), int(y2)),
        ]
        draw.line(pts, fill=color, width=width)

        angle = math.atan2(y2 - mid_y, x2 - mid_x)
        head_len = max(18, width * 3.5)
        for delta in (-2.5, 2.5):
            hx = x2 + head_len * math.cos(angle + delta)
            hy = y2 + head_len * math.sin(angle + delta)
            draw.line([(int(x2), int(y2)), (int(hx), int(hy))], fill=color, width=width)

    def _draw_sketch_box(
        self,
        draw: ImageDraw.ImageDraw,
        box: Tuple[int, int, int, int],
        border_color: str,
        fill_color: str = "#1F2937",
        width: int = 5,
    ) -> None:
        x1, y1, x2, y2 = box
        draw.rounded_rectangle([x1, y1, x2, y2], radius=18, fill=fill_color, outline=border_color, width=width)

    def render_board_sketch(
        self,
        scene_id: int,
        title: str,
        lines: Optional[List[str]] = None,
    ) -> str:
        """Create a teacher-board visual with hand-style boxes, arrows, and key takeaways."""
        img = Image.new("RGB", (self.width, self.height), color=self.bg_color)
        draw = ImageDraw.Draw(img)

        font_title = self._load_font(54, bold=True)
        font_line = self._load_font(40, bold=False)
        font_tag = self._load_font(28, bold=True)

        # Top badge & title
        draw.text((90, 65), "BOARD BREAKDOWN", fill=self.accent_color, font=font_tag)
        draw.text((90, 115), title[:65], fill=self.ink_color, font=font_title)
        draw.line([(90, 195), (self.width - 90, 195)], fill="#374151", width=4)

        clean_lines = [str(x).strip() for x in (lines or []) if str(x).strip()]
        if not clean_lines:
            clean_lines = ["Core Mechanism", "Key Driver -> Impact", "Takeaway"]

        box_w = self.width - 260
        box_h = 145
        start_y = 250
        gap_y = 215

        for idx, text in enumerate(clean_lines[:3]):
            y1 = start_y + idx * gap_y
            y2 = y1 + box_h
            x1 = 130
            x2 = x1 + box_w
            border = self.highlight_color if idx == len(clean_lines[:3]) - 1 else self.ink_color
            self._draw_sketch_box(draw, (x1, y1, x2, y2), border_color=border)
            draw.text((x1 + 36, y1 + 45), text[:52], fill=self.ink_color, font=font_line)

            if idx < len(clean_lines[:3]) - 1:
                arrow_x = x1 + box_w // 2
                self._draw_hand_arrow(
                    draw,
                    (arrow_x, y2 + 10),
                    (arrow_x, y2 + gap_y - box_h - 10),
                    color=self.accent_color,
                    width=7,
                )

        out_path = self.out_dir / f"board_scene_{scene_id:02d}.png"
        img.save(out_path, format="PNG")
        return str(out_path)

    def render_math_visual(
        self,
        scene_id: int,
        title: str,
        points: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Generate a clean dark-mode math/comparison chart at full output resolution."""
        items = points or [
            {"label": "Baseline", "value": 100},
            {"label": "Shift", "value": 175},
            {"label": "Scale", "value": 240},
        ]
        labels: List[str] = []
        values: List[float] = []
        for idx, p in enumerate(items[:6]):
            lbl = str(p.get("label") or f"Item {idx + 1}")[:20]
            try:
                val = float(p.get("value", 0))
            except Exception:
                val = float(idx + 1) * 25.0
            labels.append(lbl)
            values.append(val)

        dpi = 150
        fig, ax = plt.subplots(
            figsize=(self.width / dpi, self.height / dpi),
            dpi=dpi,
        )
        fig.patch.set_facecolor(self.bg_color)
        ax.set_facecolor("#1F2937")

        colors = [self.accent_color if i < len(values) - 1 else self.highlight_color for i in range(len(values))]
        bars = ax.bar(labels, values, color=colors, width=0.52, edgecolor=self.ink_color, linewidth=1.2)

        ax.set_title(title[:65], color=self.ink_color, fontsize=24, fontweight="bold", pad=22)
        ax.tick_params(axis="x", colors=self.ink_color, labelsize=15)
        ax.tick_params(axis="y", colors="#9CA3AF", labelsize=13)
        ax.grid(axis="y", linestyle="--", alpha=0.25, color="#9CA3AF")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("bottom", "left"):
            ax.spines[spine].set_color("#4B5563")

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + (max(values or [1.0]) * 0.02),
                f"{val:g}",
                ha="center",
                va="bottom",
                color=self.ink_color,
                fontsize=15,
                fontweight="bold",
            )

        plt.tight_layout(pad=2.0)
        out_path = self.out_dir / f"math_scene_{scene_id:02d}.png"
        fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor())
        plt.close(fig)
        return str(out_path)

    def render_route_map(
        self,
        scene_id: int,
        title: str,
        waypoints: Optional[List[str]] = None,
    ) -> str:
        """Render a clear step-by-step route / flow map across waypoints."""
        img = Image.new("RGB", (self.width, self.height), color=self.bg_color)
        draw = ImageDraw.Draw(img)

        font_title = self._load_font(52, bold=True)
        font_wp = self._load_font(34, bold=True)
        font_sub = self._load_font(26, bold=False)

        draw.text((90, 65), "ROUTE & FLOW MAP", fill=self.highlight_color, font=font_sub)
        draw.text((90, 115), title[:65], fill=self.ink_color, font=font_title)

        # Subtle coordinate grid
        for gx in range(120, self.width - 100, 120):
            draw.line([(gx, 220), (gx, self.height - 90)], fill="#1E293B", width=2)
        for gy in range(220, self.height - 90, 120):
            draw.line([(120, gy), (self.width - 120, gy)], fill="#1E293B", width=2)

        stops = [str(w).strip() for w in (waypoints or []) if str(w).strip()]
        if len(stops) < 2:
            stops = ["Origin", "Checkpoint", "Destination"]
        stops = stops[:4]

        span_x = self.width - 360
        step_x = span_x // max(1, len(stops) - 1)
        coords: List[Tuple[int, int]] = []
        for idx in range(len(stops)):
            cx = 180 + idx * step_x
            cy = 560 + (-90 if idx % 2 == 1 else 60)
            coords.append((cx, cy))

        for idx in range(len(coords) - 1):
            self._draw_hand_arrow(draw, coords[idx], coords[idx + 1], color=self.accent_color, width=8)

        for idx, ((cx, cy), label) in enumerate(zip(coords, stops)):
            r = 24
            dot_color = self.highlight_color if idx == len(stops) - 1 else self.accent_color
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=dot_color, outline=self.ink_color, width=4)
            draw.text((cx - 80, cy + 42), label[:22], fill=self.ink_color, font=font_wp)

        out_path = self.out_dir / f"map_scene_{scene_id:02d}.png"
        img.save(out_path, format="PNG")
        return str(out_path)

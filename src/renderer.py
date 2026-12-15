from __future__ import annotations

import logging
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw, ImageFont

from src.footage import FootageFetcher
from src.visuals import VisualGenerator

logger = logging.getLogger(__name__)


class DocumentaryRenderer:
    """
    Renders individual visual/footage scenes via ffmpeg and stitches them into
    a final 1080p MP4 documentary plus a high-contrast thumbnail.
    """

    def __init__(self, config: Dict[str, Any], footage: Optional[FootageFetcher] = None) -> None:
        self.config = config
        self.footage = footage or FootageFetcher(config)
        self.visuals = VisualGenerator(config)

        render_cfg = config.get("render", {})
        self.width: int = int(render_cfg.get("output_width", 1920))
        self.height: int = int(render_cfg.get("output_height", 1080))
        self.fps: int = int(render_cfg.get("fps", 30))
        self.video_codec: str = str(render_cfg.get("video_codec", "libx264"))
        self.audio_codec: str = str(render_cfg.get("audio_codec", "aac"))
        self.crf: int = int(render_cfg.get("crf", 21))
        self.preset: str = str(render_cfg.get("preset", "medium"))
        self.max_scene_sec: float = float(render_cfg.get("max_scene_duration_seconds", 15))
        self.retries: int = max(0, int(render_cfg.get("retries_per_step", 2)))
        self.backoff_sec: float = float(render_cfg.get("retry_backoff_seconds", 3))

        work_dir = Path(config.get("project", {}).get("work_dir", "/tmp/docu_work"))
        self.build_dir = work_dir / "build"
        self.build_dir.mkdir(parents=True, exist_ok=True)

    def _run_ffmpeg(self, args: List[str], step_name: str) -> None:
        cmd = ["ffmpeg", "-y", *args]
        last_err: Optional[Exception] = None

        for attempt in range(self.retries + 1):
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                if proc.returncode == 0:
                    return
                last_err = RuntimeError(
                    f"{step_name} failed (code {proc.returncode}): {proc.stderr[-500:]}"
                )
            except Exception as exc:
                last_err = exc

            if attempt < self.retries:
                sleep_for = self.backoff_sec * (attempt + 1)
                logger.warning(
                    "%s retry %d/%d after %.1fs: %s",
                    step_name,
                    attempt + 1,
                    self.retries,
                    sleep_for,
                    last_err,
                )
                time.sleep(sleep_for)

        raise RuntimeError(f"{step_name} exhausted retries: {last_err}")

    def _resolve_scene_media(self, scene: Dict[str, Any], title: str) -> tuple[str, bool]:
        """
        Return (local_media_path, is_video) for a scene.
        Uses board/math/map visuals for teacher scenes and fetches free footage
        when appropriate or as visual variety.
        """
        scene_id = int(scene.get("scene_id", 1))
        scene_type = str(scene.get("scene_type") or "board_sketch").lower()
        query = str(scene.get("footage_query") or title).strip()
        media_type = str(scene.get("media_type") or "video").lower()

        if scene_type == "board_sketch":
            lines = scene.get("board_lines") or [scene.get("narration", title)]
            return self.visuals.render_board_sketch(scene_id, title, lines), False

        if scene_type == "math_visual":
            points = scene.get("math_points")
            return self.visuals.render_math_visual(scene_id, title, points), False

        if scene_type == "live_route_map":
            waypoints = scene.get("map_waypoints")
            return self.visuals.render_route_map(scene_id, title, waypoints), False

        # For footage / 2.5D / 3D scenes, try fetching first match from all free sources
        fetched = self.footage.fetch_first_match(
            query=query,
            media_type="image" if media_type == "image" else "video",
        )
        if fetched and fetched.local_path and Path(fetched.local_path).exists():
            return fetched.local_path, fetched.media_type == "video"

        # Fallback to board sketch if no external footage downloaded
        fallback_lines = scene.get("board_lines") or [query or title]
        return self.visuals.render_board_sketch(scene_id, title, fallback_lines), False

    def render_scene_clip(
        self,
        scene: Dict[str, Any],
        title: str,
        index: int,
    ) -> Path:
        raw_dur = float(scene.get("duration_seconds", 8.0))
        duration = max(2.0, min(self.max_scene_sec, raw_dur))
        media_path, is_video = self._resolve_scene_media(scene, title)
        clip_out = self.build_dir / f"scene_{index:02d}.mp4"

        vf_chain = (
            f"scale={self.width}:{self.height}:force_original_aspect_ratio=decrease,"
            f"pad={self.width}:{self.height}:(ow-iw)/2:(oh-ih)/2:#111827,"
            f"fps={self.fps},format=yuv420p"
        )

        if is_video:
            args = [
                "-stream_loop", "-1",
                "-i", media_path,
                "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-t", f"{duration:.2f}",
                "-vf", vf_chain,
                "-c:v", self.video_codec,
                "-preset", self.preset,
                "-crf", str(self.crf),
                "-c:a", self.audio_codec,
                "-b:a", "128k",
                "-shortest",
                str(clip_out),
            ]
        else:
            args = [
                "-loop", "1",
                "-i", media_path,
                "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-t", f"{duration:.2f}",
                "-vf", vf_chain,
                "-c:v", self.video_codec,
                "-preset", self.preset,
                "-crf", str(self.crf),
                "-c:a", self.audio_codec,
                "-b:a", "128k",
                "-shortest",
                str(clip_out),
            ]

        self._run_ffmpeg(args, step_name=f"render_scene_{index:02d}")
        return clip_out

    def generate_thumbnail(self, title: str, hook_text: str = "") -> Path:
        img = Image.new("RGB", (1280, 720), color="#111827")
        draw = ImageDraw.Draw(img)

        font_big = self.visuals._load_font(62, bold=True)
        font_sub = self.visuals._load_font(36, bold=True)

        draw.rounded_rectangle([48, 48, 1232, 672], radius=24, outline="#F59E0B", width=6)
        badge = (hook_text or "VISUAL BREAKDOWN")[:28].upper()
        draw.rounded_rectangle([85, 90, 560, 152], radius=12, fill="#F59E0B")
        draw.text((105, 102), badge, fill="#111827", font=font_sub)

        # Wrap title cleanly across lines
        words = title.split()
        lines: List[str] = []
        current = ""
        for w in words:
            trial = f"{current} {w}".strip()
            if len(trial) <= 26:
                current = trial
            else:
                if current:
                    lines.append(current)
                current = w
        if current:
            lines.append(current)

        y = 215
        for line in lines[:3]:
            draw.text((85, y), line, fill="#F9FAFB", font=font_big)
            y += 88

        thumb_path = self.build_dir / "thumbnail.png"
        img.save(thumb_path, format="PNG")
        return thumb_path

    def render_documentary(self, plan: Dict[str, Any], output_stem: str = "episode") -> Dict[str, str]:
        title = str(plan.get("title") or "Documentary Episode").strip()
        hook = plan.get("hook") or {}
        hook_text = str(hook.get("board_text") or hook.get("type") or "")
        scenes: List[Dict[str, Any]] = list(plan.get("scenes") or [])

        if not scenes:
            scenes = [
                {
                    "scene_id": 1,
                    "scene_type": "board_sketch",
                    "duration_seconds": 6,
                    "board_lines": [title],
                }
            ]

        clip_paths: List[Path] = []
        for idx, scene in enumerate(scenes, start=1):
            clip = self.render_scene_clip(scene, title=title, index=idx)
            clip_paths.append(clip)

        concat_list = self.build_dir / "concat_list.txt"
        concat_lines = [f"file '{p.resolve()}'" for p in clip_paths]
        concat_list.write_text("\n".join(concat_lines), encoding="utf-8")

        final_video = self.build_dir / f"{output_stem}.mp4"
        self._run_ffmpeg(
            [
                "-f", "concat",
                "-safe", "0",
                "-i", str(concat_list),
                "-c:v", self.video_codec,
                "-preset", self.preset,
                "-crf", str(self.crf),
                "-c:a", self.audio_codec,
                "-b:a", "128k",
                str(final_video),
            ],
            step_name="concat_final_video",
        )

        thumb_path = self.generate_thumbnail(title=title, hook_text=hook_text)
        return {
            "video_path": str(final_video),
            "thumbnail_path": str(thumb_path),
            "title": title,
        }

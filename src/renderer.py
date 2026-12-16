"""Documentary renderer combining English narration, matched stock footage, and 2D/2.5D/3D motion."""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None  # type: ignore

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore
    ImageFont = None  # type: ignore

from src.footage import FootageFetcher

try:
    from src.voice import VoiceEngine
except Exception:
    VoiceEngine = None  # type: ignore

try:
    from autonomous_publisher.thumbnail import ThumbnailEngine
except Exception:
    ThumbnailEngine = None  # type: ignore

logger = logging.getLogger("yt_auto20.renderer")


def _probe_media_duration(path: str, fallback: float = 10.0) -> float:
    if not path or not os.path.exists(path):
        return fallback
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    path,
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                val = float(proc.stdout.strip())
                if math.isfinite(val) and val > 0.5:
                    return val
        except Exception:
            pass
    try:
        sz = os.path.getsize(path)
        if sz > 2048:
            return max(4.0, sz / 16000.0)
    except Exception:
        pass
    return fallback


def _escape_drawtext(text: str) -> str:
    cleaned = re.sub(r"[^\x20-\x7E]", " ", str(text or ""))
    cleaned = " ".join(cleaned.split()).strip()
    cleaned = cleaned.replace("\\", "\\\\").replace(":", "\\:").replace("'", "").replace("%", "")
    return cleaned[:95]


def _get_font(size: int) -> Any:
    if ImageFont is None:
        return None
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "arial.ttf",
    ]
    for fp in font_candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default()
    except Exception:
        return None


class DocumentaryRenderer:
    """Renders 1080p documentary episodes with synchronized narration and motion graphics."""

    def __init__(self, config: Dict[str, Any], footage: Optional[FootageFetcher] = None) -> None:
        self.config = config or {}
        self.footage = footage or FootageFetcher(config)

        p_cfg = self.config.get("project") if isinstance(self.config.get("project"), dict) else {}
        r_cfg = self.config.get("render") if isinstance(self.config.get("render"), dict) else {}
        v_cfg = self.config.get("visual_style") if isinstance(self.config.get("visual_style"), dict) else {}

        self.work_dir = Path(str(p_cfg.get("work_dir") or "/tmp/docu_work"))
        self.build_dir = self.work_dir / "build"
        self.build_dir.mkdir(parents=True, exist_ok=True)

        self.width = int(r_cfg.get("output_width") or 1920)
        self.height = int(r_cfg.get("output_height") or 1080)
        self.fps = int(r_cfg.get("fps") or 30)
        self.video_codec = str(r_cfg.get("video_codec") or "libx264")
        self.audio_codec = str(r_cfg.get("audio_codec") or "aac")
        self.crf = int(r_cfg.get("crf") or 21)
        self.preset = str(r_cfg.get("preset") or "medium")
        self.max_scene_sec = float(r_cfg.get("max_scene_duration_seconds") or 60)
        self.timeout_sec = int(r_cfg.get("timeout_seconds") or 90)

        m_cfg = v_cfg.get("motion_graphics") if isinstance(v_cfg.get("motion_graphics"), dict) else {}
        self.enable_captions = bool(m_cfg.get("enable_captions", True))

        if VoiceEngine is not None:
            try:
                self.voice_engine: Any = VoiceEngine(config)
            except Exception as exc:
                logger.warning("VoiceEngine init warning: %s", exc)
                self.voice_engine = None
        else:
            self.voice_engine = None

        if ThumbnailEngine is not None:
            try:
                self.thumb_engine: Any = ThumbnailEngine(config)
            except Exception:
                self.thumb_engine = None
        else:
            self.thumb_engine = None

    def _synthesize_scene_audio(
        self,
        narration: str,
        out_audio: Path,
        fallback_sec: float,
    ) -> Tuple[Optional[str], float]:
        if self.voice_engine is not None:
            for method_name in ("synthesize", "generate_audio", "speak", "text_to_speech"):
                fn = getattr(self.voice_engine, method_name, None)
                if callable(fn):
                    try:
                        res = fn(narration, str(out_audio))
                        cand = str(out_audio)
                        hinted_dur: Optional[float] = None
                        if isinstance(res, str) and res:
                            cand = res
                        elif isinstance(res, dict):
                            cand = str(res.get("audio_path") or res.get("path") or out_audio)
                            if res.get("duration_seconds") is not None:
                                hinted_dur = float(res["duration_seconds"])
                        elif res is not None:
                            audio_attr = getattr(res, "audio_path", None) or getattr(res, "path", None)
                            if audio_attr:
                                cand = str(audio_attr)
                            dur_attr = getattr(res, "duration_seconds", None)
                            if dur_attr is not None:
                                hinted_dur = float(dur_attr)

                        if os.path.exists(cand) and os.path.getsize(cand) > 512:
                            dur = _probe_media_duration(
                                cand,
                                fallback=hinted_dur if hinted_dur and hinted_dur > 0.5 else fallback_sec,
                            )
                            return cand, dur
                    except Exception as exc:
                        logger.debug("Voice method %s failed: %s", method_name, exc)

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            try:
                subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        "anullsrc=r=44100:cl=stereo",
                        "-t",
                        str(max(3.0, fallback_sec)),
                        "-c:a",
                        "aac",
                        str(out_audio),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=30,
                )
                if out_audio.exists():
                    return str(out_audio), max(3.0, fallback_sec)
            except Exception:
                pass
        return None, max(3.0, fallback_sec)

    def _create_graphic_slide(self, scene: Dict[str, Any], out_img: Path) -> str:
        v_type = str(scene.get("visual_type") or "board_sketch")
        title_txt = str(scene.get("on_screen_text") or scene.get("stage") or "Documentary Visual")

        if v_type == "math_visual" and plt is not None:
            try:
                points = scene.get("math_points") or []
                labels: List[str] = []
                values: List[float] = []
                for idx, pt in enumerate(points, start=1):
                    if isinstance(pt, dict):
                        lbl = str(pt.get("label") or f"Item {idx}")[:18]
                        try:
                            val = float(pt.get("value"))
                            if math.isfinite(val):
                                labels.append(lbl)
                                values.append(val)
                        except (TypeError, ValueError):
                            continue
                if labels and values:
                    fig, ax = plt.subplots(figsize=(16, 9), dpi=120)
                    fig.patch.set_facecolor("#111827")
                    ax.set_facecolor("#1F2937")
                    bars = ax.bar(labels, values, color="#F59E0B", edgecolor="#F9FAFB", linewidth=1.2)
                    ax.set_title(title_txt[:60], color="#F9FAFB", fontsize=20, pad=18, fontweight="bold")
                    ax.tick_params(colors="#F9FAFB", labelsize=13)
                    for spine in ax.spines.values():
                        spine.set_color("#4B5563")
                    for bar, val in zip(bars, values):
                        ax.text(
                            bar.get_x() + bar.get_width() / 2.0,
                            bar.get_height(),
                            f"{val:g}",
                            ha="center",
                            va="bottom",
                            color="#10B981",
                            fontsize=13,
                            fontweight="bold",
                        )
                    plt.tight_layout()
                    plt.savefig(str(out_img), facecolor=fig.get_facecolor())
                    plt.close(fig)
                    if out_img.exists():
                        return str(out_img)
            except Exception as exc:
                logger.debug("Chart slide fallback to PIL: %s", exc)

        if Image is not None and ImageDraw is not None:
            img = Image.new("RGB", (self.width, self.height), color=(17, 24, 39))
            draw = ImageDraw.Draw(img)
            header_font = _get_font(46)
            body_font = _get_font(32)

            draw.rectangle([48, 48, self.width - 48, self.height - 48], outline=(245, 158, 11), width=4)
            draw.text((100, 95), title_txt[:60], fill=(245, 158, 11), font=header_font)

            if v_type == "live_route_map":
                waypoints = scene.get("map_waypoints") or ["Origin", "Corridor", "Destination"]
                y_mid = self.height // 2
                xs = [int(self.width * (0.2 + 0.6 * i / max(1, len(waypoints) - 1))) for i in range(len(waypoints))]
                for i in range(len(xs) - 1):
                    draw.line([(xs[i], y_mid), (xs[i + 1], y_mid)], fill=(16, 185, 129), width=6)
                for x_pos, wp in zip(xs, waypoints):
                    draw.ellipse([x_pos - 18, y_mid - 18, x_pos + 18, y_mid + 18], fill=(245, 158, 11), outline=(249, 250, 251), width=3)
                    draw.text((x_pos - 70, y_mid + 34), str(wp)[:22], fill=(249, 250, 251), font=body_font)
            else:
                lines = scene.get("board_lines") or [str(scene.get("narration") or "")[:90]]
                y_cur = 210
                for line in lines[:5]:
                    draw.text((110, y_cur), f"• {str(line)[:72]}", fill=(249, 250, 251), font=body_font)
                    y_cur += 72

            img.save(str(out_img))
            return str(out_img)

        return ""

    def _build_scene_clip(
        self,
        scene: Dict[str, Any],
        idx: int,
        audio_path: Optional[str],
        duration: float,
    ) -> Optional[str]:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return None

        out_clip = self.build_dir / f"scene_{idx:03d}.mp4"
        v_type = str(scene.get("visual_type") or "parallax_25d")
        query = str(scene.get("footage_query") or "")
        fallbacks = list(scene.get("fallback_queries") or [])

        media_path: Optional[str] = None
        if v_type not in ("board_sketch", "math_visual", "live_route_map"):
            media_path = self.footage.fetch_media(query=query, media_type="video", fallback_queries=fallbacks)
            if not media_path:
                media_path = self.footage.fetch_media(query=query, media_type="image", fallback_queries=fallbacks)

        if not media_path:
            slide_img = self.build_dir / f"slide_{idx:03d}.png"
            media_path = self._create_graphic_slide(scene, slide_img)

        if not media_path or not os.path.exists(media_path):
            return None

        is_video = Path(media_path).suffix.lower() in (".mp4", ".mov", ".webm", ".mkv")
        cap_text = _escape_drawtext(scene.get("on_screen_text") or "")

        cmd: List[str] = [ffmpeg, "-y"]
        if is_video:
            cmd.extend(["-stream_loop", "-1", "-i", media_path])
        else:
            cmd.extend(["-loop", "1", "-i", media_path])

        if audio_path and os.path.exists(audio_path):
            cmd.extend(["-i", audio_path])

        if is_video:
            vf = (
                f"scale={self.width}:{self.height}:force_original_aspect_ratio=increase,"
                f"crop={self.width}:{self.height},fps={self.fps},format=yuv420p"
            )
        else:
            zoom_expr = "min(zoom+0.0008,1.15)" if v_type in ("parallax_25d", "render_3d") else "min(zoom+0.0004,1.08)"
            vf = (
                f"scale=2560:1440:force_original_aspect_ratio=increase,crop=2560:1440,"
                f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d={max(1, int(duration * self.fps))}:s={self.width}x{self.height}:fps={self.fps},format=yuv420p"
            )

        if self.enable_captions and cap_text:
            vf += (
                f",drawtext=text='{cap_text}':fontcolor=white:fontsize=28:"
                f"box=1:boxcolor=black@0.55:boxborderw=10:x=(w-text_w)/2:y=h-90"
            )

        cmd.extend(["-vf", vf, "-t", f"{duration:.2f}"])
        if audio_path and os.path.exists(audio_path):
            cmd.extend(["-c:v", self.video_codec, "-preset", self.preset, "-crf", str(self.crf), "-c:a", self.audio_codec, "-shortest"])
        else:
            cmd.extend(["-c:v", self.video_codec, "-preset", self.preset, "-crf", str(self.crf), "-an"])

        cmd.append(str(out_clip))

        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=max(self.timeout_sec, int(duration) + 30))
            if out_clip.exists() and out_clip.stat().st_size > 1024:
                return str(out_clip)
        except Exception as exc:
            logger.warning("Scene %d render failed (%s), retrying basic clip", idx, exc)
            try:
                basic_slide = self._create_graphic_slide(scene, self.build_dir / f"fallback_{idx:03d}.png")
                if not basic_slide:
                    return None
                basic_cmd = [
                    ffmpeg,
                    "-y",
                    "-loop",
                    "1",
                    "-i",
                    basic_slide,
                ]
                if audio_path and os.path.exists(audio_path):
                    basic_cmd.extend(["-i", audio_path, "-c:a", self.audio_codec, "-shortest"])
                else:
                    basic_cmd.append("-an")
                basic_cmd.extend(
                    [
                        "-t",
                        f"{duration:.2f}",
                        "-vf",
                        f"scale={self.width}:{self.height},fps={self.fps},format=yuv420p",
                        "-c:v",
                        self.video_codec,
                        "-preset",
                        "ultrafast",
                        str(out_clip),
                    ]
                )
                subprocess.run(basic_cmd, check=True, capture_output=True, timeout=60)
                if out_clip.exists() and out_clip.stat().st_size > 1024:
                    return str(out_clip)
            except Exception:
                pass
        return None

    def _create_thumbnail(self, plan: Dict[str, Any], out_thumb: Path) -> str:
        topic_title = str(plan.get("title") or plan.get("topic") or "Documentary")
        if self.thumb_engine is not None:
            try:
                built = self.thumb_engine.generate_thumbnail(
                    topic=topic_title,
                    out_path=str(out_thumb),
                    plan=plan,
                    platform="youtube",
                    is_short=False,
                    hook_style=str(plan.get("hook_style") or "high_tension"),
                )
                if built and os.path.exists(built) and os.path.getsize(built) > 4096:
                    return built
            except Exception:
                pass

        if Image is None or ImageDraw is None:
            return ""
        img = Image.new("RGB", (1280, 720), color=(15, 23, 42))
        draw = ImageDraw.Draw(img)
        font_big = _get_font(54)
        font_sub = _get_font(30)
        draw.rectangle([32, 32, 1248, 688], outline=(245, 158, 11), width=5)
        draw.text((80, 120), "DOCUMENTARY BREAKDOWN", fill=(16, 185, 129), font=font_sub)
        words = topic_title.split()
        lines: List[str] = []
        cur = ""
        for w in words:
            test = f"{cur} {w}".strip()
            if len(test) <= 28:
                cur = test
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        y_pos = 210
        for ln in lines[:4]:
            draw.text((80, y_pos), ln, fill=(249, 250, 251), font=font_big)
            y_pos += 72
        img.save(str(out_thumb))
        return str(out_thumb)

    def render_documentary(self, plan: Dict[str, Any], output_stem: str = "documentary_out") -> Dict[str, str]:
        scenes = list(plan.get("scenes") or [])
        clip_paths: List[str] = []

        for idx, sc in enumerate(scenes, start=1):
            if not isinstance(sc, dict):
                continue
            narration = str(sc.get("narration") or "").strip()
            base_dur = float(sc.get("duration_seconds") or 25.0)
            base_dur = max(6.0, min(self.max_scene_sec, base_dur))
            audio_file = self.build_dir / f"voice_{idx:03d}.mp3"
            audio_path, actual_dur = self._synthesize_scene_audio(narration, audio_file, fallback_sec=base_dur)
            scene_dur = max(5.0, min(self.max_scene_sec + 10.0, actual_dur if audio_path else base_dur))

            clip = self._build_scene_clip(sc, idx=idx, audio_path=audio_path, duration=scene_dur)
            if clip:
                clip_paths.append(clip)

        final_video = self.build_dir / f"{output_stem}.mp4"
        thumb_file = self.build_dir / f"{output_stem}.png"
        self._create_thumbnail(plan, thumb_file)

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg and clip_paths:
            concat_list = self.build_dir / "concat_list.txt"
            concat_list.write_text(
                "\n".join(f"file '{Path(p).resolve()}'" for p in clip_paths) + "\n",
                encoding="utf-8",
            )
            concat_timeout = min(900, max(300, len(clip_paths) * 25))
            try:
                subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-f",
                        "concat",
                        "-safe",
                        "0",
                        "-i",
                        str(concat_list),
                        "-c:v",
                        self.video_codec,
                        "-preset",
                        self.preset,
                        "-crf",
                        str(self.crf),
                        "-c:a",
                        self.audio_codec,
                        str(final_video),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=concat_timeout,
                )
            except Exception as exc:
                logger.error("Final concat failed, copying first available clip: %s", exc)
                shutil.copy2(clip_paths[0], final_video)
        elif clip_paths:
            shutil.copy2(clip_paths[0], final_video)
        else:
            fallback_slide = self._create_graphic_slide(
                {"visual_type": "board_sketch", "on_screen_text": plan.get("title") or "Documentary"},
                self.build_dir / "emergency_slide.png",
            )
            if fallback_slide and ffmpeg:
                try:
                    subprocess.run(
                        [
                            ffmpeg,
                            "-y",
                            "-loop",
                            "1",
                            "-i",
                            fallback_slide,
                            "-f",
                            "lavfi",
                            "-i",
                            "anullsrc=r=44100:cl=stereo",
                            "-t",
                            "10.0",
                            "-vf",
                            f"scale={self.width}:{self.height},fps={self.fps},format=yuv420p",
                            "-c:v",
                            self.video_codec,
                            "-preset",
                            "ultrafast",
                            "-c:a",
                            self.audio_codec,
                            "-shortest",
                            str(final_video),
                        ],
                        check=True,
                        capture_output=True,
                        timeout=60,
                    )
                except Exception:
                    shutil.copy2(fallback_slide, final_video)
            elif fallback_slide:
                shutil.copy2(fallback_slide, final_video)

        return {
            "video_path": str(final_video),
            "thumbnail_path": str(thumb_file),
            "scene_count": str(len(clip_paths)),
        }

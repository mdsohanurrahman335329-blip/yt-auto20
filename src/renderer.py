"""Documentary renderer combining English narration, matched stock footage, and 2D/2.5D/3D motion."""

from __future__ import annotations

import logging
import json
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
from src.content_quality import validate_content_package, validate_thumbnail, write_srt
from src.quality_gate import validate_video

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
        self.asset_records: List[Dict[str, Any]] = []

        self.width = int(r_cfg.get("output_width") or 1920)
        self.height = int(r_cfg.get("output_height") or 1080)
        self.fps = int(r_cfg.get("fps") or 30)
        self.video_codec = str(r_cfg.get("video_codec") or "libx264")
        self.audio_codec = str(r_cfg.get("audio_codec") or "aac")
        self.crf = int(r_cfg.get("crf") or 21)
        self.preset = str(r_cfg.get("preset") or "medium")
        self.max_scene_sec = float(r_cfg.get("max_scene_duration_seconds") or 60)
        self.timeout_sec = int(r_cfg.get("timeout_seconds") or 90)
        self.cinematic_grade_enabled = bool(r_cfg.get("cinematic_grade_enabled", True))
        self.transition_seconds = max(0.0, min(0.8, float(r_cfg.get("transition_seconds") or 0.25)))
        self._last_transition_overlap = 0.0

        m_cfg = v_cfg.get("motion_graphics") if isinstance(v_cfg.get("motion_graphics"), dict) else {}
        self.enable_captions = bool(m_cfg.get("enable_captions", True))
        self.voice_records: List[Dict[str, Any]] = []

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
        stage: Optional[str] = None,
    ) -> Tuple[Optional[str], float]:
        self._last_voice_meta = {"cues": [], "boundary_transcript": "", "alignment_mode": "unverified", "sound_profile": ""}
        if self.voice_engine is not None:
            for method_name in ("synthesize", "generate_audio", "speak", "text_to_speech"):
                fn = getattr(self.voice_engine, method_name, None)
                if callable(fn):
                    try:
                        if method_name == "synthesize":
                            try:
                                res = fn(narration, str(out_audio), stage=stage)
                            except TypeError:
                                res = fn(narration, str(out_audio))
                        else:
                            res = fn(narration, str(out_audio))
                        cand = str(out_audio)
                        hinted_dur: Optional[float] = None
                        if isinstance(res, str) and res:
                            cand = res
                        elif isinstance(res, dict):
                            cand = str(res.get("audio_path") or res.get("path") or out_audio)
                            if res.get("duration_seconds") is not None:
                                hinted_dur = float(res["duration_seconds"])
                            self._last_voice_meta = {
                                "cues": list(res.get("cues") or []),
                                "boundary_transcript": str(res.get("boundary_transcript") or ""),
                                "alignment_mode": str(res.get("alignment_mode") or "unverified"),
                                "sound_profile": str(res.get("sound_profile") or ""),
                            }
                        elif res is not None:
                            audio_attr = getattr(res, "audio_path", None) or getattr(res, "path", None)
                            if audio_attr:
                                cand = str(audio_attr)
                            dur_attr = getattr(res, "duration_seconds", None)
                            if dur_attr is not None:
                                hinted_dur = float(dur_attr)
                            self._last_voice_meta = {
                                "cues": list(getattr(res, "cues", []) or []),
                                "boundary_transcript": str(getattr(res, "boundary_transcript", "") or ""),
                                "alignment_mode": str(getattr(res, "alignment_mode", "unverified") or "unverified"),
                                "sound_profile": str(getattr(res, "sound_profile", "") or ""),
                            }

                        if os.path.exists(cand) and os.path.getsize(cand) > 512:
                            dur = _probe_media_duration(
                                cand,
                                fallback=hinted_dur if hinted_dur and hinted_dur > 0.5 else fallback_sec,
                            )
                            return cand, dur
                    except Exception as exc:
                        logger.debug("Voice method %s failed: %s", method_name, exc)

        logger.error("Narration synthesis failed; refusing to substitute silent audio")
        return None, max(3.0, fallback_sec)

    @staticmethod
    def _wrap_text_by_pixels(draw: Any, text: str, font: Any, max_width: int) -> List[str]:
        words = str(text or "").split()
        lines: List[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if not current or draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines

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
            header_size = 46
            header_font = _get_font(header_size)
            available_width = self.width - 220
            title_lines = self._wrap_text_by_pixels(draw, title_txt, header_font, available_width)
            while len(title_lines) > 2 and header_size > 30:
                header_size -= 4
                header_font = _get_font(header_size)
                title_lines = self._wrap_text_by_pixels(draw, title_txt, header_font, available_width)
            body_font = _get_font(30)

            draw.rectangle([48, 48, self.width - 48, self.height - 48], outline=(245, 158, 11), width=4)
            title_y = 88
            for title_line in title_lines[:2]:
                draw.text((100, title_y), title_line, fill=(245, 158, 11), font=header_font)
                title_y += header_size + 14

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
                y_cur = max(210, title_y + 20)
                for line in lines[:5]:
                    wrapped = self._wrap_text_by_pixels(draw, f"• {str(line)}", body_font, self.width - 260)
                    for row in wrapped:
                        if y_cur > self.height - 100:
                            break
                        draw.text((110, y_cur), row, fill=(249, 250, 251), font=body_font)
                        y_cur += 46
                    y_cur += 14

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
        visual_mode = str(scene.get("visual_mode") or "").lower()
        if visual_mode == "graphic":
            media_path = self._create_graphic_slide(scene, self.build_dir / f"graphic_{idx:03d}.png")
        elif visual_mode in {"broll", "stock", "archive"}:
            fetch_with_rights = getattr(self.footage, "fetch_media_with_provenance", None)
            if callable(fetch_with_rights):
                found = fetch_with_rights(query=query, media_type="video", fallback_queries=fallbacks)
                if not found:
                    found = fetch_with_rights(query=query, media_type="image", fallback_queries=fallbacks)
                if found:
                    media_path, provenance = found
                    provenance["scene_id"] = str(scene.get("scene_number") or idx)
                    self.asset_records.append(provenance)
        elif v_type not in ("board_sketch", "math_visual", "live_route_map"):
            media_path = self.footage.fetch_media(query=query, media_type="video", fallback_queries=fallbacks)
            if not media_path:
                media_path = self.footage.fetch_media(query=query, media_type="image", fallback_queries=fallbacks)

        if not media_path:
            if visual_mode in {"broll", "stock", "archive"}:
                logger.error("Scene %d has no verified, licensed visual asset; refusing a generic slide fallback", idx)
                return None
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
            cmd.extend(["-loop", "1", "-framerate", str(self.fps), "-i", media_path])

        if audio_path and os.path.exists(audio_path):
            cmd.extend(["-i", audio_path])

        if is_video:
            vf = (
                f"scale={self.width}:{self.height}:force_original_aspect_ratio=increase,"
                f"crop={self.width}:{self.height},fps={self.fps},format=yuv420p"
            )
        else:
            zoom_expr = "min(1+on*0.0008,1.15)" if v_type in ("parallax_25d", "render_3d") else "min(1+on*0.0004,1.08)"
            vf = (
                f"scale=2560:1440:force_original_aspect_ratio=increase,crop=2560:1440,"
                f"zoompan=z='{zoom_expr}':x='(iw-iw/zoom)*(0.5+0.48*sin(on/45))':"
                f"y='(ih-ih/zoom)*(0.5+0.30*cos(on/65))':"
                f"d=1:s={self.width}x{self.height}:fps={self.fps},format=yuv420p"
            )

        if self.cinematic_grade_enabled:
            vf += ",eq=contrast=1.04:saturation=1.05:brightness=0.0,colorbalance=rs=0.01:bs=-0.01:rm=0.005:bm=-0.005"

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
            if visual_mode in {"broll", "stock", "archive"}:
                logger.error("Scene %d licensed B-roll render failed; refusing graphic-card substitution (%s)", idx, exc)
                return None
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

    def _assemble_transition_clips(self, clip_paths: List[str], output_path: Path) -> bool:
        """Encode scene clips with a restrained fade-through-black and matched audio crossfades."""
        self._last_transition_overlap = 0.0
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg or not clip_paths:
            return False
        if len(clip_paths) == 1:
            shutil.copy2(clip_paths[0], output_path)
            return output_path.is_file() and output_path.stat().st_size > 1024
        durations = [_probe_media_duration(path, fallback=0.0) for path in clip_paths]
        if any(value <= 0.5 for value in durations):
            return False
        transition = min(self.transition_seconds, max(0.0, min(durations) / 3.0))
        if transition <= 0.01:
            return False
        command: List[str] = [ffmpeg, "-y"]
        for clip in clip_paths:
            command.extend(["-i", str(clip)])
        filters: List[str] = []
        video_label, audio_label = "0:v", "0:a"
        combined_duration = durations[0]
        for index in range(1, len(clip_paths)):
            v_next, a_next = f"v{index}", f"a{index}"
            offset = max(0.0, combined_duration - transition)
            filters.append(f"[{video_label}][{index}:v]xfade=transition=fadeblack:duration={transition:.3f}:offset={offset:.3f}[{v_next}]")
            filters.append(f"[{audio_label}][{index}:a]acrossfade=d={transition:.3f}:c1=tri:c2=tri[{a_next}]")
            video_label, audio_label = v_next, a_next
            combined_duration += durations[index] - transition
        filters.append(f"[{audio_label}]alimiter=limit=0.70:attack=5:release=50:level=disabled[aout]")
        command.extend([
            "-filter_complex", ";".join(filters), "-map", f"[{video_label}]", "-map", "[aout]",
            "-c:v", self.video_codec, "-preset", self.preset, "-crf", str(self.crf),
            "-c:a", self.audio_codec, "-movflags", "+faststart", str(output_path),
        ])
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=min(1800, max(300, int(combined_duration * 2))))
            success = output_path.is_file() and output_path.stat().st_size > 1024
            if success:
                self._last_transition_overlap = transition
            return success
        except Exception as exc:
            logger.error("Transition assembly failed: %s", exc)
            return False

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

    def render_documentary(self, plan: Dict[str, Any], output_stem: str = "documentary_out") -> Dict[str, Any]:
        scenes = list(plan.get("scenes") or [])
        clip_paths: List[str] = []
        scene_durations: List[float] = []
        scene_cues: List[List[Dict[str, Any]]] = []
        self.voice_records = []
        self.asset_records = []

        for idx, sc in enumerate(scenes, start=1):
            if not isinstance(sc, dict):
                raise RuntimeError(f"Scene {idx} is not a structured scene; refusing a partial documentary")
            narration = str(sc.get("narration") or "").strip()
            if not narration:
                raise RuntimeError(f"Scene {idx} has no narration text")
            base_dur = float(sc.get("duration_seconds") or 25.0)
            base_dur = max(6.0, min(self.max_scene_sec, base_dur))
            audio_file = self.build_dir / f"voice_{idx:03d}.mp3"
            audio_path, actual_dur = self._synthesize_scene_audio(
                narration, audio_file, fallback_sec=base_dur, stage=str(sc.get("stage") or "")
            )
            if not audio_path:
                raise RuntimeError(f"Scene {idx} has no usable narration audio")
            scene_dur = max(5.0, min(self.max_scene_sec + 10.0, actual_dur if audio_path else base_dur))
            voice_meta = dict(self._last_voice_meta)
            scene_id = str(sc.get("scene_number") or idx)
            self.voice_records.append({
                "scene_id": scene_id,
                "script": narration,
                "stage": str(sc.get("stage") or ""),
                "sound_profile": str(voice_meta.get("sound_profile") or ""),
                "boundary_transcript": str(voice_meta.get("boundary_transcript") or ""),
                "alignment_mode": str(voice_meta.get("alignment_mode") or "unverified"),
                "cues": list(voice_meta.get("cues") or []),
                "audio_duration_seconds": round(scene_dur, 3),
            })
            scene_cues.append(list(voice_meta.get("cues") or []))

            clip = self._build_scene_clip(sc, idx=idx, audio_path=audio_path, duration=scene_dur)
            if clip:
                clip_paths.append(clip)
                scene_durations.append(scene_dur)
            else:
                raise RuntimeError(f"Scene {idx} failed to render; refusing to omit it from the documentary")

        final_video = self.build_dir / f"{output_stem}.mp4"
        thumb_file = self.build_dir / f"{output_stem}.png"
        self._create_thumbnail(plan, thumb_file)

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg and clip_paths:
            assembled = self._assemble_transition_clips(clip_paths, final_video)
            if not assembled:
                concat_list = self.build_dir / "concat_list.txt"
                concat_list.write_text("\n".join(f"file '{Path(p).resolve()}'" for p in clip_paths) + "\n", encoding="utf-8")
                try:
                    subprocess.run(
                        [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
                         "-c:v", self.video_codec, "-preset", self.preset, "-crf", str(self.crf),
                         "-c:a", self.audio_codec, str(final_video)],
                        check=True, capture_output=True, timeout=min(1200, max(300, len(clip_paths) * 25)),
                    )
                except Exception as exc:
                    logger.error("Final concat failed: %s", exc)
                    shutil.copy2(clip_paths[0], final_video)
        elif clip_paths:
            self._last_transition_overlap = 0.0
            shutil.copy2(clip_paths[0], final_video)
        else:
            self._last_transition_overlap = 0.0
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

        qc = validate_video(str(final_video), profile="long", config=self.config)
        if not qc.get("ok"):
            raise RuntimeError("Rendered documentary failed quality checks: " + "; ".join(qc.get("errors") or []))

        subtitle_path = self.build_dir / f"{output_stem}.srt"
        research_path = self.build_dir / f"{output_stem}_research_packet.json"
        rights_path = self.build_dir / f"{output_stem}_assets_manifest.json"
        voice_manifest_path = self.build_dir / f"{output_stem}_voice_manifest.json"
        transition_overlap = float(getattr(self, "_last_transition_overlap", 0.0) or 0.0)
        scene_offsets: List[float] = []
        offset = 0.0
        for scene_index, duration in enumerate(scene_durations):
            scene_offsets.append(offset)
            offset += duration - (transition_overlap if scene_index < len(scene_durations) - 1 else 0.0)
        timeline: List[Dict[str, Any]] = []
        for scene_index, scene in enumerate(scenes):
            if not isinstance(scene, dict) or scene_index >= len(scene_durations):
                continue
            start = scene_offsets[scene_index]
            duration = scene_durations[scene_index]
            timeline.append({
                "scene_number": str(scene.get("scene_number") or scene_index + 1),
                "stage": str(scene.get("stage") or ""),
                "start_seconds": round(start, 3),
                "end_seconds": round(start + duration, 3),
                "duration_seconds": round(duration, 3),
                "narration": str(scene.get("narration") or ""),
                "claim_ids": list(scene.get("claim_ids") or []),
            })
        timeline_path = self.build_dir / f"{output_stem}_timeline.json"
        timeline_path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
        write_srt(plan, scene_durations, subtitle_path, scene_cues=scene_cues, scene_offsets=scene_offsets)
        packet = plan.get("research_packet") if isinstance(plan.get("research_packet"), dict) else {}
        research_path.write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
        rights_path.write_text(json.dumps({"schema_version": 1, "assets": self.asset_records}, ensure_ascii=False, indent=2), encoding="utf-8")
        voice_manifest_path.write_text(json.dumps({"schema_version": 1, "provider": "Edge TTS word boundaries when available; sentence-boundary timing otherwise", "scenes": self.voice_records}, ensure_ascii=False, indent=2), encoding="utf-8")
        thumbnail_qc = validate_thumbnail(thumb_file, format_type="long")
        if not thumbnail_qc.get("ok"):
            raise RuntimeError("Rendered thumbnail failed quality checks: " + "; ".join(thumbnail_qc.get("errors") or []))
        if packet:
            self._burn_subtitles(final_video, subtitle_path)
            qc = validate_video(str(final_video), profile="long", config=self.config)
            if not qc.get("ok"):
                raise RuntimeError("Captioned documentary failed technical checks: " + "; ".join(qc.get("errors") or []))
            package_qc = validate_content_package(
                plan, packet, str(rights_path), str(subtitle_path),
                expected_duration=_probe_media_duration(str(final_video)), profile="long",
                thumbnail_path=str(thumb_file), voice_manifest=str(voice_manifest_path),
            )
            if not package_qc.get("ok"):
                raise RuntimeError("Rendered content package failed validation: " + "; ".join(package_qc.get("errors") or []))
        else:
            package_qc = {"ok": True, "mode": "legacy_no_research_packet"}

        return {
            "video_path": str(final_video),
            "thumbnail_path": str(thumb_file),
            "scene_count": str(len(clip_paths)),
            "subtitle_path": str(subtitle_path),
            "research_packet_path": str(research_path),
            "rights_manifest_path": str(rights_path),
            "voice_manifest_path": str(voice_manifest_path),
            "timeline_path": str(timeline_path),
            "timeline": timeline,
            "thumbnail_qc": thumbnail_qc,
            "content_qc": package_qc,
        }

    def _burn_subtitles(self, video_path: Path, subtitle_path: Path) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("FFmpeg is required to burn evidence-mode captions into the video")
        escaped = str(subtitle_path.resolve()).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        output = video_path.with_name(video_path.stem + "_captioned.mp4")
        subtitle_filter = self._subtitle_filter(escaped)
        command = [
            ffmpeg, "-y", "-i", str(video_path), "-vf", subtitle_filter,
            "-c:v", self.video_codec, "-preset", self.preset, "-crf", str(self.crf),
            "-c:a", "copy", str(output),
        ]
        subprocess.run(command, check=True, capture_output=True, timeout=900)
        if not output.exists() or output.stat().st_size <= 1024:
            raise RuntimeError("FFmpeg subtitle burn produced no valid output")
        output.replace(video_path)

    def _subtitle_filter(self, escaped_filename: str) -> str:
        return (
            f"subtitles=filename='{escaped_filename}':original_size={self.width}x{self.height}:force_style="
            "'FontName=DejaVu Sans,Bold=1,FontSize=34,Outline=3,Shadow=0,BorderStyle=1,Alignment=2,MarginV=60'"
        )

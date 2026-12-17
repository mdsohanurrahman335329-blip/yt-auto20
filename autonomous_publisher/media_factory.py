"""Produces synchronized 8-12 min Long documentaries and 30-55s Shorts with matched footage & motion."""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from autonomous_publisher.metadata_studio import MetadataAndThumbnailStudio
from autonomous_publisher.retention_brain import RetentionBrain
from src.quality_gate import validate_video

try:
    from src.footage import FootageFetcher
except Exception:
    FootageFetcher = None  # type: ignore

try:
    from src.renderer import DocumentaryRenderer
except Exception:
    DocumentaryRenderer = None  # type: ignore

try:
    from src.voice import VoiceEngine
except Exception:
    VoiceEngine = None  # type: ignore

logger = logging.getLogger("yt_auto20.media_factory")


def _probe_seconds(path: str, fallback: float) -> float:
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
        if sz > 1024:
            return max(4.0, sz / 16000.0)
    except Exception:
        pass
    return fallback


def _escape_caption(text: str, max_chars: int = 72) -> str:
    s = re.sub(r"[^\x20-\x7E]", " ", str(text or ""))
    s = " ".join(s.split()).strip()
    s = s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "").replace("%", "")
    return s[:max_chars]


class MediaFactory:
    """Builds both 8-12 min Long documentaries and 30-55s Shorts with audio-visual synchronization."""

    def __init__(
        self,
        config: Dict[str, Any],
        work_dir: Path,
        brain: RetentionBrain,
        studio: MetadataAndThumbnailStudio,
    ) -> None:
        self.config = config or {}
        self.work_dir = Path(work_dir)
        self.stage_dir = self.work_dir / "factory_stage"
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.brain = brain
        self.studio = studio

        self.footage = FootageFetcher(config) if FootageFetcher is not None else None
        self.long_renderer = DocumentaryRenderer(config, footage=self.footage) if DocumentaryRenderer is not None else None
        try:
            self.voice = VoiceEngine(config) if VoiceEngine is not None else None
        except Exception:
            self.voice = None

        r_cfg = self.config.get("render") if isinstance(self.config.get("render"), dict) else {}
        self.fps = int(r_cfg.get("fps") or 30)
        self.vcodec = str(r_cfg.get("video_codec") or "libx264")
        self.acodec = str(r_cfg.get("audio_codec") or "aac")
        self.crf = int(r_cfg.get("crf") or 21)
        self.preset = str(r_cfg.get("preset") or "medium")

    def _synth_voice(self, text: str, out_mp3: Path, fallback_sec: float) -> Tuple[Optional[str], float]:
        if self.voice is not None:
            for fn_name in ("synthesize", "generate_audio", "speak", "text_to_speech"):
                fn = getattr(self.voice, fn_name, None)
                if callable(fn):
                    try:
                        res = fn(text, str(out_mp3))
                        cand = str(out_mp3)
                        hinted_dur: Optional[float] = None
                        if isinstance(res, str) and res:
                            cand = res
                        elif isinstance(res, dict):
                            cand = str(res.get("audio_path") or res.get("path") or out_mp3)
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
                            probed = _probe_seconds(cand, hinted_dur if hinted_dur and hinted_dur > 0.5 else fallback_sec)
                            return cand, probed
                    except Exception:
                        pass

        logger.error("Narration synthesis failed; refusing to substitute silent audio")
        return None, max(4.0, fallback_sec)

    def _fetch_scene_media(self, scene: Dict[str, Any], idx: int) -> Optional[str]:
        if self.footage is None:
            return None
        v_type = str(scene.get("visual_type") or "parallax_25d")
        query = str(scene.get("footage_query") or "documentary landscape").strip()
        fallbacks = list(scene.get("fallback_queries") or [])

        prefer_order = ("video", "image") if idx % 2 == 1 else ("image", "video")
        if v_type == "math_visual":
            prefer_order = ("image", "video")

        for m_type in prefer_order:
            found = self.footage.fetch_media(query=query, media_type=m_type, fallback_queries=fallbacks)
            if found and os.path.exists(found):
                return found
        return None

    def _render_clip_with_motion(
        self,
        media_path: Optional[str],
        scene: Dict[str, Any],
        audio_path: Optional[str],
        duration: float,
        out_mp4: Path,
        width: int,
        height: int,
    ) -> bool:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return False

        fixes = self.brain.state.get("active_fixes") or {}
        cap_max = int(fixes.get("caption_max_chars") or 72)
        cap_txt = _escape_caption(scene.get("on_screen_text") or scene.get("narration") or "", max_chars=cap_max)

        src_path = media_path
        if not src_path or not os.path.exists(src_path):
            slide_png = out_mp4.with_suffix(".png")
            if self.long_renderer is not None and hasattr(self.long_renderer, "_create_graphic_slide"):
                src_path = self.long_renderer._create_graphic_slide(scene, slide_png)
            if not src_path or not os.path.exists(src_path):
                self.studio.render_thumbnail(
                    str(scene.get("on_screen_text") or "Documentary Scene"),
                    slide_png,
                    format_type="short" if height > width else "long",
                )
                src_path = str(slide_png)

        is_vid = Path(src_path).suffix.lower() in (".mp4", ".mov", ".webm", ".mkv")
        cmd: List[str] = [ffmpeg, "-y"]
        if is_vid:
            cmd.extend(["-stream_loop", "-1", "-i", src_path])
        else:
            cmd.extend(["-loop", "1", "-i", src_path])

        if audio_path and os.path.exists(audio_path):
            cmd.extend(["-i", audio_path])

        if is_vid:
            vf = (
                f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},fps={self.fps},format=yuv420p"
            )
        else:
            frames = max(1, int(round(duration * self.fps)))
            if width > height:
                vf = (
                    f"scale={int(width*1.25)}:{int(height*1.25)}:force_original_aspect_ratio=increase,"
                    f"crop={int(width*1.25)}:{int(height*1.25)},"
                    f"zoompan=z='min(zoom+0.0007,1.14)':x='(iw-iw/zoom)*(0.5+0.3*sin(on/45))':y='(ih-ih/zoom)/2':"
                    f"d={frames}:s={width}x{height}:fps={self.fps},format=yuv420p"
                )
            else:
                vf = (
                    f"scale={int(width*1.3)}:{int(height*1.3)}:force_original_aspect_ratio=increase,"
                    f"crop={int(width*1.3)}:{int(height*1.3)},"
                    f"zoompan=z='min(zoom+0.0008,1.15)':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)*(0.5+0.3*cos(on/40))':"
                    f"d={frames}:s={width}x{height}:fps={self.fps},format=yuv420p"
                )

        if cap_txt:
            y_cap = "h-190" if height > width else "h-92"
            vf += (
                f",drawtext=text='{cap_txt}':fontcolor=white:fontsize={32 if height > width else 28}:"
                f"box=1:boxcolor=black@0.6:boxborderw=10:x=(w-text_w)/2:y={y_cap}"
            )

        cmd.extend(["-vf", vf, "-t", f"{duration:.2f}"])
        if audio_path and os.path.exists(audio_path):
            cmd.extend(["-c:v", self.vcodec, "-preset", self.preset, "-crf", str(self.crf), "-c:a", self.acodec, "-shortest"])
        else:
            cmd.extend(["-c:v", self.vcodec, "-preset", self.preset, "-crf", str(self.crf), "-an"])

        cmd.append(str(out_mp4))
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=max(90, int(duration) + 45))
            return out_mp4.exists() and out_mp4.stat().st_size > 1024
        except Exception as exc:
            logger.warning("Clip render fallback for %s: %s", out_mp4.name, exc)
            return False

    def _concat_clips(self, clip_paths: List[str], out_mp4: Path, copy_stream: bool = False) -> bool:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg or not clip_paths:
            return False
        valid_clips = [p for p in clip_paths if p and os.path.exists(p) and os.path.getsize(p) > 512]
        if not valid_clips:
            return False

        list_file = out_mp4.parent / f"{out_mp4.stem}_concat.txt"
        list_file.write_text("\n".join(f"file '{Path(p).resolve()}'" for p in valid_clips) + "\n", encoding="utf-8")

        if copy_stream:
            try:
                subprocess.run(
                    [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(out_mp4)],
                    check=True,
                    capture_output=True,
                    timeout=180,
                )
                if out_mp4.exists() and out_mp4.stat().st_size > 1024:
                    return True
            except Exception:
                pass

        dyn_timeout = min(900, max(240, len(valid_clips) * 25))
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
                    str(list_file),
                    "-c:v",
                    self.vcodec,
                    "-preset",
                    self.preset,
                    "-crf",
                    str(self.crf),
                    "-c:a",
                    self.acodec,
                    str(out_mp4),
                ],
                check=True,
                capture_output=True,
                timeout=dyn_timeout,
            )
            return out_mp4.exists() and out_mp4.stat().st_size > 1024
        except Exception as exc:
            logger.error("Concat failed for %s: %s", out_mp4.name, exc)
            shutil.copy2(valid_clips[0], out_mp4)
            return out_mp4.exists()

    def _render_still_fallback_video(self, image_path: str, out_mp4: Path, duration: float = 10.0) -> bool:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg or not image_path or not os.path.exists(image_path):
            return False
        try:
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-loop",
                    "1",
                    "-i",
                    image_path,
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=44100:cl=stereo",
                    "-t",
                    f"{max(5.0, duration):.1f}",
                    "-vf",
                    f"scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps={self.fps},format=yuv420p",
                    "-c:v",
                    self.vcodec,
                    "-preset",
                    "ultrafast",
                    "-crf",
                    str(self.crf),
                    "-c:a",
                    self.acodec,
                    "-shortest",
                    str(out_mp4),
                ],
                check=True,
                capture_output=True,
                timeout=90,
            )
            return out_mp4.exists() and out_mp4.stat().st_size > 1024
        except Exception:
            return False

    def _mux_audio(self, video_path: Path, audio_path: str, out_mp4: Path, duration: float) -> bool:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg or not video_path.exists() or not audio_path or not os.path.exists(audio_path):
            return False
        try:
            subprocess.run(
                [
                    ffmpeg, "-y",
                    "-i", str(video_path),
                    "-i", audio_path,
                    "-map", "0:v:0",
                    "-map", "1:a:0",
                    "-t", f"{max(1.0, duration):.2f}",
                    "-c:v", "copy",
                    "-c:a", self.acodec,
                    "-shortest",
                    str(out_mp4),
                ],
                check=True,
                capture_output=True,
                timeout=max(90, int(duration) + 30),
            )
            return out_mp4.exists() and out_mp4.stat().st_size > 1024
        except Exception as exc:
            logger.error("Could not mux scene narration into %s: %s", out_mp4.name, exc)
            return False

    def build_long_video(self, plan: Dict[str, Any], stem: str, slot_index: int) -> Dict[str, Any]:
        meta = self.studio.build_package(plan, format_type="long", slot_index=slot_index)
        final_mp4 = self.stage_dir / f"{stem}.mp4"
        thumb_png = self.stage_dir / f"{stem}.png"
        self.studio.render_thumbnail(meta["title"], thumb_png, format_type="long", badge_text="DEEP DIVE")

        scenes = list(plan.get("scenes") or [])
        clips: List[str] = []
        total_sec = 0.0

        for idx, sc in enumerate(scenes, start=1):
            if not isinstance(sc, dict):
                continue
            narr = str(sc.get("narration") or "").strip()
            if not narr:
                raise RuntimeError(f"Long scene {idx} has no narration text")
            target_d = max(12.0, min(60.0, float(sc.get("duration_seconds") or 35.0)))
            voice_path = self.stage_dir / f"{stem}_v_{idx:03d}.mp3"
            aud, actual_d = self._synth_voice(narr, voice_path, fallback_sec=target_d)
            if not aud:
                raise RuntimeError(f"Long scene {idx} has no usable narration audio")
            scene_dur = max(8.0, min(65.0, actual_d if aud else target_d))

            if scene_dur > 24.0:
                half = scene_dur / 2.0
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", narr) if s.strip()]
                mid = max(1, len(sentences) // 2)
                parts = [
                    (" ".join(sentences[:mid]) or narr, half, "a"),
                    (" ".join(sentences[mid:]) or narr, scene_dur - half, "b"),
                ]
                sub_clips: List[str] = []
                for p_text, p_dur, suffix in parts:
                    sub_sc = dict(sc)
                    sub_sc["on_screen_text"] = p_text[:72]
                    if suffix == "b" and sc.get("fallback_queries"):
                        sub_sc["footage_query"] = sc["fallback_queries"][0]
                    media = self._fetch_scene_media(sub_sc, idx * 10 + (1 if suffix == "b" else 0))
                    sub_clip = self.stage_dir / f"{stem}_c_{idx:03d}_{suffix}.mp4"
                    if self._render_clip_with_motion(media, sub_sc, None, p_dur, sub_clip, 1920, 1080):
                        sub_clips.append(str(sub_clip))
                if len(sub_clips) != 2:
                    raise RuntimeError(f"Long scene {idx} did not render both visual segments")
                silent_scene = self.stage_dir / f"{stem}_sc_{idx:03d}_silent.mp4"
                if not self._concat_clips(sub_clips, silent_scene, copy_stream=True):
                    raise RuntimeError(f"Long scene {idx} visual segments could not be joined")
                voiced_scene = self.stage_dir / f"{stem}_sc_{idx:03d}.mp4"
                if not self._mux_audio(silent_scene, aud, voiced_scene, scene_dur):
                    raise RuntimeError(f"Long scene {idx} narration could not be muxed")
                clips.append(str(voiced_scene))
                total_sec += scene_dur
            else:
                media = self._fetch_scene_media(sc, idx)
                clip_out = self.stage_dir / f"{stem}_c_{idx:03d}.mp4"
                if self._render_clip_with_motion(media, sc, aud, scene_dur, clip_out, 1920, 1080):
                    clips.append(str(clip_out))
                    total_sec += scene_dur
                else:
                    raise RuntimeError(f"Long scene {idx} failed to render")

        if not clips or not self._concat_clips(clips, final_mp4, copy_stream=False):
            raise RuntimeError("Long documentary could not be assembled")
        qc = validate_video(str(final_mp4), profile="long", config=self.config)
        if not qc.get("ok"):
            raise RuntimeError("Long documentary failed quality checks: " + "; ".join(qc.get("errors") or []))

        return {
            "format": "long",
            "slot": slot_index,
            "video_path": str(final_mp4),
            "thumbnail_path": str(thumb_png),
            "duration_seconds": round(total_sec, 1),
            "metadata": meta,
        }

    def build_short_video(self, plan: Dict[str, Any], stem: str, slot_index: int) -> Dict[str, Any]:
        meta = self.studio.build_package(plan, format_type="short", slot_index=slot_index)
        final_mp4 = self.stage_dir / f"{stem}_short_{slot_index}.mp4"
        thumb_png = self.stage_dir / f"{stem}_short_{slot_index}.png"
        self.studio.render_thumbnail(meta["title"], thumb_png, format_type="short", badge_text="SHORT")

        scenes = list(plan.get("scenes") or [])
        picked = scenes[(slot_index - 1) % max(1, len(scenes))] if scenes else {}
        hook_line = str(plan.get("hook") or "")
        body_line = str(picked.get("narration") or f"{plan.get('topic')} matters more than most people realize.")
        short_script = f"{hook_line} {body_line}"
        short_script = " ".join(short_script.split()[:105])

        voice_path = self.stage_dir / f"{stem}_s_{slot_index}.mp3"
        aud, dur = self._synth_voice(short_script, voice_path, fallback_sec=42.0)
        if not aud:
            raise RuntimeError("Short has no usable narration audio")
        dur = max(20.0, min(58.0, dur))

        sc_copy = dict(picked)
        sc_copy["on_screen_text"] = meta["title"][:65]
        media = self._fetch_scene_media(sc_copy, idx=900 + slot_index)
        ok = self._render_clip_with_motion(media, sc_copy, aud, dur, final_mp4, 1080, 1920)
        if not ok:
            raise RuntimeError("Short render failed")
        qc = validate_video(str(final_mp4), profile="short", config=self.config)
        if not qc.get("ok"):
            raise RuntimeError("Short failed quality checks: " + "; ".join(qc.get("errors") or []))

        return {
            "format": "short",
            "slot": slot_index,
            "video_path": str(final_mp4),
            "thumbnail_path": str(thumb_png),
            "duration_seconds": round(dur, 1),
            "metadata": meta,
        }

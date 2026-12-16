from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

from src.footage import FootageFetcher
from src.visuals import VisualGenerator

logger = logging.getLogger(__name__)


class DocumentaryRenderer:
    """
    Renders 8-12 minute voice-synced documentaries with 2D graphics, 2.5D parallax/motion,
    3D/stock footage scenes, captions, and a high-contrast thumbnail via ffmpeg.
    """

    def __init__(self, config: Dict[str, Any], footage: Optional[FootageFetcher] = None) -> None:
        self.config = config
        self.footage = footage or FootageFetcher(config)
        self.visuals = VisualGenerator(config)

        render_cfg = config.get("render", {}) or {}
        docu_cfg = config.get("documentary", {}) or {}

        self.width: int = int(render_cfg.get("output_width", 1920))
        self.height: int = int(render_cfg.get("output_height", 1080))
        self.fps: int = int(render_cfg.get("fps", 30))
        self.video_codec: str = str(render_cfg.get("video_codec", "libx264"))
        self.audio_codec: str = str(render_cfg.get("audio_codec", "aac"))
        self.crf: int = int(render_cfg.get("crf", 21))
        self.preset: str = str(render_cfg.get("preset", "medium"))

        # Allow long-form scenes (8-12 min documentary support)
        self.max_scene_sec: float = float(render_cfg.get("max_scene_duration_seconds", 65.0))
        self.min_duration_sec: float = float(docu_cfg.get("min_duration_seconds", 480.0))
        self.max_duration_sec: float = float(docu_cfg.get("max_duration_seconds", 720.0))
        self.target_duration_sec: float = float(docu_cfg.get("target_duration_seconds", 600.0))
        self.words_per_second: float = float(docu_cfg.get("words_per_second", 2.35))

        self.enable_tts: bool = bool(render_cfg.get("enable_tts", True))
        self.tts_voice: str = str(render_cfg.get("tts_voice", "en-US-GuyNeural"))
        self.enable_captions: bool = bool(render_cfg.get("enable_captions", True))

        self.retries: int = max(0, int(render_cfg.get("retries_per_step", 2)))
        self.backoff_sec: float = float(render_cfg.get("retry_backoff_seconds", 3))

        work_dir = Path(config.get("project", {}).get("work_dir", "/tmp/docu_work"))
        self.build_dir = work_dir / "build"
        self.audio_dir = self.build_dir / "audio"
        self.build_dir.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)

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

    def _probe_media_duration(self, media_path: Path) -> Optional[float]:
        if not media_path.exists() or shutil.which("ffprobe") is None:
            return None
        try:
            proc = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_format",
                    str(media_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                data = json.loads(proc.stdout)
                dur = data.get("format", {}).get("duration")
                if dur is not None:
                    val = float(dur)
                    if val > 0:
                        return val
        except Exception:
            pass
        return None

    async def _synth_edge_tts_async(self, text: str, out_mp3: Path) -> bool:
        try:
            import edge_tts  # type: ignore

            communicate = edge_tts.Communicate(text, voice=self.tts_voice)
            await communicate.save(str(out_mp3))
            return out_mp3.exists() and out_mp3.stat().st_size > 200
        except Exception:
            return False

    def _synthesize_narration_audio(self, text: str, stem_name: str) -> Optional[Path]:
        cleaned = " ".join((text or "").split()).strip()
        if not cleaned or not self.enable_tts:
            return None

        out_wav = self.audio_dir / f"{stem_name}.wav"
        if out_wav.exists() and out_wav.stat().st_size > 200:
            return out_wav

        out_mp3 = self.audio_dir / f"{stem_name}.mp3"
        synth_ok = False

        # 1. Try edge-tts if available
        try:
            loop = asyncio.new_event_loop()
            try:
                synth_ok = loop.run_until_complete(self._synth_edge_tts_async(cleaned, out_mp3))
            finally:
                loop.close()
        except Exception:
            synth_ok = False

        # 2. Fallback to gTTS if edge-tts isn't available/reachable
        if not synth_ok:
            try:
                from gtts import gTTS  # type: ignore

                tts = gTTS(text=cleaned, lang="en", slow=False)
                tts.save(str(out_mp3))
                synth_ok = out_mp3.exists() and out_mp3.stat().st_size > 200
            except Exception:
                synth_ok = False

        if not synth_ok or not out_mp3.exists():
            return None

        # Normalize to 44.1kHz stereo WAV for exact duration probing & concat sync
        try:
            self._run_ffmpeg(
                [
                    "-i",
                    str(out_mp3),
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_s16le",
                    str(out_wav),
                ],
                step_name=f"norm_audio_{stem_name}",
            )
            return out_wav if out_wav.exists() else None
        except Exception as exc:
            logger.warning("TTS audio normalization failed for '%s': %s", stem_name, exc)
            return None

    @staticmethod
    def _escape_drawtext(text: str) -> str:
        t = (text or "").replace("\\", "\\\\").replace(":", "\\:").replace("'", "")
        t = re.sub(r"\s+", " ", t).strip()
        return t[:140]

    def _wrap_caption(self, text: str, max_chars: int = 58) -> str:
        words = (text or "").split()
        if not words:
            return ""
        lines: List[str] = []
        cur = ""
        for w in words:
            trial = f"{cur} {w}".strip()
            if len(trial) <= max_chars:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return "\n".join(lines[:2])

    def _build_motion_vf(
        self,
        scene: Dict[str, Any],
        is_video: bool,
        duration: float,
        index: int,
    ) -> str:
        """
        Build 2D / 2.5D / 3D / stock motion filter chain synced to scene duration.
        """
        stype = str(scene.get("scene_type") or "").lower()
        mstyle = str(scene.get("motion_style") or "").lower()
        cmotion = str(scene.get("camera_motion") or "").lower()

        # Classify motion mode
        if not mstyle:
            if stype in ("board_sketch", "math_visual", "live_route_map"):
                mstyle = "2d_graphic"
            elif stype == "parallax_25d":
                mstyle = "25d_parallax"
            elif stype == "render_3d":
                mstyle = "3d_render"
            else:
                mstyle = "stock_footage"

        frames = max(30, int(math.ceil(duration * self.fps)))
        base_pad = (
            f"scale={self.width}:{self.height}:force_original_aspect_ratio=decrease,"
            f"pad={self.width}:{self.height}:(ow-iw)/2:(oh-ih)/2:#111827,"
            f"setsar=1"
        )

        filters: List[str] = []

        if not is_video:
            # Animated 2.5D / 3D / 2D motion on still visuals or diagrams
            if mstyle == "25d_parallax" or "parallax" in cmotion or "ken_burns" in cmotion:
                # Smooth 2.5D pan + depth zoom
                if index % 2 == 1:
                    zp = (
                        f"zoompan=z='min(zoom+0.0008,1.18)':"
                        f"x='iw*0.10*(on/{frames})':y='ih*0.08*(1-(on/{frames}))':"
                        f"d={frames}:s={self.width}x{self.height}:fps={self.fps}"
                    )
                else:
                    zp = (
                        f"zoompan=z='if(lte(on,1),1.16,max(1.0,zoom-0.0007))':"
                        f"x='iw*0.12*(1-(on/{frames}))':y='ih*0.07*(on/{frames})':"
                        f"d={frames}:s={self.width}x{self.height}:fps={self.fps}"
                    )
                filters.append(f"scale=2304:1296:force_original_aspect_ratio=increase,crop=2304:1296,{zp}")
            elif mstyle == "3d_render" or "orbit" in cmotion or "dolly" in cmotion:
                # 3D-style dynamic dolly-in & subtle lateral shift
                zp = (
                    f"zoompan=z='min(zoom+0.0010,1.22)':"
                    f"x='(iw-iw/zoom)*0.5 + (iw*0.06)*sin(2*PI*on/{frames})':"
                    f"y='(ih-ih/zoom)*0.5 + (ih*0.04)*cos(2*PI*on/{frames})':"
                    f"d={frames}:s={self.width}x{self.height}:fps={self.fps}"
                )
                filters.append(f"scale=2304:1296:force_original_aspect_ratio=increase,crop=2304:1296,{zp}")
            else:
                # Clean 2D board / math / map gentle zoom-in
                zp = (
                    f"zoompan=z='min(zoom+0.0005,1.10)':"
                    f"x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':"
                    f"d={frames}:s={self.width}x{self.height}:fps={self.fps}"
                )
                filters.append(f"{base_pad},{zp}")
        else:
            # Video footage: apply subtle motion/zoom + clean frame normalization
            if mstyle == "3d_render" or "zoom" in cmotion:
                filters.append(
                    f"scale=2112:1188:force_original_aspect_ratio=increase,"
                    f"crop=w='iw*0.92':h='ih*0.92':x='(iw-ow)*(0.5+0.35*sin(t/4))':y='(ih-oh)*(0.5+0.25*cos(t/5))',"
                    f"scale={self.width}:{self.height},setsar=1"
                )
            else:
                filters.append(base_pad)

        # Optional clean caption / voice-sync subtitle strip
        if self.enable_captions:
            narration = str(scene.get("narration") or "").strip()
            wrapped = self._wrap_caption(narration, max_chars=56)
            safe_cap = self._escape_drawtext(wrapped)
            if safe_cap and shutil.which("ffmpeg"):
                # Subtle bottom bar + readable caption text
                filters.append(
                    f"drawbox=x=120:y={self.height-145}:w={self.width-240}:h=92:color=black@0.55:t=fill,"
                    f"drawtext=text='{safe_cap}':fontcolor=white:fontsize=28:"
                    f"x=(w-text_w)/2:y={self.height-126}:line_spacing=6"
                )

        filters.append(f"fps={self.fps},format=yuv420p")
        return ",".join(filters)

    def _resolve_scene_media(self, scene: Dict[str, Any], title: str) -> Tuple[str, bool]:
        """
        Return (local_media_path, is_video) for a scene.
        """
        scene_id = int(scene.get("scene_id", 1))
        scene_type = str(scene.get("scene_type") or "board_sketch").lower()
        motion_style = str(scene.get("motion_style") or "").lower()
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

        want_media = "image" if (media_type == "image" or motion_style == "25d_parallax") else "video"
        fetched = self.footage.fetch_first_match(
            query=query,
            media_type=want_media,
        )
        if fetched and fetched.local_path and Path(fetched.local_path).exists():
            return fetched.local_path, fetched.media_type == "video"

        # Secondary attempt with opposite media type before board fallback
        alt_media = "video" if want_media == "image" else "image"
        fetched_alt = self.footage.fetch_first_match(query=query, media_type=alt_media)
        if fetched_alt and fetched_alt.local_path and Path(fetched_alt.local_path).exists():
            return fetched_alt.local_path, fetched_alt.media_type == "video"

        fallback_lines = scene.get("board_lines") or [query or title]
        return self.visuals.render_board_sketch(scene_id, title, fallback_lines), False

    def _balance_scenes_for_longform(self, scenes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Ensure total duration sits cleanly within [min_duration_sec, max_duration_sec] (8-12 min)
        while preserving narration word timing.
        """
        if not scenes:
            return scenes

        adjusted: List[Dict[str, Any]] = []
        for idx, sc in enumerate(scenes):
            copy_sc = dict(sc)
            narration = str(copy_sc.get("narration") or "")
            words = len(re.findall(r"\b\w+\b", narration))
            voice_sec = (words / max(1.5, self.words_per_second)) + 1.2 if words > 0 else 0.0
            raw_dur = float(copy_sc.get("duration_seconds") or 12.0)
            dur = max(voice_sec, raw_dur, 6.0)
            dur = min(self.max_scene_sec, dur)
            copy_sc["scene_id"] = idx + 1
            copy_sc["duration_seconds"] = round(dur, 2)
            adjusted.append(copy_sc)

        total = sum(float(s["duration_seconds"]) for s in adjusted)
        if total > self.max_duration_sec and total > 0:
            ratio = self.target_duration_sec / total
            for s in adjusted:
                s["duration_seconds"] = round(max(5.0, float(s["duration_seconds"]) * ratio), 2)

        return adjusted

    def render_scene_clip(
        self,
        scene: Dict[str, Any],
        title: str,
        index: int,
    ) -> Path:
        raw_dur = float(scene.get("duration_seconds", 12.0))
        planned_dur = max(4.0, min(self.max_scene_sec, raw_dur))

        narration = str(scene.get("narration") or "").strip()
        audio_path = self._synthesize_narration_audio(narration, f"scene_{index:02d}")
        audio_dur = self._probe_media_duration(audio_path) if audio_path else None

        # Sync visual duration to spoken narration length so voice & footage stay aligned
        if audio_dur is not None and audio_dur > 0:
            duration = max(planned_dur, min(self.max_scene_sec + 15.0, audio_dur + 1.0))
        else:
            duration = planned_dur

        media_path, is_video = self._resolve_scene_media(scene, title)
        clip_out = self.build_dir / f"scene_{index:02d}.mp4"
        vf_chain = self._build_motion_vf(scene, is_video=is_video, duration=duration, index=index)

        if audio_path and audio_path.exists():
            audio_inputs = ["-i", str(audio_path)]
            audio_map = ["-af", f"apad=pad_dur={duration:.2f}", "-t", f"{duration:.2f}"]
        else:
            audio_inputs = ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"]
            audio_map = ["-t", f"{duration:.2f}", "-shortest"]

        if is_video:
            args = [
                "-stream_loop",
                "-1",
                "-i",
                media_path,
                *audio_inputs,
                "-vf",
                vf_chain,
                "-c:v",
                self.video_codec,
                "-preset",
                self.preset,
                "-crf",
                str(self.crf),
                "-c:a",
                self.audio_codec,
                "-b:a",
                "128k",
                *audio_map,
                str(clip_out),
            ]
        else:
            args = [
                "-loop",
                "1",
                "-i",
                media_path,
                *audio_inputs,
                "-vf",
                vf_chain,
                "-c:v",
                self.video_codec,
                "-preset",
                self.preset,
                "-crf",
                str(self.crf),
                "-c:a",
                self.audio_codec,
                "-b:a",
                "128k",
                *audio_map,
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
                    "duration_seconds": 12,
                    "narration": f"Exploring {title} step by step.",
                    "board_lines": [title],
                }
            ]

        scenes = self._balance_scenes_for_longform(scenes)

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
                "-b:a",
                "128k",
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

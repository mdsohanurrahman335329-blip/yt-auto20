"""Produces synchronized 8-12 min Long documentaries and 30-55s Shorts with matched footage & motion."""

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

from autonomous_publisher.metadata_studio import MetadataAndThumbnailStudio
from autonomous_publisher.retention_brain import RetentionBrain
from src.quality_gate import validate_video
from src.content_quality import validate_content_package, validate_thumbnail, write_srt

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
        self.cinematic_grade_enabled = bool(r_cfg.get("cinematic_grade_enabled", True))
        f_cfg = self.config.get("footage") if isinstance(self.config.get("footage"), dict) else {}
        try:
            self.target_cut_seconds = max(3.0, min(15.0, float(f_cfg.get("target_cut_seconds") or 6.0)))
        except (TypeError, ValueError):
            self.target_cut_seconds = 6.0
        self.asset_records: List[Dict[str, Any]] = []
        self.voice_records: List[Dict[str, Any]] = []
        self._last_voice_meta: Dict[str, Any] = {}

    def _synth_voice(self, text: str, out_mp3: Path, fallback_sec: float) -> Tuple[Optional[str], float]:
        self._last_voice_meta = {"cues": [], "boundary_transcript": "", "alignment_mode": "unverified"}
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
                            self._last_voice_meta = {
                                "cues": list(res.get("cues") or []),
                                "boundary_transcript": str(res.get("boundary_transcript") or ""),
                                "alignment_mode": str(res.get("alignment_mode") or "unverified"),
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
                            }

                        if os.path.exists(cand) and os.path.getsize(cand) > 512:
                            probed = _probe_seconds(cand, hinted_dur if hinted_dur and hinted_dur > 0.5 else fallback_sec)
                            return cand, probed
                    except Exception:
                        pass

        logger.error("Narration synthesis failed; refusing to substitute silent audio")
        return None, max(4.0, fallback_sec)

    def _plan_cuts(self, narration: str, scene_dur: float) -> List[Tuple[str, float]]:
        """Split one scene into short visual cuts (~target_cut_seconds) aligned to the spoken text.

        Returns [(text_of_cut, seconds)] whose seconds add up exactly to scene_dur.
        """
        text = " ".join(str(narration or "").split())
        scene_dur = max(1.0, float(scene_dur))
        n = max(1, int(round(scene_dur / self.target_cut_seconds)))
        n = min(n, max(1, int(scene_dur // 2.5)))
        units = [u.strip() for u in re.split(r"(?<=[.!?])\s+", text) if u.strip()] or [text]
        if len(units) < n:
            finer: List[str] = []
            for unit in units:
                parts = [p.strip() for p in re.split(r"(?<=[,;:])\s+", unit) if p.strip()]
                finer.extend(parts or [unit])
            units = finer
        n = max(1, min(n, len(units)))
        if n == 1:
            return [(text, scene_dur)]
        words = [max(1, len(u.split())) for u in units]
        total_words = float(sum(words))
        groups: List[List[int]] = [[] for _ in range(n)]
        cumulative = 0.0
        for index, count in enumerate(words):
            midpoint = (cumulative + count / 2.0) / total_words
            slot = min(n - 1, int(midpoint * n))
            groups[slot].append(index)
            cumulative += count
        groups = [g for g in groups if g]
        out: List[Tuple[str, float]] = []
        used = 0.0
        for gi, group in enumerate(groups):
            share = sum(words[i] for i in group) / total_words
            dur = scene_dur - used if gi == len(groups) - 1 else round(scene_dur * share, 3)
            used += dur
            out.append((" ".join(units[i] for i in group), max(1.0, dur)))
        return out

    def _fetch_scene_media(self, scene: Dict[str, Any], idx: int) -> Optional[str]:
        if self.footage is None:
            return None
        if str(scene.get("visual_mode") or "").lower() == "graphic":
            return None
        v_type = str(scene.get("visual_type") or "parallax_25d")
        query = str(scene.get("footage_query") or "documentary landscape").strip()
        fallbacks = list(scene.get("fallback_queries") or [])

        prefer_order = ("video", "image") if idx % 2 == 1 else ("image", "video")
        if v_type == "math_visual":
            prefer_order = ("image", "video")

        for m_type in prefer_order:
            if str(scene.get("visual_mode") or "").lower() in {"broll", "stock", "archive"}:
                fetch_with_rights = getattr(self.footage, "fetch_media_with_provenance", None)
                if not callable(fetch_with_rights):
                    continue
                found = fetch_with_rights(query=query, media_type=m_type, fallback_queries=fallbacks)
                if found:
                    local_path, provenance = found
                    provenance["scene_id"] = str(scene.get("scene_number") or idx)
                    self.asset_records.append(provenance)
                    return local_path
                continue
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
        cap_txt = _escape_caption(scene.get("on_screen_text") or "", max_chars=min(cap_max, 48))

        src_path = media_path
        if not src_path or not os.path.exists(src_path):
            if str(scene.get("visual_mode") or "").lower() in {"broll", "stock", "archive"}:
                logger.error("No rights-verified footage for B-roll scene; refusing slide fallback")
                return False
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
                variant = int(scene.get("_cut_variant") or 0) % 4
                step = 0.14 / max(1, frames)  # reach the same final zoom whatever the clip length
                if variant == 0:    # slow push-in
                    zx = f"z='min(1+on*{step:.6f},1.14)':x='(iw-iw/zoom)*(0.5+0.3*sin(on/45))':y='(ih-ih/zoom)/2'"
                elif variant == 1:  # pull-out
                    zx = f"z='max(1.14-on*{step:.6f},1.0)':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)*0.35'"
                elif variant == 2:  # pan right
                    zx = f"z='1.10':x='(iw-iw/zoom)*on/{frames}':y='(ih-ih/zoom)/2'"
                else:               # pan left
                    zx = f"z='1.10':x='(iw-iw/zoom)*(1-on/{frames})':y='(ih-ih/zoom)/2'"
                vf = (
                    f"scale={int(width*1.25)}:{int(height*1.25)}:force_original_aspect_ratio=increase,"
                    f"crop={int(width*1.25)}:{int(height*1.25)},"
                    f"zoompan={zx}:d={frames}:s={width}x{height}:fps={self.fps},format=yuv420p"
                )
            else:
                vf = (
                    f"scale={int(width*1.3)}:{int(height*1.3)}:force_original_aspect_ratio=increase,"
                    f"crop={int(width*1.3)}:{int(height*1.3)},"
                    f"zoompan=z='min(zoom+0.0008,1.15)':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)*(0.5+0.3*cos(on/40))':"
                    f"d={frames}:s={width}x{height}:fps={self.fps},format=yuv420p"
                )

        if self.cinematic_grade_enabled:
            vf += ",eq=contrast=1.04:saturation=1.05:brightness=0.0,colorbalance=rs=0.01:bs=-0.01:rm=0.005:bm=-0.005"

        if cap_txt:
            if height > width:
                vf += (
                    f",drawtext=text='{cap_txt}':fontcolor=white:fontsize=32:"
                    f"box=1:boxcolor=black@0.6:boxborderw=10:x=(w-text_w)/2:y=h-190"
                )
            else:
                # lower-third style label at the top-left so it never collides with burned subtitles
                vf += (
                    f",drawtext=text='{cap_txt}':fontcolor=white:fontsize=40:"
                    f"box=1:boxcolor=black@0.55:boxborderw=14:x=64:y=64"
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
        thumbnail_qc = validate_thumbnail(thumb_png, format_type="long")
        if not thumbnail_qc.get("ok"):
            raise RuntimeError("Long thumbnail failed quality checks: " + "; ".join(thumbnail_qc.get("errors") or []))

        scenes = list(plan.get("scenes") or [])
        self.asset_records = []
        self.voice_records = []
        clips: List[str] = []
        total_sec = 0.0
        timeline: List[Dict[str, Any]] = []
        scene_durations: List[float] = []
        scene_cues: List[List[Dict[str, Any]]] = []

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
            self.voice_records.append({
                "scene_id": str(sc.get("scene_number") or idx),
                "script": narr,
                "boundary_transcript": str(self._last_voice_meta.get("boundary_transcript") or ""),
                "alignment_mode": str(self._last_voice_meta.get("alignment_mode") or "unverified"),
                "cues": list(self._last_voice_meta.get("cues") or []),
                "audio_duration_seconds": round(scene_dur, 3),
            })
            scene_cues.append(list(self._last_voice_meta.get("cues") or []))
            scene_start = total_sec

            scene_mode = str(sc.get("visual_mode") or "").lower()
            cuts = [(narr, scene_dur)] if scene_mode == "graphic" else self._plan_cuts(narr, scene_dur)
            base_queries = [str(sc.get("footage_query") or "").strip()] + [
                str(q).strip() for q in (sc.get("fallback_queries") or []) if str(q).strip()
            ]
            base_queries = [q for q in base_queries if q] or ["historical archive photograph"]
            cut_clips: List[str] = []
            last_media: Optional[str] = None
            for ci, (cut_text, cut_dur) in enumerate(cuts):
                is_last = ci == len(cuts) - 1
                render_dur = cut_dur + (0.25 if is_last else 0.0)  # keep video >= audio so -shortest never clips narration
                cut_sc = dict(sc)
                cut_sc["footage_query"] = base_queries[ci % len(base_queries)]
                cut_sc["fallback_queries"] = [q for q in base_queries if q != cut_sc["footage_query"]]
                cut_sc["on_screen_text"] = str(sc.get("on_screen_text") or "")[:60] if ci == 0 else ""
                cut_sc["_cut_variant"] = (idx + ci) % 4
                media = self._fetch_scene_media(cut_sc, idx * 100 + ci)
                if not media and last_media:
                    media = last_media  # reuse an already-licensed asset with a different camera move
                if not media and ci == 0 and scene_mode in {"broll", "stock", "archive"}:
                    logger.warning(
                        "Scene %d: no licensed footage found; switching this scene to an evidence graphic instead of aborting",
                        idx,
                    )
                    sc["visual_mode"] = "graphic"
                    cut_sc["visual_mode"] = "graphic"
                    scene_mode = "graphic"
                    cuts = [(narr, scene_dur)]
                    render_dur = scene_dur + 0.25
                    cut_sc["on_screen_text"] = str(sc.get("on_screen_text") or "")[:60]
                if media:
                    last_media = media
                cut_clip = self.stage_dir / f"{stem}_c_{idx:03d}_{ci:02d}.mp4"
                ok = self._render_clip_with_motion(media, cut_sc, None, render_dur, cut_clip, 1920, 1080)
                if not ok and last_media and media != last_media:
                    ok = self._render_clip_with_motion(last_media, cut_sc, None, render_dur, cut_clip, 1920, 1080)
                if not ok:
                    raise RuntimeError(f"Long scene {idx} cut {ci + 1}/{len(cuts)} failed to render")
                cut_clips.append(str(cut_clip))
                if scene_mode == "graphic":
                    break
            silent_scene = self.stage_dir / f"{stem}_sc_{idx:03d}_silent.mp4"
            if len(cut_clips) == 1:
                shutil.copy2(cut_clips[0], silent_scene)
            elif not self._concat_clips(cut_clips, silent_scene, copy_stream=True):
                raise RuntimeError(f"Long scene {idx} visual cuts could not be joined")
            voiced_scene = self.stage_dir / f"{stem}_sc_{idx:03d}.mp4"
            if not self._mux_audio(silent_scene, aud, voiced_scene, scene_dur):
                raise RuntimeError(f"Long scene {idx} narration could not be muxed")
            clips.append(str(voiced_scene))
            total_sec += scene_dur
            scene_durations.append(scene_dur)
            timeline.append({
                "scene_number": str(sc.get("scene_number") or idx),
                "stage": str(sc.get("stage") or ""),
                "start_seconds": round(scene_start, 3),
                "end_seconds": round(total_sec, 3),
                "duration_seconds": round(total_sec - scene_start, 3),
                "narration": narr,
                "claim_ids": list(sc.get("claim_ids") or []),
            })

        assembled = False
        if clips and self.long_renderer is not None and callable(getattr(self.long_renderer, "_assemble_transition_clips", None)):
            assembled = bool(self.long_renderer._assemble_transition_clips(clips, final_mp4))
        if not assembled and clips:
            assembled = self._concat_clips(clips, final_mp4, copy_stream=False)
        if not clips or not assembled:
            raise RuntimeError("Long documentary could not be assembled")
        transition_overlap = float(getattr(self.long_renderer, "_last_transition_overlap", 0.0) or 0.0)
        scene_offsets: List[float] = []
        actual_cursor = 0.0
        for index, item in enumerate(timeline):
            scene_offsets.append(actual_cursor)
            item["start_seconds"] = round(actual_cursor, 3)
            item["end_seconds"] = round(actual_cursor + float(item["duration_seconds"]), 3)
            actual_cursor += float(item["duration_seconds"]) - (transition_overlap if index < len(timeline) - 1 else 0.0)
        qc = validate_video(str(final_mp4), profile="long", config=self.config)
        if not qc.get("ok"):
            raise RuntimeError("Long documentary failed quality checks: " + "; ".join(qc.get("errors") or []))

        evidence_mode = isinstance(plan.get("research_packet"), dict)
        subtitle_path = self.stage_dir / f"{stem}.srt"
        research_path = self.stage_dir / f"{stem}_research_packet.json"
        rights_path = self.stage_dir / f"{stem}_assets_manifest.json"
        voice_manifest_path = self.stage_dir / f"{stem}_voice_manifest.json"
        timeline_path = self.stage_dir / f"{stem}_timeline.json"
        write_srt(plan, scene_durations, subtitle_path, scene_cues=scene_cues, scene_offsets=scene_offsets)
        packet = plan.get("research_packet") if evidence_mode else {}
        research_path.write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
        rights_path.write_text(json.dumps({"schema_version": 1, "assets": self.asset_records}, ensure_ascii=False, indent=2), encoding="utf-8")
        voice_manifest_path.write_text(json.dumps({"schema_version": 1, "provider": "Edge TTS word boundaries when available; sentence-boundary timing otherwise", "scenes": self.voice_records}, ensure_ascii=False, indent=2), encoding="utf-8")
        timeline_path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
        content_qc: Dict[str, Any] = {"ok": True, "mode": "legacy_no_research_packet"}
        if evidence_mode:
            self.long_renderer._burn_subtitles(final_mp4, Path(subtitle_path))
            qc = validate_video(str(final_mp4), profile="long", config=self.config)
            if not qc.get("ok"):
                raise RuntimeError("Captioned Long failed technical QC: " + "; ".join(qc.get("errors") or []))
            content_qc = validate_content_package(
                plan, packet, str(rights_path), str(subtitle_path),
                expected_duration=_probe_seconds(str(final_mp4), total_sec), profile="long",
                thumbnail_path=str(thumb_png), voice_manifest=str(voice_manifest_path),
            )
            if not content_qc.get("ok"):
                raise RuntimeError("Long content package failed validation: " + "; ".join(content_qc.get("errors") or []))

        return {
            "format": "long",
            "slot": slot_index,
            "video_path": str(final_mp4),
            "thumbnail_path": str(thumb_png),
            "duration_seconds": round(total_sec, 1),
            "metadata": meta,
            "subtitle_path": str(subtitle_path),
            "research_packet_path": str(research_path),
            "rights_manifest_path": str(rights_path),
            "voice_manifest_path": str(voice_manifest_path),
            "timeline_path": str(timeline_path),
            "timeline": timeline,
            "content_qc": content_qc,
        }

    @staticmethod
    def _portrait_composite_filter(fps: int, width: int = 1080, height: int = 1920) -> str:
        return (
            "[0:v]split=2[background][foreground];"
            f"[background]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},boxblur=24:12,eq=brightness=-0.22:saturation=0.78[background_blurred];"
            f"[foreground]scale={width}:{height}:force_original_aspect_ratio=decrease[foreground_fit];"
            f"[background_blurred][foreground_fit]overlay=(W-w)/2:(H-h)/2,"
            f"fps={fps},format=yuv420p[portrait]"
        )

    def build_short_from_long(self, long_built: Dict[str, Any], plan: Dict[str, Any], stem: str, slot_index: int) -> Dict[str, Any]:
        """Create a vertical Short from one intact 20–58 second scene in a rendered Long."""
        if not isinstance(plan.get("research_packet"), dict):
            raise RuntimeError("Short creation requires the evidence-backed Long source plan")
        long_video = str(long_built.get("video_path") or "")
        timeline = long_built.get("timeline") if isinstance(long_built.get("timeline"), list) else []
        rights_path = Path(str(long_built.get("rights_manifest_path") or ""))
        if not long_video or not Path(long_video).is_file() or not timeline or not rights_path.is_file():
            raise RuntimeError("Short source Long video, timeline, or rights manifest is missing")

        preferred_stages = {"turning_point", "payoff", "evidence", "consequences", "mechanism"}
        candidates = [item for item in timeline if isinstance(item, dict) and 20.0 <= float(item.get("duration_seconds") or 0) <= 58.0]
        candidates.sort(key=lambda item: (str(item.get("stage") or "") not in preferred_stages, float(item.get("start_seconds") or 0)))
        if not candidates:
            raise RuntimeError("No complete, cited Long scene fits the 20–58 second Short duration; no new Short script will be invented")
        chosen = candidates[(slot_index - 1) % len(candidates)]
        scene_no = str(chosen.get("scene_number") or "")
        original_scene = next((
            item for item in (plan.get("scenes") or [])
            if isinstance(item, dict) and str(item.get("scene_number") or "") == scene_no
        ), None)
        if original_scene is None:
            raise RuntimeError("Selected Long timeline scene is not present in the evidence-backed plan")
        short_scene = dict(original_scene)
        short_plan = dict(plan)
        short_plan["scenes"] = [short_scene]
        used_claims = {str(item) for item in (short_scene.get("claim_ids") or [])}
        short_plan["claims"] = [item for item in (plan.get("claims") or []) if isinstance(item, dict) and str(item.get("claim_id") or "") in used_claims]

        meta = self.studio.build_package(short_plan, format_type="short", slot_index=slot_index)
        final_mp4 = self.stage_dir / f"{stem}_short_{slot_index}.mp4"
        thumb_png = self.stage_dir / f"{stem}_short_{slot_index}.png"
        self.studio.render_thumbnail(meta["title"], thumb_png, format_type="short", badge_text="SHORT")
        thumbnail_qc = validate_thumbnail(thumb_png, format_type="short")
        if not thumbnail_qc.get("ok"):
            raise RuntimeError("Short thumbnail failed quality checks: " + "; ".join(thumbnail_qc.get("errors") or []))
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("FFmpeg is required to extract the Long scene for a Short")
        duration = float(chosen["duration_seconds"])
        start = float(chosen["start_seconds"])
        subprocess.run([
            ffmpeg, "-y", "-ss", f"{start:.3f}", "-i", long_video, "-t", f"{duration:.3f}",
            "-filter_complex", self._portrait_composite_filter(self.fps), "-map", "[portrait]", "-map", "0:a:0?",
            "-c:v", self.vcodec, "-preset", self.preset, "-crf", str(self.crf), "-c:a", self.acodec,
            "-movflags", "+faststart", str(final_mp4),
        ], check=True, capture_output=True, timeout=max(90, int(duration) + 45))
        if not final_mp4.exists() or final_mp4.stat().st_size <= 1024:
            raise RuntimeError("Long-derived Short extraction produced no usable MP4")

        short_subtitle = self.stage_dir / f"{stem}_short_{slot_index}.srt"
        long_voice_path = Path(str(long_built.get("voice_manifest_path") or ""))
        long_voice = json.loads(long_voice_path.read_text(encoding="utf-8")) if long_voice_path.is_file() else {}
        selected_voice = next((
            item for item in (long_voice.get("scenes") or [])
            if isinstance(item, dict) and str(item.get("scene_id") or "") == scene_no
        ), None)
        if not selected_voice:
            raise RuntimeError("Short source scene has no voice/script transcript record")
        short_voice_path = self.stage_dir / f"{stem}_short_{slot_index}_voice_manifest.json"
        short_voice_path.write_text(json.dumps({"schema_version": 1, "provider": long_voice.get("provider"), "scenes": [selected_voice]}, ensure_ascii=False, indent=2), encoding="utf-8")
        write_srt(short_plan, [duration], short_subtitle, scene_cues=[list(selected_voice.get("cues") or [])])
        # The Long scene already has burned-in captions. Keep the Short SRT as a
        # timed sidecar, but do not burn a second, overlapping caption layer.

        source_manifest = json.loads(rights_path.read_text(encoding="utf-8"))
        short_assets = [asset for asset in (source_manifest.get("assets") or []) if str(asset.get("scene_id") or "") == scene_no]
        short_rights = self.stage_dir / f"{stem}_short_{slot_index}_assets_manifest.json"
        short_rights.write_text(json.dumps({"schema_version": 1, "assets": short_assets}, ensure_ascii=False, indent=2), encoding="utf-8")
        short_research = self.stage_dir / f"{stem}_short_{slot_index}_research_packet.json"
        short_research.write_text(json.dumps(plan["research_packet"], ensure_ascii=False, indent=2), encoding="utf-8")
        qc = validate_video(str(final_mp4), profile="short", config=self.config)
        if not qc.get("ok"):
            raise RuntimeError("Long-derived Short failed technical QC: " + "; ".join(qc.get("errors") or []))
        content_qc = validate_content_package(
            short_plan, plan["research_packet"], str(short_rights), str(short_subtitle),
            expected_duration=_probe_seconds(str(final_mp4), duration), profile="short",
            thumbnail_path=str(thumb_png), voice_manifest=str(short_voice_path),
        )
        if not content_qc.get("ok"):
            raise RuntimeError("Long-derived Short package failed validation: " + "; ".join(content_qc.get("errors") or []))
        return {
            "format": "short", "slot": slot_index, "video_path": str(final_mp4),
            "thumbnail_path": str(thumb_png), "duration_seconds": round(duration, 1),
            "metadata": meta, "plan": short_plan, "subtitle_path": str(short_subtitle),
            "research_packet_path": str(short_research), "rights_manifest_path": str(short_rights),
            "voice_manifest_path": str(short_voice_path),
            "source_long_video": long_video, "source_scene_id": scene_no, "content_qc": content_qc,
            "excerpt_start_seconds": start, "excerpt_end_seconds": round(start + duration, 3),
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

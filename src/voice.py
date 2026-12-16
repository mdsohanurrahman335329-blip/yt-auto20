from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shutil
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class VoiceSegmentResult:
    text: str
    audio_path: Optional[str]
    duration_seconds: float
    engine_used: str
    voice_used: str
    cached: bool = False
    cues: List[Dict[str, Any]] = field(default_factory=list)


class VoiceEngine:
    """
    High-level, zero-crash, free English documentary narration engine.
    Supports multi-voice edge-tts failover, gTTS fallback, local offline fallback,
    text normalization, caching, and exact audio duration measurement.
    """

    DEFAULT_ENGLISH_VOICES: List[str] = [
        "en-US-GuyNeural",
        "en-US-ChristopherNeural",
        "en-US-AriaNeural",
        "en-GB-RyanNeural",
        "en-US-EricNeural",
    ]

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}
        render_cfg = cfg.get("render", {}) or {}
        voice_cfg = cfg.get("voice", {}) or {}
        docu_cfg = cfg.get("documentary", {}) or {}

        self.enabled: bool = bool(voice_cfg.get("enabled", render_cfg.get("enable_tts", True)))
        self.language: str = str(voice_cfg.get("language", "en")).strip() or "en"
        self.words_per_second: float = float(
            voice_cfg.get("words_per_second", docu_cfg.get("words_per_second", 2.35))
        )
        self.rate: str = str(voice_cfg.get("rate", "+0%")).strip()
        self.pitch: str = str(voice_cfg.get("pitch", "+0Hz")).strip()
        self.volume: str = str(voice_cfg.get("volume", "+0%")).strip()
        self.sample_rate: int = int(voice_cfg.get("sample_rate", 44100))

        preferred_voice = str(
            voice_cfg.get("voice") or render_cfg.get("tts_voice") or "en-US-GuyNeural"
        ).strip()
        extra_voices = voice_cfg.get("fallback_voices") or []

        ordered: List[str] = []
        for v in [preferred_voice, *extra_voices, *self.DEFAULT_ENGLISH_VOICES]:
            v_clean = str(v or "").strip()
            if v_clean and v_clean not in ordered:
                ordered.append(v_clean)
        self.voice_candidates: List[str] = ordered
        self._voice_cursor: int = 0

        work_dir = Path((cfg.get("project", {}) or {}).get("work_dir", "/tmp/docu_work"))
        self.audio_dir = work_dir / "build" / "audio"
        self.cache_dir = work_dir / "voice_cache"
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.cache_dir / "voice_index.json"
        self.cache_index: Dict[str, Any] = self._load_cache_index()

        self.stats: Dict[str, int] = {
            "edge_tts_ok": 0,
            "gtts_ok": 0,
            "pyttsx3_ok": 0,
            "silent_fallback": 0,
            "cache_hits": 0,
        }

    def _load_cache_index(self) -> Dict[str, Any]:
        if self.index_path.exists():
            try:
                return json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_cache_index(self) -> None:
        try:
            self.index_path.write_text(
                json.dumps(self.cache_index, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    @staticmethod
    def clean_narration_text(text: str) -> str:
        """Normalize narration text so TTS pronounces numbers, punctuation, and pacing cleanly."""
        if not text:
            return ""
        cleaned = str(text)
        # Remove markdown syntax & emojis/non-ASCII symbols that break natural English TTS
        cleaned = re.sub(r"[*_`#>-]{1,4}", " ", cleaned)
        cleaned = cleaned.replace("->", " leading to ").replace("→", " leading to ")
        cleaned = cleaned.replace("&", " and ")
        cleaned = re.sub(r"[^\x00-\x7F]+", " ", cleaned)
        cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def estimate_duration(self, text: str) -> float:
        words = len(re.findall(r"\b\w+\b", text or ""))
        if words <= 0:
            return 4.0
        return round(max(3.5, (words / max(1.5, self.words_per_second)) + 0.8), 2)

    def build_sentence_cues(self, text: str, total_duration: float) -> List[Dict[str, Any]]:
        """Split narration into sentence timing cues for captions and visual pacing."""
        cleaned = self.clean_narration_text(text)
        if not cleaned:
            return []
        parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        if not parts:
            parts = [cleaned]

        word_counts = [max(1, len(re.findall(r"\b\w+\b", p))) for p in parts]
        total_words = max(1, sum(word_counts))
        cursor = 0.0
        cues: List[Dict[str, Any]] = []

        for idx, (sent, wc) in enumerate(zip(parts, word_counts)):
            if idx == len(parts) - 1:
                dur = max(0.5, round(total_duration - cursor, 2))
            else:
                dur = max(0.8, round(total_duration * (wc / total_words), 2))
            start = round(cursor, 2)
            end = round(min(total_duration, start + dur), 2)
            cues.append(
                {
                    "index": idx + 1,
                    "text": sent,
                    "start_seconds": start,
                    "end_seconds": end,
                    "duration_seconds": round(max(0.2, end - start), 2),
                }
            )
            cursor = end

        return cues

    def measure_audio_duration(self, audio_path: Optional[Path]) -> Optional[float]:
        if not audio_path or not audio_path.exists() or audio_path.stat().st_size == 0:
            return None

        # 1. Try ffprobe first
        if shutil.which("ffprobe"):
            try:
                proc = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "quiet",
                        "-print_format",
                        "json",
                        "-show_format",
                        str(audio_path),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout:
                    data = json.loads(proc.stdout)
                    dur = data.get("format", {}).get("duration")
                    if dur is not None and float(dur) > 0:
                        return round(float(dur), 3)
            except Exception:
                pass

        # 2. Try standard wave module if WAV
        if audio_path.suffix.lower() == ".wav":
            try:
                with wave.open(str(audio_path), "rb") as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    if rate > 0 and frames > 0:
                        return round(frames / float(rate), 3)
            except Exception:
                pass

        return None

    def _normalize_to_wav(self, src_path: Path, dst_wav: Path) -> bool:
        if not src_path.exists() or src_path.stat().st_size < 128:
            return False
        if shutil.which("ffmpeg") is None:
            return False
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(src_path),
                    "-ar",
                    str(self.sample_rate),
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_s16le",
                    str(dst_wav),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            return proc.returncode == 0 and dst_wav.exists() and dst_wav.stat().st_size > 256
        except Exception:
            return False

    async def _run_edge_tts_once(self, text: str, voice: str, out_mp3: Path) -> bool:
        try:
            import edge_tts  # type: ignore

            communicate = edge_tts.Communicate(
                text=text,
                voice=voice,
                rate=self.rate,
                pitch=self.pitch,
                volume=self.volume,
            )
            await communicate.save(str(out_mp3))
            return out_mp3.exists() and out_mp3.stat().st_size > 256
        except Exception:
            return False

    def _try_edge_tts(self, text: str, dst_wav: Path) -> Optional[str]:
        if not self.voice_candidates:
            return None
        tmp_mp3 = self.audio_dir / f"tmp_edge_{dst_wav.stem}.mp3"

        total_v = len(self.voice_candidates)
        for offset in range(total_v):
            idx = (self._voice_cursor + offset) % total_v
            voice = self.voice_candidates[idx]
            ok = False
            try:
                loop = asyncio.new_event_loop()
                try:
                    ok = loop.run_until_complete(self._run_edge_tts_once(text, voice, tmp_mp3))
                finally:
                    loop.close()
            except Exception:
                ok = False

            if ok and self._normalize_to_wav(tmp_mp3, dst_wav):
                self._voice_cursor = (idx + 1) % total_v
                self.stats["edge_tts_ok"] += 1
                if tmp_mp3.exists():
                    try:
                        tmp_mp3.unlink()
                    except Exception:
                        pass
                return voice

        if tmp_mp3.exists():
            try:
                tmp_mp3.unlink()
            except Exception:
                pass
        return None

    def _try_gtts(self, text: str, dst_wav: Path) -> Optional[str]:
        tmp_mp3 = self.audio_dir / f"tmp_gtts_{dst_wav.stem}.mp3"
        try:
            from gtts import gTTS  # type: ignore

            tts = gTTS(text=text, lang=self.language or "en", slow=False)
            tts.save(str(tmp_mp3))
            if tmp_mp3.exists() and tmp_mp3.stat().st_size > 256 and self._normalize_to_wav(tmp_mp3, dst_wav):
                self.stats["gtts_ok"] += 1
                try:
                    tmp_mp3.unlink()
                except Exception:
                    pass
                return f"gtts:{self.language}"
        except Exception:
            pass

        if tmp_mp3.exists():
            try:
                tmp_mp3.unlink()
            except Exception:
                pass
        return None

    def _try_pyttsx3(self, text: str, dst_wav: Path) -> Optional[str]:
        try:
            import pyttsx3  # type: ignore

            engine = pyttsx3.init()
            engine.setProperty("rate", 155)
            engine.save_to_file(text, str(dst_wav))
            engine.runAndWait()
            if dst_wav.exists() and dst_wav.stat().st_size > 256:
                self.stats["pyttsx3_ok"] += 1
                return "pyttsx3:local"
        except Exception:
            pass
        return None

    def synthesize(
        self,
        text: str,
        stem_name: str = "narration",
        min_duration: Optional[float] = None,
    ) -> VoiceSegmentResult:
        """
        Generate high-quality English narration audio and return exact duration + sentence cues.
        Never raises an exception.
        """
        cleaned = self.clean_narration_text(text)
        fallback_dur = self.estimate_duration(cleaned)
        if min_duration is not None and min_duration > 0:
            fallback_dur = round(max(fallback_dur, float(min_duration)), 2)

        if not self.enabled or not cleaned:
            self.stats["silent_fallback"] += 1
            return VoiceSegmentResult(
                text=cleaned,
                audio_path=None,
                duration_seconds=fallback_dur,
                engine_used="none",
                voice_used="none",
                cached=False,
                cues=self.build_sentence_cues(cleaned, fallback_dur),
            )

        cache_key = hashlib.sha256(
            f"{cleaned}|{self.rate}|{self.pitch}|{self.sample_rate}|{','.join(self.voice_candidates[:2])}".encode("utf-8")
        ).hexdigest()[:16]
        cached_meta = self.cache_index.get(cache_key)
        if cached_meta:
            c_path = Path(cached_meta.get("audio_path", ""))
            if c_path.exists() and c_path.stat().st_size > 256:
                dur = self.measure_audio_duration(c_path) or float(cached_meta.get("duration_seconds") or fallback_dur)
                if min_duration is not None and min_duration > dur:
                    dur = round(float(min_duration), 2)
                self.stats["cache_hits"] += 1
                return VoiceSegmentResult(
                    text=cleaned,
                    audio_path=str(c_path),
                    duration_seconds=dur,
                    engine_used=str(cached_meta.get("engine_used") or "cached"),
                    voice_used=str(cached_meta.get("voice_used") or "cached"),
                    cached=True,
                    cues=self.build_sentence_cues(cleaned, dur),
                )

        out_wav = self.audio_dir / f"{stem_name}_{cache_key}.wav"

        voice_used = self._try_edge_tts(cleaned, out_wav)
        engine_used = "edge_tts"

        if not voice_used:
            voice_used = self._try_gtts(cleaned, out_wav)
            engine_used = "gtts"

        if not voice_used:
            voice_used = self._try_pyttsx3(cleaned, out_wav)
            engine_used = "pyttsx3"

        if voice_used and out_wav.exists():
            measured = self.measure_audio_duration(out_wav) or fallback_dur
            final_dur = round(max(measured, float(min_duration or 0.0)), 2)
            self.cache_index[cache_key] = {
                "audio_path": str(out_wav),
                "duration_seconds": final_dur,
                "engine_used": engine_used,
                "voice_used": voice_used,
            }
            self._save_cache_index()
            return VoiceSegmentResult(
                text=cleaned,
                audio_path=str(out_wav),
                duration_seconds=final_dur,
                engine_used=engine_used,
                voice_used=voice_used,
                cached=False,
                cues=self.build_sentence_cues(cleaned, final_dur),
            )

        self.stats["silent_fallback"] += 1
        return VoiceSegmentResult(
            text=cleaned,
            audio_path=None,
            duration_seconds=fallback_dur,
            engine_used="silent_fallback",
            voice_used="none",
            cached=False,
            cues=self.build_sentence_cues(cleaned, fallback_dur),
        )

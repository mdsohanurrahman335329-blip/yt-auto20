from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# A-to-Z topic/scene soundscape profiles (SFX texture + harmonic ambient bed)
SOUND_PROFILES: List[Dict[str, Any]] = [
    {
        "name": "nature_forest",
        "keywords": (
            "forest", "jungle", "tree", "woods", "wildlife", "animal", "bird", "leaf", "leaves",
            "rainforest", "valley", "mountain", "meadow", "wind", "breeze", "nature", "trail",
        ),
        "f1": 110.0,
        "f2": 164.81,
        "pulse_hz": 0.16,
        "noise_color": "pink",
        "noise_lp": 950,
        "noise_hp": 180,
        "noise_vol": 0.032,
        "pad_vol": 0.022,
    },
    {
        "name": "water_marine",
        "keywords": (
            "ocean", "sea", "water", "wave", "tide", "river", "lake", "reef", "island", "coast",
            "shore", "underwater", "deep", "current", "ship", "vessel", "harbor", "port", "marine",
        ),
        "f1": 98.0,
        "f2": 146.83,
        "pulse_hz": 0.14,
        "noise_color": "pink",
        "noise_lp": 460,
        "noise_hp": 60,
        "noise_vol": 0.045,
        "pad_vol": 0.022,
    },
    {
        "name": "urban_bustle",
        "keywords": (
            "city", "urban", "street", "road", "traffic", "crowd", "market", "metropolis",
            "subway", "train", "station", "building", "skyline", "downtown", "commute", "factory",
        ),
        "f1": 87.31,
        "f2": 130.81,
        "pulse_hz": 0.28,
        "noise_color": "brown",
        "noise_lp": 680,
        "noise_hp": 90,
        "noise_vol": 0.038,
        "pad_vol": 0.020,
    },
    {
        "name": "space_cosmos",
        "keywords": (
            "space", "cosmos", "galaxy", "star", "planet", "orbit", "satellite", "universe",
            "asteroid", "nebula", "lunar", "moon", "mars", "solar", "gravity", "lightyear", "void",
        ),
        "f1": 73.42,
        "f2": 146.83,
        "pulse_hz": 0.10,
        "noise_color": "white",
        "noise_lp": 2600,
        "noise_hp": 900,
        "noise_vol": 0.015,
        "pad_vol": 0.028,
    },
    {
        "name": "tension_crisis",
        "keywords": (
            "danger", "threat", "crisis", "warning", "collapse", "disaster", "war", "conflict",
            "attack", "emergency", "risk", "fatal", "extreme", "storm", "earthquake", "fire", "panic",
        ),
        "f1": 65.41,
        "f2": 92.50,
        "pulse_hz": 0.42,
        "noise_color": "brown",
        "noise_lp": 320,
        "noise_hp": 45,
        "noise_vol": 0.042,
        "pad_vol": 0.026,
    },
    {
        "name": "mystery_secret",
        "keywords": (
            "mystery", "secret", "hidden", "unknown", "clue", "enigma", "unsolved", "shadow",
            "phenomenon", "strange", "weird", "bizarre", "anomaly", "twist", "reveal", "truth",
        ),
        "f1": 69.30,
        "f2": 103.83,
        "pulse_hz": 0.22,
        "noise_color": "brown",
        "noise_lp": 280,
        "noise_hp": 40,
        "noise_vol": 0.030,
        "pad_vol": 0.024,
    },
    {
        "name": "science_tech",
        "keywords": (
            "science", "technology", "data", "algorithm", "computer", "chip", "ai", "quantum",
            "experiment", "lab", "laboratory", "engineering", "energy", "signal", "network", "system",
        ),
        "f1": 123.47,
        "f2": 185.00,
        "pulse_hz": 0.30,
        "noise_color": "white",
        "noise_lp": 3400,
        "noise_hp": 1100,
        "noise_vol": 0.014,
        "pad_vol": 0.020,
    },
    {
        "name": "history_ancient",
        "keywords": (
            "history", "ancient", "empire", "civilization", "ruins", "temple", "king", "dynasty",
            "century", "artifact", "archaeology", "monument", "era", "past", "legend", "myth",
        ),
        "f1": 82.41,
        "f2": 123.47,
        "pulse_hz": 0.15,
        "noise_color": "pink",
        "noise_lp": 520,
        "noise_hp": 70,
        "noise_vol": 0.025,
        "pad_vol": 0.024,
    },
    {
        "name": "emotional_human",
        "keywords": (
            "human", "life", "story", "emotion", "hope", "loss", "memory", "family", "mind",
            "choice", "journey", "struggle", "survival", "purpose", "heart", "change", "future",
        ),
        "f1": 110.00,
        "f2": 164.81,
        "pulse_hz": 0.12,
        "noise_color": "pink",
        "noise_lp": 600,
        "noise_hp": 120,
        "noise_vol": 0.014,
        "pad_vol": 0.025,
    },
]


@dataclass
class VoiceSegmentResult:
    text: str
    audio_path: Optional[str]
    duration_seconds: float
    engine_used: str
    voice_used: str
    cached: bool = False
    cues: List[Dict[str, Any]] = field(default_factory=list)
    sound_profile: str = "calm_docu"


class VoiceEngine:
    """
    High-level, zero-crash, free English documentary narration + dynamic soundscape engine.
    Supports multi-voice edge-tts failover, gTTS fallback, local offline fallback,
    A-to-Z topic-matched SFX/music bed with voice ducking, caching, and exact duration measurement.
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
        render_cfg = cfg.get("render") if isinstance(cfg.get("render"), dict) else {}
        voice_cfg = cfg.get("voice") if isinstance(cfg.get("voice"), dict) else {}
        docu_cfg = cfg.get("documentary") if isinstance(cfg.get("documentary"), dict) else {}
        proj_cfg = cfg.get("project") if isinstance(cfg.get("project"), dict) else {}

        self.enabled: bool = bool(voice_cfg.get("enabled", render_cfg.get("enable_tts", True)))
        self.enable_soundscape: bool = bool(voice_cfg.get("enable_soundscape", True))
        self.language: str = str(voice_cfg.get("language", "en")).strip() or "en"
        self.words_per_second: float = float(
            voice_cfg.get("words_per_second", docu_cfg.get("words_per_second", 2.35))
        )
        self.rate: str = str(voice_cfg.get("rate", "+4%")).strip()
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

        work_dir = Path(str(proj_cfg.get("work_dir") or "/tmp/docu_work"))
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
            "soundscape_mixed": 0,
            "silent_fallback": 0,
            "cache_hits": 0,
        }

    def _load_cache_index(self) -> Dict[str, Any]:
        if self.index_path.exists():
            try:
                data = json.loads(self.index_path.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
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
        """Normalize narration text so TTS pronounces numbers, units, and pacing cleanly."""
        if not text:
            return ""
        cleaned = str(text)
        cleaned = re.sub(r"[*_`#>-]{1,4}", " ", cleaned)
        cleaned = cleaned.replace("->", " leading to ").replace("→", " leading to ")
        cleaned = cleaned.replace("&", " and ")
        cleaned = re.sub(r"[^\x00-\x7F]+", " ", cleaned)
        cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @staticmethod
    def select_sound_profile(text: str, stage: Optional[str] = None) -> Dict[str, Any]:
        """Dynamically selects an A-to-Z SFX + harmonic music bed profile from topic/scene words."""
        blob = f"{stage or ''} {text or ''}".lower()
        tokens = set(re.findall(r"[a-z0-9']+", blob))

        best_profile: Optional[Dict[str, Any]] = None
        best_score = 0

        for prof in SOUND_PROFILES:
            score = 0
            for kw in prof["keywords"]:
                kw_clean = kw.strip()
                if " " in kw_clean:
                    if kw_clean in blob:
                        score += 2
                elif kw_clean in tokens:
                    score += 1
            if score > best_score:
                best_score = score
                best_profile = prof

        if best_profile is not None and best_score > 0:
            return best_profile

        digest = hashlib.md5(blob.encode("utf-8")).hexdigest()
        idx = int(digest[:4], 16) % len(SOUND_PROFILES)
        return SOUND_PROFILES[idx]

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
                    timeout=15,
                )
                if proc.returncode == 0 and proc.stdout:
                    data = json.loads(proc.stdout)
                    dur = data.get("format", {}).get("duration")
                    if dur is not None and float(dur) > 0:
                        return round(float(dur), 3)
            except Exception:
                pass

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
                timeout=30,
            )
            return proc.returncode == 0 and dst_wav.exists() and dst_wav.stat().st_size > 256
        except Exception:
            return False

    def _mix_soundscape_wav(self, voice_wav: Path, out_wav: Path, prof: Dict[str, Any]) -> bool:
        """Mixes topic-matched SFX texture + harmonic ambient pad under narration with voice ducking."""
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg or not voice_wav.exists() or voice_wav.stat().st_size < 256:
            return False

        dur = max(4.0, min(180.0, self.measure_audio_duration(voice_wav) or 8.0))
        f1 = float(prof.get("f1") or 110.0)
        f2 = float(prof.get("f2") or 164.81)
        pulse_hz = float(prof.get("pulse_hz") or 0.18)
        n_color = str(prof.get("noise_color") or "pink")
        n_lp = int(prof.get("noise_lp") or 600)
        n_hp = int(prof.get("noise_hp") or 80)
        n_vol = float(prof.get("noise_vol") or 0.025)
        p_vol = float(prof.get("pad_vol") or 0.022)
        fade_out_st = max(0.0, dur - 1.0)

        bed_filter = (
            f"anoisesrc=color={n_color}:duration={dur}:sample_rate={self.sample_rate},"
            f"highpass=f={n_hp},lowpass=f={n_lp},tremolo=f={pulse_hz}:d=0.55,volume={n_vol}[sfx];"
            f"sine=frequency={f1}:duration={dur}:sample_rate={self.sample_rate},volume={p_vol}[h1];"
            f"sine=frequency={f2}:duration={dur}:sample_rate={self.sample_rate},tremolo=f={pulse_hz}:d=0.35,volume={p_vol * 0.8}[h2];"
            f"[sfx][h1][h2]amix=inputs=3:duration=first,afade=t=in:st=0:d=0.7,afade=t=out:st={fade_out_st}:d=1.0[bed]"
        )

        filter_complex = (
            f"{bed_filter};"
            f"[0:a]volume=1.05[voice];"
            f"[bed][voice]sidechaincompress=threshold=0.03:ratio=4:attack=30:release=250:level_sc=0.85[ducked_bed];"
            f"[voice][ducked_bed]amix=inputs=2:duration=first:weights=1.0 0.85[outa]"
        )

        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(voice_wav),
            "-filter_complex",
            filter_complex,
            "-map",
            "[outa]",
            "-ar",
            str(self.sample_rate),
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
                timeout=60,
            )
            if proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 256:
                self.stats["soundscape_mixed"] += 1
                return True
        except Exception:
            pass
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
            await asyncio.wait_for(communicate.save(str(out_mp3)), timeout=25.0)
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

    def _resolve_cached_file(self, cached_meta: Dict[str, Any]) -> Optional[Path]:
        raw_p = str(cached_meta.get("audio_path") or "").strip()
        if raw_p:
            p = Path(raw_p)
            if p.exists() and p.stat().st_size > 256:
                return p
            alt = self.audio_dir / p.name
            if alt.exists() and alt.stat().st_size > 256:
                return alt
            alt_cache = self.cache_dir / p.name
            if alt_cache.exists() and alt_cache.stat().st_size > 256:
                return alt_cache
        return None

    def synthesize(
        self,
        text: str,
        stem_name: str = "narration",
        min_duration: Optional[float] = None,
        stage: Optional[str] = None,
    ) -> VoiceSegmentResult:
        """
        Generate high-quality English narration + A-to-Z dynamic soundscape audio
        and return exact duration + sentence cues. Never raises an exception.
        """
        cleaned = self.clean_narration_text(text)
        fallback_dur = self.estimate_duration(cleaned)
        if min_duration is not None and min_duration > 0:
            fallback_dur = round(max(fallback_dur, float(min_duration)), 2)

        prof = self.select_sound_profile(cleaned, stage=stage)
        profile_name = str(prof.get("name") or "calm_docu")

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
                sound_profile=profile_name,
            )

        raw_stem_path = Path(stem_name)
        explicit_out_path: Optional[Path] = None
        if "/" in stem_name or "\\" in stem_name or raw_stem_path.suffix.lower() in (".wav", ".mp3", ".m4a", ".aac"):
            explicit_out_path = raw_stem_path
            safe_stem = raw_stem_path.stem
        else:
            safe_stem = stem_name or "narration"

        cache_key = hashlib.sha256(
            f"{cleaned}|{self.rate}|{self.pitch}|{self.sample_rate}|{self.enable_soundscape}|{profile_name}|{','.join(self.voice_candidates[:2])}".encode(
                "utf-8"
            )
        ).hexdigest()[:16]

        cached_meta = self.cache_index.get(cache_key)
        if isinstance(cached_meta, dict):
            c_path = self._resolve_cached_file(cached_meta)
            if c_path is not None:
                dur = self.measure_audio_duration(c_path) or float(cached_meta.get("duration_seconds") or fallback_dur)
                if min_duration is not None and min_duration > dur:
                    dur = round(float(min_duration), 2)
                self.stats["cache_hits"] += 1
                final_cached_path = str(c_path)
                if explicit_out_path is not None:
                    explicit_out_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(c_path, explicit_out_path)
                    final_cached_path = str(explicit_out_path)
                return VoiceSegmentResult(
                    text=cleaned,
                    audio_path=final_cached_path,
                    duration_seconds=dur,
                    engine_used=str(cached_meta.get("engine_used") or "cached"),
                    voice_used=str(cached_meta.get("voice_used") or "cached"),
                    cached=True,
                    cues=self.build_sentence_cues(cleaned, dur),
                    sound_profile=str(cached_meta.get("sound_profile") or profile_name),
                )

        dry_wav = self.audio_dir / f"{safe_stem}_{cache_key}_dry.wav"
        out_wav = self.audio_dir / f"{safe_stem}_{cache_key}.wav"

        voice_used = self._try_edge_tts(cleaned, dry_wav)
        engine_used = "edge_tts"

        if not voice_used:
            voice_used = self._try_gtts(cleaned, dry_wav)
            engine_used = "gtts"

        if not voice_used:
            voice_used = self._try_pyttsx3(cleaned, dry_wav)
            engine_used = "pyttsx3"

        if voice_used and dry_wav.exists():
            if self.enable_soundscape and self._mix_soundscape_wav(dry_wav, out_wav, prof):
                try:
                    dry_wav.unlink(missing_ok=True)
                except Exception:
                    pass
            else:
                shutil.move(str(dry_wav), str(out_wav))

            measured = self.measure_audio_duration(out_wav) or fallback_dur
            final_dur = round(max(measured, float(min_duration or 0.0)), 2)
            self.cache_index[cache_key] = {
                "audio_path": str(out_wav),
                "duration_seconds": final_dur,
                "engine_used": engine_used,
                "voice_used": voice_used,
                "sound_profile": profile_name,
            }
            self._save_cache_index()

            returned_path = str(out_wav)
            if explicit_out_path is not None:
                explicit_out_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out_wav, explicit_out_path)
                returned_path = str(explicit_out_path)

            return VoiceSegmentResult(
                text=cleaned,
                audio_path=returned_path,
                duration_seconds=final_dur,
                engine_used=engine_used,
                voice_used=voice_used,
                cached=False,
                cues=self.build_sentence_cues(cleaned, final_dur),
                sound_profile=profile_name,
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
            sound_profile=profile_name,
        )

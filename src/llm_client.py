from __future__ import annotations

import json
import logging
import math
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

try:
    from src.key_system import DEFAULT_MODELS as LIVE_DEFAULT_MODELS
    from src.key_system import KeyManager, KeySlot
except ImportError:
    from src.key_manager import KeyManager, KeySlot

    LIVE_DEFAULT_MODELS = {
        "gemini": ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"],
        "groq": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"],
        "openrouter": ["openrouter/free", "meta-llama/llama-3.3-70b-instruct:free"],
    }

logger = logging.getLogger(__name__)


class LLMClient:
    """
    Multi-provider LLM client using KeySystem for round-robin rotation,
    live discovered models, quota-conscious attempt limits, automatic failover,
    and long-form (8-12 min) narration-to-visual timing alignment.
    """

    DEFAULT_MODELS: Dict[str, str] = {
        "gemini": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        "groq": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        "openrouter": os.getenv("OPENROUTER_MODEL", "openrouter/free"),
    }

    def __init__(
        self,
        config: Dict[str, Any],
        key_manager: Optional[KeyManager] = None,
        max_attempts_per_call: int = 8,
    ) -> None:
        self.config = config
        self.key_manager = key_manager or KeyManager(config)
        render_cfg = config.get("render", {})
        self.timeout_sec: int = int(render_cfg.get("timeout_seconds", 60))
        self.hook_cfg: Dict[str, Any] = config.get("hook_rules", {})
        self.visual_cfg: Dict[str, Any] = config.get("visual_style", {})
        self.max_attempts_per_call: int = max(1, int(max_attempts_per_call))

        # Target 8-12 minutes (480s - 720s); default 600s (10 minutes)
        docu_cfg = config.get("documentary", {}) or render_cfg
        self.min_duration_sec: int = int(docu_cfg.get("min_duration_seconds", 480))
        self.max_duration_sec: int = int(docu_cfg.get("max_duration_seconds", 720))
        self.target_duration_sec: int = int(
            docu_cfg.get(
                "target_duration_seconds",
                max(self.min_duration_sec, min(self.max_duration_sec, 600)),
            )
        )
        # ~140 words/min ≈ 2.33 words/sec for clear documentary narration
        self.words_per_second: float = float(docu_cfg.get("words_per_second", 2.35))

    def _resolve_model(self, provider: str, override_model: Optional[str] = None) -> str:
        if override_model:
            return override_model
        prov = provider.lower().strip()

        discovered_map = getattr(self.key_manager, "models_by_provider", None) or {}
        discovered_list = discovered_map.get(prov) or []
        if discovered_list:
            return str(discovered_list[0])

        p_cfg = self.config.get("llm_providers", {}).get("providers", {}).get(prov, {})
        if p_cfg.get("model"):
            return str(p_cfg["model"])

        if self.DEFAULT_MODELS.get(prov):
            return str(self.DEFAULT_MODELS[prov])
        fb_list = LIVE_DEFAULT_MODELS.get(prov) or []
        return str(fb_list[0]) if fb_list else "default"

    def _post_json(
        self, url: str, payload: Dict[str, Any], headers: Dict[str, str]
    ) -> Dict[str, Any]:
        req_headers = {
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/json",
        }
        req_headers.update(headers)
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)

    def _call_gemini(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.45, "maxOutputTokens": 8192},
        }
        data = self._post_json(url, payload, headers={})
        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Empty Gemini response candidates (model={model})")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        if not text:
            raise RuntimeError(f"Empty Gemini text output (model={model})")
        return text

    def _call_openai_compatible(
        self,
        base_url: str,
        model: str,
        api_key: str,
        system_prompt: str,
        user_prompt: str,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> str:
        headers = {"Authorization": f"Bearer {api_key}"}
        if extra_headers:
            headers.update(extra_headers)
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.45,
            "max_tokens": 8192,
        }
        data = self._post_json(base_url, payload, headers=headers)
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"Empty chat completion choices (model={model})")
        msg = choices[0].get("message", {})
        content = (msg.get("content") or "").strip()
        if not content:
            raise RuntimeError(f"Empty chat completion content (model={model})")
        return content

    def _call_with_secret(
        self,
        provider: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        prov = provider.lower().strip()
        p_cfg = self.config.get("llm_providers", {}).get("providers", {}).get(prov, {})
        resolved_model = model or self._resolve_model(prov)

        if prov == "gemini":
            return self._call_gemini(
                api_key=api_key,
                model=resolved_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        if prov == "groq":
            return self._call_openai_compatible(
                base_url="https://api.groq.com/openai/v1/chat/completions",
                model=resolved_model,
                api_key=api_key,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        if prov == "openrouter":
            return self._call_openai_compatible(
                base_url="https://openrouter.ai/api/v1/chat/completions",
                model=resolved_model,
                api_key=api_key,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                extra_headers={"HTTP-Referer": "https://github.com/yt-auto20"},
            )

        base_url = str(p_cfg.get("base_url") or "").strip()
        if not base_url or not resolved_model:
            raise RuntimeError(f"Provider '{prov}' missing base_url or model in config.yaml")
        return self._call_openai_compatible(
            base_url=base_url,
            model=resolved_model,
            api_key=api_key,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

    def _call_slot(self, slot: KeySlot, system_prompt: str, user_prompt: str) -> str:
        model = self._resolve_model(slot.provider)
        return self._call_with_secret(
            provider=slot.provider,
            api_key=slot.secret,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

    def _build_candidates(self, preferred_providers: Optional[List[str]] = None) -> List[KeySlot]:
        all_candidates = self.key_manager.iter_candidate_keys(preferred_providers)
        selected: List[KeySlot] = []
        per_provider_count: Dict[str, int] = {}

        for slot in all_candidates:
            prov = slot.provider.lower().strip()
            cnt = per_provider_count.get(prov, 0)
            if cnt < 2:
                selected.append(slot)
                per_provider_count[prov] = cnt + 1
            if len(selected) >= self.max_attempts_per_call:
                break

        if len(selected) < self.max_attempts_per_call:
            used_ids = {id(s) for s in selected}
            for slot in all_candidates:
                if id(slot) not in used_ids:
                    selected.append(slot)
                if len(selected) >= self.max_attempts_per_call:
                    break

        return selected

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        preferred_providers: Optional[List[str]] = None,
    ) -> str:
        candidates = self._build_candidates(preferred_providers)
        last_error: Optional[Exception] = None

        for slot in candidates:
            try:
                result = self._call_slot(slot, system_prompt, user_prompt)
                self.key_manager.mark_success(slot)
                return result
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:180]
                except Exception:
                    pass
                err_msg = f"HTTP {exc.code} {exc.reason}: {detail}".strip()
                wrapped = RuntimeError(err_msg)
                last_error = wrapped
                is_quota_or_auth = exc.code in (401, 402, 403, 429)
                self.key_manager.mark_failure(
                    slot,
                    is_quota_or_auth=is_quota_or_auth,
                    error=err_msg,
                )
            except Exception as exc:
                last_error = exc
                msg = str(exc).lower()
                is_quota_or_auth = any(
                    tok in msg for tok in ("429", "quota", "rate limit", "resource_exhausted", "401", "403")
                )
                self.key_manager.mark_failure(
                    slot,
                    is_quota_or_auth=is_quota_or_auth,
                    error=str(exc),
                )

        raise RuntimeError(f"All configured LLM keys failed. Last error: {last_error}")

    @staticmethod
    def _extract_json_object(raw_text: str) -> Dict[str, Any]:
        cleaned = raw_text.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
        if fenced:
            cleaned = fenced.group(1)
        else:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                cleaned = cleaned[start : end + 1]
        return json.loads(cleaned)

    @staticmethod
    def _count_words(text: str) -> int:
        return len([w for w in re.findall(r"\b\w+\b", text or "")])

    def _infer_motion_style(self, scene_type: str) -> str:
        st = (scene_type or "").lower().strip()
        if st in ("board_sketch", "math_visual", "live_route_map"):
            return "2d_graphic"
        if st in ("parallax_25d",):
            return "25d_parallax"
        if st in ("render_3d",):
            return "3d_render"
        return "stock_footage"

    def _infer_camera_motion(self, motion_style: str, idx: int) -> str:
        if motion_style == "3d_render":
            return ["orbit_3d", "dolly_in", "pan_right"][idx % 3]
        if motion_style == "25d_parallax":
            return ["parallax_depth", "ken_burns_in", "parallax_pan"][idx % 3]
        if motion_style == "2d_graphic":
            return ["diagram_reveal", "focus_pan", "zoom_callout"][idx % 3]
        return ["smooth_pan", "slow_zoom", "glide_right"][idx % 3]

    def _normalize_and_sync_plan(self, topic: str, plan: Dict[str, Any], scene_types: List[str]) -> Dict[str, Any]:
        """
        Ensures every scene has voice-synced duration, motion/2D-2.5D-3D metadata,
        and total video duration lands squarely inside [min_duration_sec, max_duration_sec] (8-12 min).
        """
        title = str(plan.get("title") or topic.strip() or "Visual Documentary").strip()
        hook_raw = plan.get("hook") if isinstance(plan.get("hook"), dict) else {}
        max_hook_words = int(self.hook_cfg.get("max_on_screen_words", 5))
        hook_board_words = (str(hook_raw.get("board_text") or "KEY MECHANISM")).strip().split()
        hook = {
            "type": str(hook_raw.get("type") or "visual_hook"),
            "narration": str(hook_raw.get("narration") or f"Watch what happens when {topic} hits its limit.").strip(),
            "board_text": " ".join(hook_board_words[:max_hook_words]) or "KEY INSIGHT",
            "duration_seconds": float(self.hook_cfg.get("duration_seconds", 5.0)),
        }

        raw_scenes = plan.get("scenes") if isinstance(plan.get("scenes"), list) else []
        normalized_scenes: List[Dict[str, Any]] = []

        for idx, sc in enumerate(raw_scenes):
            if not isinstance(sc, dict):
                continue
            narration = str(sc.get("narration") or "").strip()
            if not narration:
                narration = f"Examining stage {idx + 1} of {title} and how it shifts the overall outcome."

            words = max(1, self._count_words(narration))
            # Voice-driven duration with breathing room for visual transitions
            voice_dur = words / max(1.5, self.words_per_second)
            raw_dur = sc.get("duration_seconds")
            try:
                given_dur = float(raw_dur) if raw_dur is not None else 0.0
            except Exception:
                given_dur = 0.0

            base_dur = max(voice_dur + 1.5, given_dur, 18.0)
            base_dur = min(base_dur, 45.0)

            stype = str(sc.get("scene_type") or scene_types[idx % len(scene_types)]).strip()
            if stype not in scene_types:
                stype = scene_types[idx % len(scene_types)]

            motion_style = str(sc.get("motion_style") or self._infer_motion_style(stype)).strip()
            camera_motion = str(sc.get("camera_motion") or self._infer_camera_motion(motion_style, idx)).strip()
            footage_query = str(sc.get("footage_query") or f"{title} {stype.replace('_', ' ')}").strip()
            media_type = str(sc.get("media_type") or ("image" if motion_style in ("2d_graphic", "25d_parallax") else "video")).strip()

            board_lines = sc.get("board_lines")
            if not isinstance(board_lines, list) or not board_lines:
                board_lines = [f"Step {idx + 1}", title[:32]]

            math_points = sc.get("math_points")
            if not isinstance(math_points, list):
                math_points = []

            map_waypoints = sc.get("map_waypoints")
            if not isinstance(map_waypoints, list):
                map_waypoints = []

            normalized_scenes.append(
                {
                    "scene_id": idx + 1,
                    "scene_type": stype,
                    "motion_style": motion_style,
                    "camera_motion": camera_motion,
                    "duration_seconds": round(base_dur, 2),
                    "narration": narration,
                    "word_count": words,
                    "board_lines": [str(x) for x in board_lines[:4]],
                    "math_points": math_points,
                    "map_waypoints": [str(x) for x in map_waypoints[:6]],
                    "footage_query": footage_query,
                    "media_type": media_type if media_type in ("video", "image") else "video",
                    "sync_mode": "voice_aligned",
                }
            )

        # Ensure enough scenes to reach at least min_duration_sec (8 min = 480s)
        fallback_pool = self._build_longform_fallback_scenes(topic, scene_types)
        fb_idx = 0
        while sum(float(s["duration_seconds"]) for s in normalized_scenes) < self.min_duration_sec and len(normalized_scenes) < 28:
            template = dict(fallback_pool[fb_idx % len(fallback_pool)])
            fb_idx += 1
            next_num = len(normalized_scenes) + 1
            template["scene_id"] = next_num
            if any(existing["narration"] == template["narration"] for existing in normalized_scenes):
                template["narration"] = (
                    f"{template['narration']} In phase {next_num}, real-world constraints amplify every earlier change."
                )
            w = max(1, self._count_words(template["narration"]))
            template["word_count"] = w
            template["duration_seconds"] = round(max(float(template["duration_seconds"]), w / self.words_per_second + 1.5), 2)
            normalized_scenes.append(template)

        # Scale durations proportionally if total exceeds max_duration_sec (12 min = 720s)
        total_dur = sum(float(s["duration_seconds"]) for s in normalized_scenes)
        if total_dur > self.max_duration_sec and total_dur > 0:
            scale = (self.target_duration_sec) / total_dur
            for s in normalized_scenes:
                min_voice_sec = max(10.0, (int(s["word_count"]) / max(1.8, self.words_per_second)) * 0.88)
                s["duration_seconds"] = round(max(min_voice_sec, float(s["duration_seconds"]) * scale), 2)

        # Compute exact start/end timeline cues for voice-to-footage sync
        cursor = float(hook["duration_seconds"])
        for idx, s in enumerate(normalized_scenes):
            dur = float(s["duration_seconds"])
            s["scene_id"] = idx + 1
            s["start_seconds"] = round(cursor, 2)
            s["end_seconds"] = round(cursor + dur, 2)
            cursor += dur

        plan["title"] = title
        plan["hook"] = hook
        plan["scenes"] = normalized_scenes
        plan["target_duration_seconds"] = self.target_duration_sec
        plan["estimated_total_seconds"] = round(cursor, 2)
        plan["estimated_minutes"] = round(cursor / 60.0, 2)
        return plan

    def _build_longform_fallback_scenes(self, topic: str, scene_types: List[str]) -> List[Dict[str, Any]]:
        clean_topic = topic.strip() or "Complex Systems"
        templates = [
            ("board_sketch", "2d_graphic", f"Start with the core mechanism of {clean_topic}. Every input creates a downstream reaction across connected stages.", f"{clean_topic} diagram flow"),
            ("math_visual", "2d_graphic", f"When we measure {clean_topic} step by step, small ratios compound faster than intuition predicts.", f"{clean_topic} growth chart graph"),
            ("parallax_25d", "25d_parallax", f"Layered environments show depth and scale as {clean_topic} moves from theory into physical reality.", f"{clean_topic} wide landscape depth"),
            ("render_3d", "3d_render", f"A three-dimensional view exposes hidden structure and spatial relationships inside {clean_topic} that flat views miss.", f"3d visualization {clean_topic}"),
            ("board_sketch", "2d_graphic", f"Now isolate the single tightest constraint in {clean_topic}. Where flow narrows, pressure builds immediately.", f"{clean_topic} bottleneck structure"),
            ("live_route_map", "2d_graphic", f"Tracing paths and transfer points reveals how {clean_topic} propagates across distance and time.", f"{clean_topic} network route map"),
            ("parallax_25d", "25d_parallax", f"Shifting perspective across foreground and background highlights what stays constant and what changes in {clean_topic}.", f"{clean_topic} motion scene"),
            ("render_3d", "3d_render", f"Rotating the model of {clean_topic} uncovers secondary effects that only appear under load.", f"3d simulation {clean_topic}"),
            ("math_visual", "2d_graphic", f"Comparing baseline performance against peak stress shows the exact threshold where {clean_topic} transforms.", f"{clean_topic} threshold curve"),
            ("board_sketch", "2d_graphic", f"Breaking {clean_topic} into clear building blocks makes complex behavior predictable and easy to test.", f"{clean_topic} architecture sketch"),
            ("parallax_25d", "25d_parallax", f"Real-world settings add friction, delay, and feedback loops to every stage of {clean_topic}.", f"{clean_topic} real world environment"),
            ("render_3d", "3d_render", f"Inspecting internal dynamics in {clean_topic} clarifies why surface symptoms often hide the root cause.", f"3d cutaway {clean_topic}"),
            ("math_visual", "2d_graphic", f"A side-by-side numerical comparison proves how minor adjustments in {clean_topic} reshape long-term outcomes.", f"{clean_topic} comparison data"),
            ("live_route_map", "2d_graphic", f"Following bottlenecks along the main corridor shows how delays ripple through {clean_topic}.", f"{clean_topic} flow corridor"),
            ("parallax_25d", "25d_parallax", f"Stepping back across time reveals the recurring pattern behind {clean_topic} across different scales.", f"{clean_topic} time scale visual"),
            ("render_3d", "3d_render", f"Putting all pieces of {clean_topic} together in space shows how structure governs speed and stability.", f"3d system model {clean_topic}"),
            ("board_sketch", "2d_graphic", f"Summarizing the essential rule of {clean_topic}: structure and timing determine the final result.", f"{clean_topic} key takeaway"),
            ("math_visual", "2d_graphic", f"Finally, looking at the full curve of {clean_topic} ties every observation back to clear numbers.", f"{clean_topic} final summary chart"),
        ]

        out: List[Dict[str, Any]] = []
        for idx, (stype, mstyle, narr, query) in enumerate(templates):
            chosen_type = stype if stype in scene_types else scene_types[idx % len(scene_types)]
            words = max(1, self._count_words(narr))
            dur = round(max(24.0, math.ceil(words / self.words_per_second + 3.0)), 2)
            out.append(
                {
                    "scene_id": idx + 1,
                    "scene_type": chosen_type,
                    "motion_style": mstyle,
                    "camera_motion": self._infer_camera_motion(mstyle, idx),
                    "duration_seconds": dur,
                    "narration": narr,
                    "word_count": words,
                    "board_lines": [f"Part {idx + 1}", clean_topic[:32]],
                    "math_points": [
                        {"label": "Phase A", "value": 30 + (idx * 3) % 50},
                        {"label": "Phase B", "value": 65 + (idx * 5) % 60},
                    ],
                    "map_waypoints": ["Origin", "Node", "Destination"] if "map" in chosen_type else [],
                    "footage_query": query,
                    "media_type": "image" if mstyle in ("2d_graphic", "25d_parallax") else "video",
                    "sync_mode": "voice_aligned",
                }
            )
        return out

    def generate_documentary_plan(self, topic: str) -> Dict[str, Any]:
        """
        Build an 8-12 minute teacher-style 'show, don't tell' documentary blueprint
        with voice-aligned scene durations and 2D / 2.5D / 3D / footage motion cues.
        """
        hook_dur = self.hook_cfg.get("duration_seconds", 5.0)
        max_words = self.hook_cfg.get("max_on_screen_words", 5)
        scene_types = self.visual_cfg.get(
            "scene_types",
            ["board_sketch", "math_visual", "live_route_map", "parallax_25d", "render_3d"],
        )
        target_min = round(self.target_duration_sec / 60.0, 1)

        system_prompt = (
            "You are a senior documentary director and visual educator following 'show, don't tell'. "
            "Never start with a channel intro or greeting. Create detailed, voice-synced scenes "
            "combining 2D motion graphics, 2.5D parallax depth, 3D visual concepts, and real footage. "
            "Output strictly valid JSON."
        )
        user_prompt = (
            f"Create an {target_min}-minute (target {self.target_duration_sec}s, strictly between "
            f"{self.min_duration_sec}s and {self.max_duration_sec}s) visual documentary plan for topic: '{topic}'.\n"
            f"Hook rules: first {hook_dur}s must have zero intro, fast visual shifts, "
            f"and at most {max_words} words on screen at once.\n"
            f"Produce 16 to 20 scenes so the narration naturally spans {self.min_duration_sec}-{self.max_duration_sec} seconds "
            f"(about 30-45 rich spoken words per scene at ~{self.words_per_second} words/sec).\n"
            f"Allowed scene_type values: {scene_types}.\n"
            "Allowed motion_style values: 2d_graphic, 25d_parallax, 3d_render, stock_footage.\n"
            "Return JSON with keys:\n"
            "{\n"
            '  "title": "string",\n'
            '  "hook": {"type": "string", "narration": "string", "board_text": "string"},\n'
            '  "scenes": [\n'
            "    {\n"
            '      "scene_id": 1,\n'
            '      "scene_type": "board_sketch",\n'
            '      "motion_style": "2d_graphic",\n'
            '      "camera_motion": "diagram_reveal",\n'
            '      "duration_seconds": 32,\n'
            '      "narration": "30-45 words of clear documentary narration synced to this visual",\n'
            '      "board_lines": ["line 1", "line 2"],\n'
            '      "math_points": [{"label": "A", "value": 100}],\n'
            '      "map_waypoints": ["Start", "End"],\n'
            '      "footage_query": "concise english search query",\n'
            '      "media_type": "video"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        try:
            raw = self.generate_text(system_prompt, user_prompt)
            plan = self._extract_json_object(raw)
            if isinstance(plan.get("scenes"), list) and plan["scenes"]:
                return self._normalize_and_sync_plan(topic, plan, scene_types)
        except Exception as exc:
            logger.warning("Falling back to long-form deterministic plan for '%s': %s", topic, exc)

        fallback_plan = {
            "title": topic.strip() or "Visual Documentary",
            "hook": {
                "type": "board_mystery",
                "narration": f"Look closely at what drives {topic} before the tipping point.",
                "board_text": "WHY IT MATTERS",
            },
            "scenes": self._build_longform_fallback_scenes(topic, scene_types),
        }
        return self._normalize_and_sync_plan(topic, fallback_plan, scene_types)

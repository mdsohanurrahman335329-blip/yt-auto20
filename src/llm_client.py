from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from src.key_manager import KeyManager, KeySlot

logger = logging.getLogger(__name__)


class LLMClient:
    """
    Multi-provider LLM client with round-robin key rotation and automatic failover
    across Gemini, Groq, OpenRouter, and any extra free OpenAI-compatible provider
    configured in config.yaml.
    """

    DEFAULT_MODELS: Dict[str, str] = {
        "gemini": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        "groq": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        "openrouter": os.getenv("OPENROUTER_MODEL", "openrouter/free"),
    }

    def __init__(self, config: Dict[str, Any], key_manager: Optional[KeyManager] = None) -> None:
        self.config = config
        self.key_manager = key_manager or KeyManager(config)
        self.timeout_sec: int = int(config.get("render", {}).get("timeout_seconds", 45))
        self.hook_cfg: Dict[str, Any] = config.get("hook_rules", {})
        self.visual_cfg: Dict[str, Any] = config.get("visual_style", {})

    def _post_json(
        self, url: str, payload: Dict[str, Any], headers: Dict[str, str]
    ) -> Dict[str, Any]:
        req_headers = {"Content-Type": "application/json"}
        req_headers.update(headers)
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)

    def _call_gemini(self, slot: KeySlot, system_prompt: str, user_prompt: str) -> str:
        model = self.DEFAULT_MODELS.get("gemini", "gemini-2.5-flash")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={slot.secret}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.4},
        }
        data = self._post_json(url, payload, headers={})
        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError("Empty Gemini response candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        if not text:
            raise RuntimeError("Empty Gemini text output")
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
            "temperature": 0.4,
        }
        data = self._post_json(base_url, payload, headers=headers)
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("Empty chat completion choices")
        msg = choices[0].get("message", {})
        content = (msg.get("content") or "").strip()
        if not content:
            raise RuntimeError("Empty chat completion content")
        return content

    def _call_slot(self, slot: KeySlot, system_prompt: str, user_prompt: str) -> str:
        prov = slot.provider.lower()
        p_cfg = self.config.get("llm_providers", {}).get("providers", {}).get(prov, {})
        model = str(p_cfg.get("model") or self.DEFAULT_MODELS.get(prov) or "")

        if prov == "gemini":
            return self._call_gemini(slot, system_prompt, user_prompt)
        if prov == "groq":
            return self._call_openai_compatible(
                base_url="https://api.groq.com/openai/v1/chat/completions",
                model=model or "llama-3.3-70b-versatile",
                api_key=slot.secret,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        if prov == "openrouter":
            return self._call_openai_compatible(
                base_url="https://openrouter.ai/api/v1/chat/completions",
                model=model or "openrouter/free",
                api_key=slot.secret,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                extra_headers={"HTTP-Referer": "https://github.com/yt-auto20"},
            )

        # Future free OpenAI-compatible provider configured via config.yaml
        base_url = str(p_cfg.get("base_url") or "").strip()
        if not base_url or not model:
            raise RuntimeError(f"Provider '{prov}' missing base_url or model in config.yaml")
        return self._call_openai_compatible(
            base_url=base_url,
            model=model,
            api_key=slot.secret,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        preferred_providers: Optional[List[str]] = None,
    ) -> str:
        """
        Try available keys in failover order. Automatically marks quota/auth or
        transient errors on a key and moves to the next key/provider.
        """
        candidates = self.key_manager.iter_candidate_keys(preferred_providers)
        last_error: Optional[Exception] = None

        for slot in candidates:
            try:
                result = self._call_slot(slot, system_prompt, user_prompt)
                self.key_manager.mark_success(slot)
                return result
            except urllib.error.HTTPError as exc:
                last_error = exc
                is_quota_or_auth = exc.code in (401, 402, 403, 429)
                self.key_manager.mark_failure(slot, is_quota_or_auth=is_quota_or_auth)
            except Exception as exc:
                last_error = exc
                msg = str(exc).lower()
                is_quota_or_auth = any(
                    tok in msg for tok in ("429", "quota", "rate limit", "resource_exhausted", "401", "403")
                )
                self.key_manager.mark_failure(slot, is_quota_or_auth=is_quota_or_auth)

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

    def generate_documentary_plan(self, topic: str) -> Dict[str, Any]:
        """
        Build a teacher-style 'show, don't tell' documentary blueprint with a
        strict zero-intro hook and visual scene types (board_sketch, math_visual,
        live_route_map, parallax_25d, render_3d).
        """
        hook_dur = self.hook_cfg.get("duration_seconds", 5.0)
        max_words = self.hook_cfg.get("max_on_screen_words", 5)
        scene_types = self.visual_cfg.get(
            "scene_types",
            ["board_sketch", "math_visual", "live_route_map", "parallax_25d", "render_3d"],
        )

        system_prompt = (
            "You are a documentary director and visual teacher following 'show, don't tell'. "
            "Never start with a channel intro or greeting. Output strictly valid JSON."
        )
        user_prompt = (
            f"Create a visual documentary plan for topic: '{topic}'.\n"
            f"Hook rules: first {hook_dur}s must have zero intro, fast visual shifts, "
            f"and at most {max_words} words on screen at once.\n"
            f"Allowed scene_type values: {scene_types}.\n"
            "Return JSON with keys:\n"
            "{\n"
            '  "title": "string",\n'
            '  "hook": {"type": "string", "narration": "string", "board_text": "string"},\n'
            '  "scenes": [\n'
            "    {\n"
            '      "scene_id": 1,\n'
            '      "scene_type": "board_sketch",\n'
            '      "duration_seconds": 8,\n'
            '      "narration": "string",\n'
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
                return plan
        except Exception as exc:
            logger.warning("Falling back to deterministic local plan for '%s': %s", topic, exc)

        # Safe fallback plan if all external LLMs are unreachable during a run
        return {
            "title": topic.strip() or "Visual Documentary",
            "hook": {
                "type": "board_mystery",
                "narration": f"Look closely at what drives {topic}.",
                "board_text": "WHY IT MATTERS",
            },
            "scenes": [
                {
                    "scene_id": 1,
                    "scene_type": "board_sketch",
                    "duration_seconds": 8,
                    "narration": f"First, let us map the core mechanism behind {topic}.",
                    "board_lines": [topic[:36], "Core Cause -> Effect"],
                    "math_points": [{"label": "Base", "value": 100}, {"label": "Shift", "value": 165}],
                    "map_waypoints": [],
                    "footage_query": topic,
                    "media_type": "video",
                },
                {
                    "scene_id": 2,
                    "scene_type": "math_visual",
                    "duration_seconds": 8,
                    "narration": "Numbers reveal the real scale faster than words alone.",
                    "board_lines": ["Scale & Ratio"],
                    "math_points": [{"label": "Before", "value": 40}, {"label": "After", "value": 120}],
                    "map_waypoints": [],
                    "footage_query": f"{topic} data chart",
                    "media_type": "image",
                },
            ],
        }

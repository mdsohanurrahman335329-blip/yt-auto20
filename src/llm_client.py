from __future__ import annotations

import json
import logging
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
    live discovered models, quota-conscious attempt limits, and automatic failover.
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
        self.timeout_sec: int = int(config.get("render", {}).get("timeout_seconds", 45))
        self.hook_cfg: Dict[str, Any] = config.get("hook_rules", {})
        self.visual_cfg: Dict[str, Any] = config.get("visual_style", {})
        self.max_attempts_per_call: int = max(1, int(max_attempts_per_call))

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
            "generationConfig": {"temperature": 0.4},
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
            "temperature": 0.4,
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
        """
        Pick up to 2 keys per enabled provider so a single provider with many keys
        doesn't consume the entire attempt budget before backup providers are tried.
        """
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
        """
        Try available keys in failover order with a strict attempt cap to save quota.
        Records specific error details on failed keys for Drive reporting.
        """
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

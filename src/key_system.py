from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_MODELS: Dict[str, List[str]] = {
    "gemini": [
        "gemini-2.5-flash",
        "gemini-flash-latest",
        "gemini-2.0-flash",
    ],
    "groq": [
        "llama-3.3-70b-versatile",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "llama-3.1-8b-instant",
    ],
    "openrouter": [
        "openrouter/free",
        "meta-llama/llama-3.3-70b-instruct:free",
        "google/gemma-3-27b-it:free",
    ],
}


def _is_transient_pipe_err(exc: BaseException) -> bool:
    if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, ConnectionError, TimeoutError)):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("broken pipe", "errno 32", "connection reset", "connection aborted", "timed out", "timeout"))


def mask_secret(key: str) -> str:
    """Return a safe masked preview of an API key (never exposes full key)."""
    if not key:
        return "***empty***"
    cleaned = key.strip()
    if len(cleaned) <= 6:
        return f"***{cleaned[-2:]}"
    return f"...{cleaned[-4:]}"


def parse_keys_from_env(env_var: str) -> List[str]:
    """Parse comma-, semicolon-, or newline-separated keys from an environment variable."""
    raw = os.getenv(env_var, "")
    if not raw.strip():
        return []
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n").replace(";", ",")
    keys: List[str] = []
    seen = set()
    for line in normalized.split("\n"):
        for token in line.split(","):
            cleaned = token.strip().strip('"').strip("'")
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                keys.append(cleaned)
    return keys


def _http_get_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 12) -> Optional[Dict[str, Any]]:
    req_headers = {"User-Agent": "yt-auto20-key-system/2.1"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return json.loads(body)
        except BaseException as exc:
            if _is_transient_pipe_err(exc) and attempt == 0:
                time.sleep(0.4)
                continue
            return None
    return None


def discover_live_models(
    provider: str,
    sample_api_key: Optional[str] = None,
    cache_path: Optional[Path] = None,
    ttl_seconds: int = 21600,
) -> List[str]:
    """
    Fetch active text/chat models online from provider endpoints with caching and safe fallback.
    Never raises on network/API failure.
    """
    provider = provider.lower().strip()
    fallback = list(DEFAULT_MODELS.get(provider, []))

    if cache_path and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict):
                entry = cached.get(provider)
                if isinstance(entry, dict) and (time.time() - float(entry.get("fetched_at", 0))) < ttl_seconds:
                    models = entry.get("models") or []
                    if models:
                        return models
        except Exception:
            pass

    discovered: List[str] = []

    try:
        if provider == "gemini" and sample_api_key:
            url = f"https://generativelanguage.googleapis.com/v1beta/models?key={sample_api_key}"
            data = _http_get_json(url)
            if data and isinstance(data.get("models"), list):
                stable_flash: List[str] = []
                other_flash: List[str] = []
                pro_models: List[str] = []
                for m in data["models"]:
                    methods = m.get("supportedGenerationMethods") or []
                    if "generateContent" not in methods:
                        continue
                    name = (m.get("name") or "").replace("models/", "").strip()
                    if not name or any(bad in name for bad in ["embedding", "aqa", "imagen", "veo", "tts", "image"]):
                        continue
                    is_exp = any(tag in name for tag in ["exp", "preview", "experimental"])
                    if "flash" in name:
                        if not is_exp:
                            stable_flash.append(name)
                        else:
                            other_flash.append(name)
                    elif "pro" in name and not is_exp:
                        pro_models.append(name)

                stable_flash.sort(reverse=True)
                pro_models.sort(reverse=True)
                other_flash.sort(reverse=True)
                discovered = stable_flash + other_flash + pro_models

        elif provider == "groq" and sample_api_key:
            url = "https://api.groq.com/openai/v1/models"
            data = _http_get_json(url, headers={"Authorization": f"Bearer {sample_api_key}"})
            if data and isinstance(data.get("data"), list):
                skip_tokens = [
                    "whisper",
                    "guard",
                    "distil-whisper",
                    "orpheus",
                    "playai",
                    "tts",
                    "audio",
                ]
                active_ids = [
                    (item.get("id") or "").strip()
                    for item in data["data"]
                    if (item.get("active", True) is not False)
                    and item.get("id")
                    and not any(tok in str(item.get("id")).lower() for tok in skip_tokens)
                ]
                preferred_order = [
                    "llama-3.3-70b-versatile",
                    "openai/gpt-oss-120b",
                    "openai/gpt-oss-20b",
                    "llama-3.1-8b-instant",
                    "qwen/qwen3.8-27b",
                    "gemma2-9b-it",
                    "mixtral-8x7b-32768",
                ]
                ordered = [m for m in preferred_order if m in active_ids]
                remaining = [m for m in active_ids if m not in ordered]
                discovered = ordered + remaining

        elif provider == "openrouter":
            url = "https://openrouter.ai/api/v1/models"
            headers = {"Authorization": f"Bearer {sample_api_key}"} if sample_api_key else {}
            data = _http_get_json(url, headers=headers)
            if data and isinstance(data.get("data"), list):
                free_models: List[str] = []
                for item in data["data"]:
                    model_id = (item.get("id") or "").strip()
                    pricing = item.get("pricing") or {}
                    prompt_price = str(pricing.get("prompt", "")).strip()
                    completion_price = str(pricing.get("completion", "")).strip()
                    is_free = model_id.endswith(":free") or (prompt_price == "0" and completion_price == "0")
                    if model_id and is_free:
                        free_models.append(model_id)
                if free_models:
                    discovered = ["openrouter/free"] + [m for m in free_models if m != "openrouter/free"][:12]
    except Exception:
        discovered = []

    final_models = discovered if discovered else fallback
    for fb in fallback:
        if fb not in final_models:
            final_models.append(fb)

    if cache_path and discovered:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            existing: Dict[str, Any] = {}
            if cache_path.exists():
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            existing[provider] = {
                "fetched_at": time.time(),
                "updated_at_iso": datetime.now(timezone.utc).isoformat(),
                "models": final_models,
            }
            cache_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        except Exception:
            pass

    return final_models


@dataclass
class KeySlot:
    provider: str
    index: int
    secret: str
    base_cooldown: float = 120.0
    cooldown_until: float = 0.0
    failures: int = 0
    consecutive_failures: int = 0
    uses: int = 0
    success_count: int = 0
    health_score: float = 100.0
    avg_latency_ms: Optional[float] = None
    last_error_category: str = "none"
    last_error_reason: str = ""
    last_error_at: Optional[str] = None
    last_success_at: Optional[str] = None

    @property
    def masked(self) -> str:
        return mask_secret(self.secret)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.secret.encode("utf-8")).hexdigest()[:10]

    @property
    def label(self) -> str:
        tail = self.secret[-4:] if len(self.secret) >= 4 else "****"
        return f"{self.provider}#key_{self.index}(...{tail})"

    def is_available(self, now: Optional[float] = None) -> bool:
        ts = time.time() if now is None else now
        return ts >= self.cooldown_until

    def remaining_cooldown(self, now: Optional[float] = None) -> int:
        ts = time.time() if now is None else now
        return max(0, int(self.cooldown_until - ts))

    def record_success(self, latency_ms: float = 0.0) -> None:
        self.success_count += 1
        self.consecutive_failures = 0
        self.cooldown_until = 0.0
        self.last_error_category = "none"
        self.last_error_reason = ""
        self.last_success_at = datetime.now(timezone.utc).isoformat()
        self.health_score = min(100.0, self.health_score + 5.0)
        if latency_ms > 0:
            if self.avg_latency_ms is None:
                self.avg_latency_ms = round(latency_ms, 1)
            else:
                self.avg_latency_ms = round((self.avg_latency_ms * 0.7) + (latency_ms * 0.3), 1)

    @staticmethod
    def classify_error_text(msg: str) -> Tuple[str, str, bool]:
        low = msg.lower()
        if any(tok in low for tok in ["401", "unauthorized", "invalid api key", "api_key_invalid", "permission_denied", "403"]):
            return "auth_or_permission", msg[:240] or "Authentication/permission failed", True
        if any(tok in low for tok in ["429", "quota", "rate limit", "resource_exhausted", "too many requests"]):
            return "quota_or_rate_limit", msg[:240] or "Quota or rate limit exceeded", True
        if any(tok in low for tok in ["404", "not_found", "model is not found", "does not exist"]):
            return "model_not_found", msg[:240] or "Model not found or deprecated", False
        if any(tok in low for tok in ["timeout", "timed out", "connection", "broken pipe", "errno 32", "503", "502", "500", "unavailable"]):
            return "transient_network_or_5xx", msg[:240] or "Transient network or server error", False
        return "other_error", msg[:240] or "Unknown error", False

    def record_failure(
        self,
        exc_or_msg: Any,
        is_quota_or_auth: Optional[bool] = None,
        custom_cooldown: Optional[float] = None,
        log_ref: Optional[Any] = None,
    ) -> Tuple[int, bool]:
        msg = str(exc_or_msg).strip()
        category, reason, inferred_qa = self.classify_error_text(msg)
        qa = inferred_qa if is_quota_or_auth is None else bool(is_quota_or_auth)

        self.failures += 1
        self.consecutive_failures += 1
        self.last_error_category = category
        self.last_error_reason = reason
        self.last_error_at = datetime.now(timezone.utc).isoformat()

        if custom_cooldown is not None:
            cooldown_sec = int(max(5.0, float(custom_cooldown)))
        else:
            multiplier = 2 ** min(self.consecutive_failures - 1, 5)
            qa_factor = 2.0 if qa else 1.0
            jitter = random.uniform(0.85, 1.2)
            cooldown_sec = int(min(3600.0, max(5.0, self.base_cooldown * multiplier * qa_factor * jitter)))

        self.cooldown_until = time.time() + cooldown_sec
        penalty = 25.0 if qa else 12.0
        self.health_score = max(0.0, self.health_score - penalty)

        target_logger = log_ref or logger
        target_logger.warning(
            "Key failed (%s) [%s] -> cooldown %ds (quota/auth=%s) | reason: %s",
            self.label,
            category,
            cooldown_sec,
            qa,
            reason[:120],
        )
        return cooldown_sec, qa

    def to_report_dict(self) -> Dict[str, Any]:
        now = time.time()
        avail = self.is_available(now)
        status = "healthy" if avail and self.consecutive_failures == 0 else ("degraded_ready" if avail else "cooldown")
        return {
            "label": self.label,
            "provider": self.provider,
            "masked_key": self.masked,
            "fingerprint": self.fingerprint,
            "status": status,
            "available_now": avail,
            "cooldown_remaining_sec": self.remaining_cooldown(now),
            "health_score": round(self.health_score, 1),
            "uses": self.uses,
            "success_count": self.success_count,
            "failure_count": self.failures,
            "consecutive_failures": self.consecutive_failures,
            "avg_latency_ms": self.avg_latency_ms,
            "last_error_category": self.last_error_category,
            "last_error_reason": self.last_error_reason,
            "last_error_at": self.last_error_at,
            "last_success_at": self.last_success_at,
        }


@dataclass
class ProviderPool:
    name: str
    enabled: bool
    env_var: str
    cooldown_seconds: float
    max_retries_per_key: int
    slots: List[KeySlot] = field(default_factory=list)
    cursor: int = 0


class KeySystem:
    """
    Quota-conscious multi-provider API key + live model discovery + health reporting system.
    Backward-compatible with KeyManager methods (`get_key`, `mark_success`, `mark_failure`, `iter_candidate_keys`, `summary`).
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        work_dir: str = "/tmp/docu_work",
        custom_logger: Optional[Any] = None,
        logger: Optional[Any] = None,
    ) -> None:
        cfg = config or {}
        llm_cfg = cfg.get("llm_providers", {}) if isinstance(cfg.get("llm_providers"), dict) else {}
        self.work_dir = Path(work_dir)
        self.logger = custom_logger or logger or globals()["logger"]
        self.cache_file = self.work_dir / "state" / "live_models_cache.json"
        self.local_report_dir = self.work_dir / "key_reports"

        self.failover_order: List[str] = [
            str(p).lower().strip()
            for p in llm_cfg.get("failover_order", ["gemini", "groq", "openrouter"])
        ]
        providers_cfg: Dict[str, Any] = llm_cfg.get("providers", {}) if isinstance(llm_cfg.get("providers"), dict) else {}
        self.pools: Dict[str, ProviderPool] = {}
        self.models_by_provider: Dict[str, List[str]] = {}

        ordered_names: List[str] = []
        for name in self.failover_order:
            if name not in ordered_names:
                ordered_names.append(name)
        for name in providers_cfg.keys():
            norm = str(name).lower().strip()
            if norm not in ordered_names:
                ordered_names.append(norm)

        for name in ordered_names:
            p_cfg = providers_cfg.get(name) or providers_cfg.get(name.upper()) or {}
            if not isinstance(p_cfg, dict):
                p_cfg = {}
            enabled = bool(p_cfg.get("enabled", True))
            env_var = str(p_cfg.get("env_var") or f"{name.upper()}_API_KEYS")
            cooldown_sec = float(p_cfg.get("cooldown_seconds", 120))
            max_retries = int(p_cfg.get("max_retries_per_key", 1))

            raw_keys = parse_keys_from_env(env_var) if enabled else []
            slots = [
                KeySlot(provider=name, index=idx + 1, secret=k, base_cooldown=max(5.0, cooldown_sec))
                for idx, k in enumerate(raw_keys)
            ]
            self.pools[name] = ProviderPool(
                name=name,
                enabled=enabled,
                env_var=env_var,
                cooldown_seconds=max(5.0, cooldown_sec),
                max_retries_per_key=max(1, max_retries),
                slots=slots,
            )

            sample_key = raw_keys[0] if raw_keys else None
            self.models_by_provider[name] = discover_live_models(
                provider=name,
                sample_api_key=sample_key,
                cache_path=self.cache_file,
            )

    def get_keys(self, provider: str) -> List[str]:
        prov = provider.lower().strip()
        pool = self.pools.get(prov)
        if not pool or not pool.enabled or not pool.slots:
            return []
        now = time.time()
        return [s.secret for s in pool.slots if s.is_available(now)]

    def record_result(
        self,
        provider: str,
        key: str,
        success: bool,
        status_code: Optional[int] = None,
        latency_ms: float = 0.0,
    ) -> None:
        prov = provider.lower().strip()
        pool = self.pools.get(prov)
        if not pool:
            return
        for slot in pool.slots:
            if slot.secret == key:
                if success:
                    slot.record_success(latency_ms=latency_ms)
                elif status_code in (400, 404):
                    # These usually indicate a rejected request or unavailable
                    # model ID, not a bad credential. Keep the key eligible for
                    # subsequent models/providers and avoid misleading health reports.
                    self.logger.info(
                        "Not penalizing %s key for model/request HTTP %s",
                        prov,
                        status_code,
                    )
                else:
                    msg = f"HTTP {status_code}" if status_code is not None else "request_failed"
                    is_qa = status_code in (401, 403, 429) if status_code is not None else None
                    slot.record_failure(
                        exc_or_msg=msg,
                        is_quota_or_auth=is_qa,
                        custom_cooldown=pool.cooldown_seconds,
                        log_ref=self.logger,
                    )
                break

    def get_key(self, provider: str) -> Optional[KeySlot]:
        prov = provider.lower().strip()
        pool = self.pools.get(prov)
        if not pool or not pool.enabled or not pool.slots:
            return None

        now = time.time()
        total = len(pool.slots)
        for offset in range(total):
            idx = (pool.cursor + offset) % total
            slot = pool.slots[idx]
            if slot.is_available(now):
                pool.cursor = (idx + 1) % total
                slot.uses += 1
                return slot
        return None

    def mark_success(self, slot: KeySlot, latency_ms: float = 0.0) -> None:
        slot.record_success(latency_ms=latency_ms)

    def mark_failure(
        self,
        slot: KeySlot,
        is_quota_or_auth: Optional[bool] = None,
        custom_cooldown: Optional[float] = None,
        error: Any = "",
    ) -> None:
        pool = self.pools.get(slot.provider)
        cd = custom_cooldown if custom_cooldown is not None else (pool.cooldown_seconds if pool else None)
        slot.record_failure(
            exc_or_msg=error or "request_failed",
            is_quota_or_auth=is_quota_or_auth,
            custom_cooldown=cd,
            log_ref=self.logger,
        )

    def iter_candidate_keys(self, preferred_providers: Optional[List[str]] = None) -> List[KeySlot]:
        order = [p.lower().strip() for p in (preferred_providers or self.failover_order)]
        candidates: List[KeySlot] = []
        now = time.time()

        for prov_name in order:
            pool = self.pools.get(prov_name)
            if not pool or not pool.enabled or not pool.slots:
                continue
            total = len(pool.slots)
            for offset in range(total):
                idx = (pool.cursor + offset) % total
                slot = pool.slots[idx]
                if slot.is_available(now):
                    candidates.append(slot)
        return candidates

    def execute_with_failover(
        self,
        invoke_fn: Callable[[str, str, str], Any],
        preferred_providers: Optional[List[str]] = None,
        max_models_per_provider: int = 2,
        max_total_attempts: int = 8,
        min_gap_seconds: float = 0.35,
        fallback_fn: Optional[Callable[[], Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        order = [p.lower().strip() for p in (preferred_providers or self.failover_order)]
        attempts: List[Dict[str, Any]] = []
        last_error: Optional[str] = None
        last_call_ts = 0.0

        for provider in order:
            if len(attempts) >= max_total_attempts:
                break
            pool = self.pools.get(provider)
            if not pool or not pool.enabled or not pool.slots:
                continue

            models = (self.models_by_provider.get(provider) or DEFAULT_MODELS.get(provider) or [])[:max_models_per_provider]
            if not models:
                models = ["default"]

            now = time.time()
            usable_slots = [s for s in pool.slots if s.is_available(now)]
            if not usable_slots:
                continue

            for slot in usable_slots:
                if len(attempts) >= max_total_attempts:
                    break
                slot.uses += 1
                models_to_try = [models[0]]
                for model in models_to_try:
                    if len(attempts) >= max_total_attempts:
                        break
                    elapsed = time.perf_counter() - last_call_ts
                    if last_call_ts > 0 and elapsed < min_gap_seconds:
                        time.sleep(min_gap_seconds - elapsed)

                    t0 = time.perf_counter()
                    try:
                        result = invoke_fn(provider, slot.secret, model)
                        last_call_ts = time.perf_counter()
                        latency_ms = (last_call_ts - t0) * 1000.0
                        slot.record_success(latency_ms=latency_ms)
                        return result, {
                            "provider": provider,
                            "key_label": slot.label,
                            "model": model,
                            "latency_ms": round(latency_ms, 1),
                            "used_fallback": False,
                            "attempts_count": len(attempts) + 1,
                        }
                    except BaseException as exc:
                        last_call_ts = time.perf_counter()
                        last_error = str(exc)
                        category, _, is_qa = slot.classify_error_text(last_error)
                        cd_sec, _ = slot.record_failure(exc, log_ref=self.logger)
                        attempts.append(
                            {
                                "provider": provider,
                                "key_label": slot.label,
                                "model": model,
                                "category": category,
                                "cooldown_sec": cd_sec,
                                "quota_or_auth": is_qa,
                                "error": last_error[:200],
                            }
                        )
                        if category == "model_not_found" and len(models) > 1 and models[1] not in models_to_try:
                            models_to_try.append(models[1])

        if fallback_fn is not None:
            fb_result = fallback_fn()
            return fb_result, {
                "used_fallback": True,
                "last_error": last_error,
                "attempts_count": len(attempts),
                "attempts": attempts,
            }

        raise RuntimeError(f"All configured LLM providers and keys failed. Last error: {last_error}")

    def summary(self) -> Dict[str, Any]:
        now = time.time()
        out: Dict[str, Any] = {}
        for name, pool in self.pools.items():
            available = sum(1 for s in pool.slots if s.is_available(now))
            out[name] = {
                "enabled": pool.enabled,
                "env_var": pool.env_var,
                "total_keys": len(pool.slots),
                "available_keys": available,
                "models_count": len(self.models_by_provider.get(name) or []),
            }
        return out

    def build_status_report(self) -> Tuple[Dict[str, Any], str]:
        generated_at = datetime.now(timezone.utc).isoformat()
        all_slots: List[Dict[str, Any]] = []
        for prov in self.failover_order + [p for p in self.pools if p not in self.failover_order]:
            pool = self.pools.get(prov)
            if pool:
                for slot in pool.slots:
                    all_slots.append(slot.to_report_dict())

        problematic = [item for item in all_slots if item["status"] == "cooldown" or item["failure_count"] > 0]
        healthy_count = sum(1 for item in all_slots if item["available_now"])

        report_data = {
            "generated_at_utc": generated_at,
            "total_keys": len(all_slots),
            "available_keys_now": healthy_count,
            "problematic_keys_count": len(problematic),
            "active_models_by_provider": self.models_by_provider,
            "problematic_keys": problematic,
            "all_keys": all_slots,
        }

        lines = [
            "# API Key Health & Model Status Report",
            f"- **Generated (UTC):** `{generated_at}`",
            f"- **Total Keys:** `{len(all_slots)}` | **Available Now:** `{healthy_count}` | **Needs Attention:** `{len(problematic)}`",
            "",
            "## Problematic / Cooldown Keys (Action Needed)",
        ]
        if not problematic:
            lines.append("- No failing or cooling keys detected.")
        else:
            for item in problematic:
                lines.append(
                    f"- **{item['label']}** | Status: `{item['status']}` | Cooldown: `{item['cooldown_remaining_sec']}s` "
                    f"| Category: `{item['last_error_category']}` | Reason: {item['last_error_reason'] or 'N/A'}"
                )

        lines.extend(["", "## Discovered Active Models"])
        for prov, m_list in self.models_by_provider.items():
            preview = ", ".join(m_list[:6]) if m_list else "none"
            lines.append(f"- **{prov}:** {preview}")

        return report_data, "\n".join(lines)

    def write_local_reports(self) -> Tuple[Path, Path]:
        self.local_report_dir.mkdir(parents=True, exist_ok=True)
        data, md_text = self.build_status_report()
        json_path = self.local_report_dir / "key_status.json"
        md_path = self.local_report_dir / "key_report.md"
        try:
            json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            md_path.write_text(md_text, encoding="utf-8")
        except Exception as exc:
            self.logger.warning("Failed writing local key reports: %s", exc)
        return json_path, md_path

    def _drive_exec_with_retry(self, req_obj: Any, retries: int = 3) -> Any:
        last_exc: Optional[BaseException] = None
        for attempt in range(retries):
            try:
                return req_obj.execute()
            except BaseException as exc:
                last_exc = exc
                if _is_transient_pipe_err(exc) and attempt < retries - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        return None

    def sync_to_drive(
        self,
        drive_service: Any,
        root_folder_id: str,
        report_folder_name: str = "key_reports",
    ) -> Optional[str]:
        if not drive_service or not root_folder_id:
            return None
        try:
            from googleapiclient.http import MediaFileUpload

            json_path, md_path = self.write_local_reports()
            safe_name = report_folder_name.replace("'", "\\'")
            query = (
                f"name = '{safe_name}' and '{root_folder_id}' in parents "
                f"and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
            )
            folders = (
                self._drive_exec_with_retry(
                    drive_service.files().list(
                        q=query, spaces="drive", fields="files(id, name)", pageSize=10
                    )
                ).get("files")
                or []
            )

            if folders:
                report_folder_id = folders[0]["id"]
            else:
                created = self._drive_exec_with_retry(
                    drive_service.files().create(
                        body={
                            "name": report_folder_name,
                            "mimeType": "application/vnd.google-apps.folder",
                            "parents": [root_folder_id],
                        },
                        fields="id",
                    )
                )
                report_folder_id = created["id"]

            for local_file, mime_type in [(json_path, "application/json"), (md_path, "text/markdown")]:
                safe_fname = local_file.name.replace("'", "\\'")
                f_query = f"name = '{safe_fname}' and '{report_folder_id}' in parents and trashed = false"
                existing = (
                    self._drive_exec_with_retry(
                        drive_service.files().list(
                            q=f_query, spaces="drive", fields="files(id, name)", pageSize=10
                        )
                    ).get("files")
                    or []
                )

                media = MediaFileUpload(str(local_file), mimetype=mime_type, resumable=True)
                if existing:
                    self._drive_exec_with_retry(
                        drive_service.files().update(fileId=existing[0]["id"], media_body=media)
                    )
                else:
                    file_meta = {"name": local_file.name, "parents": [report_folder_id]}
                    self._drive_exec_with_retry(
                        drive_service.files().create(
                            body=file_meta,
                            media_body=media,
                            fields="id",
                        )
                    )

            return report_folder_id
        except BaseException as exc:
            self.logger.warning("Failed to sync key health report to Drive: %s", exc)
            return None


KeyManager = KeySystem
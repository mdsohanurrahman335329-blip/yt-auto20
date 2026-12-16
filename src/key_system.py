import hashlib
import json
import os
import random
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


DEFAULT_MODELS: Dict[str, List[str]] = {
    "gemini": [
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-1.5-flash",
    ],
    "groq": [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "mixtral-8x7b-32768",
    ],
    "openrouter": [
        "openrouter/free",
        "meta-llama/llama-3.3-70b-instruct:free",
        "google/gemma-3-27b-it:free",
    ],
}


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
    raw = os.environ.get(env_var, "")
    if not raw:
        return []
    parts = raw.replace("\r\n", "\n").replace(";", ",").replace("\n", ",").split(",")
    keys: List[str] = []
    seen = set()
    for item in parts:
        k = item.strip().strip('"').strip("'")
        if k and k not in seen:
            seen.add(k)
            keys.append(k)
    return keys


def _http_get_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 12) -> Optional[Dict[str, Any]]:
    req_headers = {"User-Agent": "yt-auto20-key-system/1.2"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body)
    except Exception:
        return None


def discover_live_models(
    provider: str,
    sample_api_key: Optional[str] = None,
    cache_path: Optional[Path] = None,
    ttl_seconds: int = 21600,
) -> List[str]:
    """
    Fetch active models online from provider endpoints with caching and safe fallback.
    Never raises on network/API failure.
    """
    provider = provider.lower().strip()
    fallback = list(DEFAULT_MODELS.get(provider, []))

    if cache_path and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            entry = cached.get(provider)
            if entry and (time.time() - float(entry.get("fetched_at", 0))) < ttl_seconds:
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
                    if not name or any(bad in name for bad in ["embedding", "aqa", "imagen", "veo", "tts"]):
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
                active_ids = [
                    (item.get("id") or "").strip()
                    for item in data["data"]
                    if (item.get("active", True) is not False) and item.get("id")
                ]
                preferred_order = [
                    "llama-3.3-70b-versatile",
                    "llama-3.1-8b-instant",
                    "gemma2-9b-it",
                    "mixtral-8x7b-32768",
                ]
                ordered = [m for m in preferred_order if m in active_ids]
                remaining = [
                    m for m in active_ids
                    if m not in ordered and not any(skip in m for skip in ["whisper", "guard", "distil-whisper"])
                ]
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
            existing = {}
            if cache_path.exists():
                existing = json.loads(cache_path.read_text(encoding="utf-8"))
            existing[provider] = {
                "fetched_at": time.time(),
                "updated_at_iso": datetime.now(timezone.utc).isoformat(),
                "models": final_models,
            }
            cache_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        except Exception:
            pass

    return final_models


class KeySlot:
    """Tracks health, cooldowns, errors, and performance of a single API key."""

    def __init__(self, provider: str, index: int, secret: str, base_cooldown: int = 120):
        self.provider = provider
        self.index = index
        self.label = f"{provider}#key_{index}"
        self.secret = secret
        self.masked = mask_secret(secret)
        self.fingerprint = hashlib.sha256(secret.encode("utf-8")).hexdigest()[:10]
        self.base_cooldown = max(15, int(base_cooldown))

        self.health_score: float = 100.0
        self.success_count: int = 0
        self.failure_count: int = 0
        self.consecutive_failures: int = 0
        self.cooldown_until: float = 0.0
        self.last_error_category: str = "none"
        self.last_error_reason: str = ""
        self.last_error_at: Optional[str] = None
        self.last_success_at: Optional[str] = None
        self.avg_latency_ms: Optional[float] = None
        self.disabled_permanently: bool = False

    def is_available(self, now: Optional[float] = None) -> bool:
        if self.disabled_permanently:
            return False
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
    def classify_error(exc: Exception) -> Tuple[str, str, bool]:
        """Classify exception into (category, short_reason, is_quota_or_auth)."""
        msg = str(exc).strip()
        low = msg.lower()

        if any(tok in low for tok in ["401", "unauthorized", "invalid api key", "api_key_invalid", "permission_denied", "403"]):
            return "auth_or_permission", msg[:240] or "Authentication/permission failed", True
        if any(tok in low for tok in ["429", "quota", "rate limit", "resource_exhausted", "too many requests"]):
            return "quota_or_rate_limit", msg[:240] or "Quota or rate limit exceeded", True
        if any(tok in low for tok in ["404", "not_found", "model is not found", "does not exist"]):
            return "model_not_found", msg[:240] or "Model not found or deprecated", False
        if any(tok in low for tok in ["timeout", "timed out", "connection", "503", "502", "500", "unavailable"]):
            return "transient_network_or_5xx", msg[:240] or "Transient network or server error", False
        return "other_error", msg[:240] or exc.__class__.__name__, False

    def record_failure(self, exc: Exception, logger: Optional[Any] = None) -> Tuple[int, bool]:
        category, reason, is_quota_auth = self.classify_error(exc)
        self.failure_count += 1
        self.consecutive_failures += 1
        self.last_error_category = category
        self.last_error_reason = reason
        self.last_error_at = datetime.now(timezone.utc).isoformat()

        multiplier = 2 ** min(self.consecutive_failures - 1, 5)
        quota_factor = 2 if is_quota_auth else 1
        jitter = random.uniform(0.85, 1.2)
        cooldown_sec = int(self.base_cooldown * multiplier * quota_factor * jitter)
        cooldown_sec = min(cooldown_sec, 3600)

        self.cooldown_until = time.time() + cooldown_sec
        penalty = 25.0 if is_quota_auth else 12.0
        self.health_score = max(0.0, self.health_score - penalty)

        if logger:
            logger.warning(
                f"Key failed ({self.label}({self.masked})) [{category}] -> cooldown {cooldown_sec}s "
                f"(quota/auth={is_quota_auth}) | reason: {reason[:120]}"
            )
        return cooldown_sec, is_quota_auth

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
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "consecutive_failures": self.consecutive_failures,
            "avg_latency_ms": self.avg_latency_ms,
            "last_error_category": self.last_error_category,
            "last_error_reason": self.last_error_reason,
            "last_error_at": self.last_error_at,
            "last_success_at": self.last_success_at,
        }


class KeySystem:
    """
    Quota-conscious multi-provider API key + live model discovery + health reporting system.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        work_dir: str = "/tmp/docu_work",
        logger: Optional[Any] = None,
    ):
        self.config = config or {}
        self.work_dir = Path(work_dir)
        self.logger = logger
        self.cache_file = self.work_dir / "state" / "live_models_cache.json"
        self.local_report_dir = self.work_dir / "key_reports"

        llm_cfg = self.config.get("llm_providers") or {}
        self.failover_order: List[str] = [
            p.lower().strip() for p in (llm_cfg.get("failover_order") or ["gemini", "groq", "openrouter"])
        ]
        providers_cfg = llm_cfg.get("providers") or {}

        self.slots_by_provider: Dict[str, List[KeySlot]] = {}
        self.models_by_provider: Dict[str, List[str]] = {}
        self._rr_cursor: Dict[str, int] = {}

        all_providers = list(dict.fromkeys(self.failover_order + list(providers_cfg.keys())))

        for provider in all_providers:
            pcfg = providers_cfg.get(provider) or {}
            enabled = bool(pcfg.get("enabled", True))
            env_var = pcfg.get("env_var") or f"{provider.upper()}_API_KEYS"
            cooldown = int(pcfg.get("cooldown_seconds", 120))
            keys = parse_keys_from_env(env_var) if enabled else []

            slots = [KeySlot(provider=provider, index=i + 1, secret=k, base_cooldown=cooldown) for i, k in enumerate(keys)]
            self.slots_by_provider[provider] = slots
            self._rr_cursor[provider] = 0

            sample_key = keys[0] if keys else None
            self.models_by_provider[provider] = discover_live_models(
                provider=provider,
                sample_api_key=sample_key,
                cache_path=self.cache_file,
            )

    def refresh_models(self, provider: Optional[str] = None, force: bool = False) -> Dict[str, List[str]]:
        targets = [provider] if provider else list(self.models_by_provider.keys())
        ttl = 0 if force else 21600
        for p in targets:
            slots = self.slots_by_provider.get(p) or []
            sample_key = slots[0].secret if slots else None
            self.models_by_provider[p] = discover_live_models(
                provider=p,
                sample_api_key=sample_key,
                cache_path=self.cache_file,
                ttl_seconds=ttl,
            )
        return self.models_by_provider

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for provider, slots in self.slots_by_provider.items():
            avail = sum(1 for s in slots if s.is_available())
            out[provider] = {
                "enabled": len(slots) > 0,
                "total_keys": len(slots),
                "available_keys": avail,
                "models_count": len(self.models_by_provider.get(provider) or []),
            }
        return out

    def get_ordered_slots(self, provider: str) -> List[KeySlot]:
        slots = list(self.slots_by_provider.get(provider) or [])
        if not slots:
            return []
        now = time.time()
        cursor = self._rr_cursor.get(provider, 0) % len(slots)
        rotated = slots[cursor:] + slots[:cursor]
        self._rr_cursor[provider] = (cursor + 1) % len(slots)

        available = [s for s in rotated if s.is_available(now)]
        cooling = [s for s in rotated if not s.is_available(now)]

        available.sort(key=lambda s: (-s.health_score, s.avg_latency_ms if s.avg_latency_ms is not None else 999999.0))
        cooling.sort(key=lambda s: s.remaining_cooldown(now))
        return available + cooling

    def iter_candidate_keys(self, preferred_providers: Optional[List[str]] = None) -> List[KeySlot]:
        order = [p.lower().strip() for p in (preferred_providers or self.failover_order)]
        candidates: List[KeySlot] = []
        now = time.time()
        for prov in order:
            for slot in self.slots_by_provider.get(prov) or []:
                if slot.is_available(now):
                    candidates.append(slot)
        return candidates

    def mark_success(self, slot: KeySlot, latency_ms: float = 0.0) -> None:
        slot.record_success(latency_ms=latency_ms)

    def mark_failure(
        self,
        slot: KeySlot,
        is_quota_or_auth: Optional[bool] = None,
        custom_cooldown: Optional[float] = None,
        error: Any = "",
    ) -> None:
        exc = error if isinstance(error, Exception) else RuntimeError(str(error or "request_failed"))
        slot.record_failure(exc, logger=self.logger)

    def execute_with_failover(
        self,
        invoke_fn: Callable[[str, str, str], Any],
        preferred_providers: Optional[List[str]] = None,
        max_models_per_provider: int = 2,
        max_total_attempts: int = 8,
        min_gap_seconds: float = 0.35,
        fallback_fn: Optional[Callable[[], Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        order = preferred_providers or self.failover_order
        attempts: List[Dict[str, Any]] = []
        last_error: Optional[str] = None
        last_call_ts = 0.0

        for provider in order:
            if len(attempts) >= max_total_attempts:
                break

            slots = self.get_ordered_slots(provider)
            if not slots:
                continue

            models = (self.models_by_provider.get(provider) or DEFAULT_MODELS.get(provider) or [])[:max_models_per_provider]
            if not models:
                models = ["default"]

            now = time.time()
            usable_slots = [s for s in slots if s.is_available(now)]
            if not usable_slots:
                continue

            for slot in usable_slots:
                if len(attempts) >= max_total_attempts:
                    break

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
                        slot.record_success(latency_ms)
                        meta = {
                            "provider": provider,
                            "key_label": slot.label,
                            "masked_key": slot.masked,
                            "model": model,
                            "latency_ms": round(latency_ms, 1),
                            "used_fallback": False,
                            "attempts_count": len(attempts) + 1,
                        }
                        return result, meta
                    except Exception as exc:
                        last_call_ts = time.perf_counter()
                        latency_ms = (last_call_ts - t0) * 1000.0
                        last_error = str(exc)
                        category, _, is_quota_auth = slot.classify_error(exc)
                        cooldown_sec, _ = slot.record_failure(exc, logger=self.logger)
                        attempts.append(
                            {
                                "provider": provider,
                                "key_label": slot.label,
                                "masked_key": slot.masked,
                                "model": model,
                                "category": category,
                                "latency_ms": round(latency_ms, 1),
                                "cooldown_sec": cooldown_sec,
                                "quota_or_auth": is_quota_auth,
                                "error": str(exc)[:200],
                            }
                        )
                        if category == "model_not_found" and len(models) > 1 and models[1] not in models_to_try:
                            models_to_try.append(models[1])

        if fallback_fn is not None:
            if self.logger:
                self.logger.warning(
                    f"LLM attempts stopped ({len(attempts)}/{max_total_attempts}, last_error={last_error}). Using fallback."
                )
            fb_result = fallback_fn()
            return fb_result, {
                "used_fallback": True,
                "last_error": last_error,
                "attempts_count": len(attempts),
                "attempts": attempts,
            }

        raise RuntimeError(f"All configured LLM providers and keys failed. Last error: {last_error}")

    def get_problematic_keys(self) -> List[Dict[str, Any]]:
        issues: List[Dict[str, Any]] = []
        for slots in self.slots_by_provider.values():
            for s in slots:
                if s.failure_count > 0 or not s.is_available():
                    issues.append(s.to_report_dict())
        return issues

    def build_status_report(self) -> Tuple[Dict[str, Any], str]:
        generated_at = datetime.now(timezone.utc).isoformat()
        all_slots: List[Dict[str, Any]] = []
        for provider in self.failover_order + [p for p in self.slots_by_provider if p not in self.failover_order]:
            for slot in self.slots_by_provider.get(provider) or []:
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
                    f"- **{item['label']}** (`{item['masked_key']}`) | Status: `{item['status']}` "
                    f"| Cooldown: `{item['cooldown_remaining_sec']}s` | Category: `{item['last_error_category']}` "
                    f"| Reason: {item['last_error_reason'] or 'N/A'}"
                )

        lines.extend(["", "## All Configured Keys (Masked)"])
        for item in all_slots:
            lines.append(
                f"- `{item['label']}` (`{item['masked_key']}`) -> `{item['status']}` "
                f"(score: {item['health_score']}, ok: {item['success_count']}, fail: {item['failure_count']})"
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
        json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        md_path.write_text(md_text, encoding="utf-8")
        return json_path, md_path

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
            res = drive_service.files().list(
                q=query,
                spaces="drive",
                fields="files(id, name)",
                pageSize=10,
            ).execute()
            folders = res.get("files") or []
            if folders:
                report_folder_id = folders[0]["id"]
            else:
                meta = {
                    "name": report_folder_name,
                    "mimeType": "application/vnd.google-apps.folder",
                    "parents": [root_folder_id],
                }
                created = drive_service.files().create(body=meta, fields="id").execute()
                report_folder_id = created["id"]

            for local_file, mime_type in [(json_path, "application/json"), (md_path, "text/markdown")]:
                safe_fname = local_file.name.replace("'", "\\'")
                f_query = (
                    f"name = '{safe_fname}' and '{report_folder_id}' in parents and trashed = false"
                )
                existing_files = drive_service.files().list(
                    q=f_query,
                    spaces="drive",
                    fields="files(id, name)",
                    pageSize=10,
                ).execute().get("files") or []

                media = MediaFileUpload(str(local_file), mimetype=mime_type, resumable=False)
                if existing_files:
                    file_id = existing_files[0]["id"]
                    drive_service.files().update(fileId=file_id, media_body=media).execute()
                else:
                    file_meta = {"name": local_file.name, "parents": [report_folder_id]}
                    drive_service.files().create(body=file_meta, media_body=media, fields="id").execute()

            return report_folder_id
        except Exception as exc:
            if self.logger:
                self.logger.warning(f"Failed to sync key health report to Drive: {exc}")
            return None


KeyManager = KeySystem

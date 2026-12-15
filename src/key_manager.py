from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class KeySlot:
    provider: str
    index: int
    secret: str
    cooldown_until: float = 0.0
    failures: int = 0
    uses: int = 0

    @property
    def label(self) -> str:
        tail = self.secret[-4:] if len(self.secret) >= 4 else "****"
        return f"{self.provider}#key_{self.index}(...{tail})"

    def is_available(self, now: float) -> bool:
        return now >= self.cooldown_until


@dataclass
class ProviderPool:
    name: str
    enabled: bool
    env_var: str
    cooldown_seconds: float
    max_retries_per_key: int
    slots: List[KeySlot] = field(default_factory=list)
    cursor: int = 0


class KeyManager:
    """
    Manages multiple API keys across providers (multiple Gemini project keys,
    5 Groq keys, 5 OpenRouter keys, plus any extra free provider keys configured
    later in config.yaml and environment variables / GitHub Secrets).
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}
        llm_cfg = cfg.get("llm_providers", {})

        self.failover_order: List[str] = list(
            llm_cfg.get("failover_order", ["gemini", "groq", "openrouter"])
        )
        providers_cfg: Dict[str, Any] = llm_cfg.get("providers", {})
        self.pools: Dict[str, ProviderPool] = {}

        ordered_names: List[str] = []
        for name in self.failover_order:
            if name not in ordered_names:
                ordered_names.append(name)
        for name in providers_cfg.keys():
            if name not in ordered_names:
                ordered_names.append(name)

        for name in ordered_names:
            p_cfg = providers_cfg.get(name, {})
            enabled = bool(p_cfg.get("enabled", True))
            env_var = str(p_cfg.get("env_var") or f"{name.upper()}_API_KEYS")
            cooldown_sec = float(p_cfg.get("cooldown_seconds", 120))
            max_retries = int(p_cfg.get("max_retries_per_key", 1))

            raw_keys = self._parse_keys_from_env(env_var)
            slots = [
                KeySlot(provider=name, index=idx + 1, secret=k)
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

    @staticmethod
    def _parse_keys_from_env(env_var: str) -> List[str]:
        raw = os.getenv(env_var, "")
        if not raw.strip():
            return []
        # Support comma-separated, newline-separated, or semicolon-separated keys
        normalized = raw.replace("\r\n", "\n").replace("\r", "\n").replace(";", ",")
        parts: List[str] = []
        for line in normalized.split("\n"):
            for token in line.split(","):
                cleaned = token.strip().strip('"').strip("'")
                if cleaned and cleaned not in parts:
                    parts.append(cleaned)
        return parts

    def get_key(self, provider: str) -> Optional[KeySlot]:
        """Get next available key for a given provider using round-robin rotation."""
        pool = self.pools.get(provider)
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

    def mark_success(self, slot: KeySlot) -> None:
        slot.failures = 0
        slot.cooldown_until = 0.0

    def mark_failure(
        self,
        slot: KeySlot,
        is_quota_or_auth: bool = True,
        custom_cooldown: Optional[float] = None,
    ) -> None:
        pool = self.pools.get(slot.provider)
        base_cd = (
            custom_cooldown
            if custom_cooldown is not None
            else (pool.cooldown_seconds if pool else 120.0)
        )
        slot.failures += 1
        multiplier = 2.0 if is_quota_or_auth else 1.0
        slot.cooldown_until = time.time() + (base_cd * multiplier)
        logger.warning(
            "Key failed (%s) -> cooldown %.0fs (quota/auth=%s)",
            slot.label,
            base_cd * multiplier,
            is_quota_or_auth,
        )

    def iter_candidate_keys(
        self, preferred_providers: Optional[List[str]] = None
    ) -> List[KeySlot]:
        """
        Return all currently available keys across providers in failover order so
        callers can seamlessly move from one key/provider to the next on failure.
        """
        order = preferred_providers if preferred_providers else self.failover_order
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
            }
        return out

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.key_system import KeySlot, KeySystem, ProviderPool
from src.llm_client import DEFAULT_GROQ_MODELS, LLMClient


class StubKeyManager:
    def __init__(self, models=None):
        self.models_by_provider = models or {}
        self.outcomes = []

    def get_keys(self, provider):
        return ["unit-test-key"]

    def record_result(self, **kwargs):
        self.outcomes.append(kwargs)


class ProviderModelSelectionTests(unittest.TestCase):
    def test_live_discovered_models_are_first_and_fallbacks_are_bounded(self):
        manager = StubKeyManager({"groq": ["live-model-a", "live-model-b", "live-model-c"]})
        client = LLMClient(
            {"llm_providers": {"providers": {"groq": {
                "discovered_model_candidates": 2,
                "max_model_candidates": 4,
            }}}},
            key_manager=manager,
        )

        models = client._models_for_provider("groq", DEFAULT_GROQ_MODELS)

        self.assertEqual(models, ["live-model-a", "live-model-b", *DEFAULT_GROQ_MODELS[:2]])

    def test_explicit_models_override_discovery(self):
        manager = StubKeyManager({"groq": ["live-model"]})
        client = LLMClient(
            {"llm_providers": {"providers": {"groq": {"models": ["configured-model"]}}}},
            key_manager=manager,
        )

        self.assertEqual(client._models_for_provider("groq", DEFAULT_GROQ_MODELS), ["configured-model"])

    def test_openai_compatible_call_advances_after_model_404(self):
        client = LLMClient()
        not_found = SimpleNamespace(status_code=404, text='{"error":"model not found"}')
        success = SimpleNamespace(
            status_code=200,
            text="{}",
            json=lambda: {"choices": [{"message": {"content": "usable response"}}]},
        )
        requests_mock = SimpleNamespace(post=Mock(side_effect=[not_found, success]))

        with patch("src.llm_client.requests", requests_mock):
            text, status = client._call_openai_compatible(
                "https://provider.example/v1/chat/completions",
                "unit-test-key",
                ["stale-model", "live-model"],
                "system",
                "user",
            )

        self.assertEqual((text, status), ("usable response", 200))
        self.assertEqual(requests_mock.post.call_count, 2)
        self.assertEqual(requests_mock.post.call_args_list[0].kwargs["json"]["model"], "stale-model")
        self.assertEqual(requests_mock.post.call_args_list[1].kwargs["json"]["model"], "live-model")

    def test_provider_error_reports_actual_status_not_synthetic_500(self):
        manager = StubKeyManager()
        client = LLMClient(
            {"llm_providers": {"failover_order": ["groq"], "providers": {"groq": {}}}},
            key_manager=manager,
        )
        with patch.object(client, "_call_openai_compatible", side_effect=RuntimeError("Model stale-model status 404")):
            with self.assertRaisesRegex(RuntimeError, "All LLM providers failed"):
                client.generate_text("system", "user")

        self.assertEqual(len(manager.outcomes), 1)
        self.assertFalse(manager.outcomes[0]["success"])
        self.assertEqual(manager.outcomes[0]["status_code"], 404)

    def test_http_status_parser_handles_common_error_formats(self):
        self.assertEqual(LLMClient._status_code_from_error("Model m HTTP 500: upstream"), 500)
        self.assertEqual(LLMClient._status_code_from_error("Gemini m status 404"), 404)
        self.assertIsNone(LLMClient._status_code_from_error("network timeout"))


class KeyHealthAccountingTests(unittest.TestCase):
    def setUp(self):
        self.key_system = object.__new__(KeySystem)
        self.key_system.logger = logging.getLogger("test-key-system")
        self.slot = KeySlot(provider="groq", index=1, secret="unit-test-key", base_cooldown=120)
        self.key_system.pools = {
            "groq": ProviderPool(
                name="groq", enabled=True, env_var="GROQ_API_KEYS", cooldown_seconds=120,
                max_retries_per_key=1, slots=[self.slot],
            )
        }

    def test_model_404_does_not_mark_valid_key_unhealthy(self):
        self.key_system.record_result("groq", "unit-test-key", success=False, status_code=404)

        self.assertEqual(self.slot.failures, 0)
        self.assertTrue(self.slot.is_available())

    def test_transient_server_500_still_records_key_cooldown(self):
        self.key_system.record_result("groq", "unit-test-key", success=False, status_code=500)

        self.assertEqual(self.slot.failures, 1)
        self.assertEqual(self.slot.last_error_category, "transient_network_or_5xx")
        self.assertFalse(self.slot.is_available())


if __name__ == "__main__":
    unittest.main()

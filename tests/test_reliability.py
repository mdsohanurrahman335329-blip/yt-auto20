import unittest
from unittest import mock

from src import llm_client
from src.llm_client import LLMClient, _normalize_evidence_plan
from src.research import ResearchClient


def _packet():
    long = "Intelligence officers prepared a detailed deception plan that relied on false documents and a carefully built identity. " * 2
    sources = []
    for i in range(1, 4):
        src = {"doi": f"10.1/{i}", "title": f"P{i}", "url": f"https://doi.org/10.1/{i}", "year": 2000 + i, "authors": ["A"],
               "venue": "J", "abstract": long, "record_provider": "OpenAlex", "provider_record_url": f"https://o/{i}",
               "work_type": "article"}
        sources.append(src)
    merged = ResearchClient._merge_records(sources, 8)
    return {"sources": merged}


def _raw(hook, first_narration):
    ids = [s["source_id"] for s in _packet()["sources"]]
    claims = [{"claim_id": f"C{i}", "text": "A precise supported fact about the deception plan.", "source_ids": ids[:2], "confidence": "high"} for i in range(1, 4)]
    scenes = []
    stages = ["hook", "context", "mechanism", "evidence", "turning_point", "consequences", "payoff", "payoff"]
    for i, stage in enumerate(stages, 1):
        scenes.append({"stage": stage if i < 8 else "payoff", "duration_seconds": 60, "visual_mode": "broll",
                       "visual_brief": "deception plan documents", "narration": first_narration if i == 1 else f"Scene {i} narration about the deception plan.",
                       "claim_ids": ["C1"], "visual_claim_ids": ["C1"], "footage_query": "wartime documents", "on_screen_text": "1943"})
    return {"title": "T", "hook": hook, "hook_duration_seconds": 8, "claims": claims, "scenes": scenes}


class HookRepairTests(unittest.TestCase):
    def test_hook_is_rebuilt_from_the_spoken_opening_when_it_does_not_match(self):
        raw = _raw("A totally different hook that is never spoken?", "What if a dead man could fool an army? It began in 1943.")
        try:
            plan = _normalize_evidence_plan(raw, "Operation Mincemeat", 480, _packet())
        except RuntimeError as exc:  # other validators may still object; the hook error must be gone
            self.assertNotIn("spoken verbatim", str(exc))
            self.assertNotIn("lacks a question", str(exc))
            return
        self.assertTrue(plan["scenes"][0]["narration"].startswith(plan["hook"]))
        self.assertIn("?", plan["hook"])


class DeadModelTests(unittest.TestCase):
    def test_a_404_model_is_not_called_again(self):
        client = LLMClient({})
        calls = []

        class Resp:
            def __init__(self, code, body=None):
                self.status_code, self._b, self.text = code, body or {}, ""
            def json(self):
                return self._b

        def fake_post(url, payload=None, headers=None, timeout=0):
            calls.append(url)
            if "gone-model" in url:
                return Resp(404)
            return Resp(200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

        with mock.patch.object(client, "_post_with_pipe_retry", side_effect=fake_post), \
             mock.patch.object(llm_client, "requests", object()):
            for _ in range(3):
                out, code = client._call_gemini("key", "s", "u", models=["gone-model", "live-model"])
                self.assertEqual(out, "ok")
        self.assertEqual(sum("gone-model" in c for c in calls), 1)
        self.assertEqual(sum("live-model" in c for c in calls), 3)


if __name__ == "__main__":
    unittest.main()


class PlanCheckpointTests(unittest.TestCase):
    def test_checkpoint_loader_rejects_missing_expired_and_corrupt_files(self):
        import json, os, tempfile, time
        from pathlib import Path
        from autonomous_publisher.engine import AutonomousSuite

        path = Path(tempfile.mkdtemp()) / "plan.json"
        self.assertIsNone(AutonomousSuite._load_cached_plan(path))
        path.write_text(json.dumps({"scenes": [{"a": 1}], "research_packet": {"sources": []}}))
        self.assertIsNotNone(AutonomousSuite._load_cached_plan(path))
        old = time.time() - 4 * 24 * 3600
        os.utime(path, (old, old))
        self.assertIsNone(AutonomousSuite._load_cached_plan(path))
        path.write_text("{broken")
        self.assertIsNone(AutonomousSuite._load_cached_plan(path))

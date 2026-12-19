import json
import importlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch
from PIL import Image, ImageDraw

from src.content_quality import validate_content_package, validate_moving_footage_coverage, validate_rights_manifest, validate_scene_visual_alignment, validate_subtitle_file, validate_thumbnail, write_srt
from src.research import ResearchClient, validate_cited_plan, validate_research_packet


def sample_packet():
    sources = []
    for index in range(3):
        doi = f"10.5555/sample.{index + 1}"
        sources.append({
            "source_id": f"SRC-{index + 1}",
            "doi": doi,
            "title": f"Evidence source {index + 1}",
            "url": f"https://doi.org/{doi}",
            "abstract": ("A sufficiently long abstract describing evidence and observed outcomes. " * 4)[:180],
            "abstract_type": "scholarly_abstract",
            "source_type": "scholarly_work",
            "year": 2024,
        })
    return {"schema_version": 1, "topic": "Sample topic", "sources": sources, "status": "ready"}


def sample_plan(packet=None):
    stages = ["hook", "context", "mechanism", "evidence", "turning_point", "consequences", "evidence", "payoff"]
    claims = [
        {"claim_id": f"C{index}", "text": f"A sufficiently precise factual statement about evidence item {index}.", "source_ids": ["SRC-1", "SRC-2"], "confidence": "medium"}
        for index in range(1, 4)
    ]
    scenes = []
    for index, stage in enumerate(stages, 1):
        scenes.append({
            "scene_number": index,
            "stage": stage,
            "visual_mode": "graphic",
            "visual_type": "board_sketch",
            "visual_brief": (
                "A graphic visual of the strange result that opens the mystery."
                if index == 1 else f"A graphic visual showing the documented finding and mechanics at stage {stage}."
            ),
            "duration_seconds": 60,
            "hook_duration_seconds": 5 if index == 1 else None,
            "hook": "A strange result appears before we know why." if index == 1 else "",
            "narration": "A strange result appears before we know why." if index == 1 else f"This scene explains the documented finding at stage {stage}.",
            "claim_ids": [f"C{min(index, 3)}"],
            "visual_claim_ids": [f"C{min(index, 3)}"],
            "on_screen_text": f"Stage {stage}",
            "footage_query": "",
        })
    return {
        "title": "Evidence-led sample",
        "topic": "Sample topic",
        "hook": "A strange result appears before we know why.",
        "hook_duration_seconds": 5,
        "claims": claims,
        "scenes": scenes,
        "research_packet": packet or sample_packet(),
    }


class EvidenceAndCaptionTests(unittest.TestCase):
    @staticmethod
    def _http_response(status_code, data=None, headers=None, error=None):
        response = Mock()
        response.status_code = status_code
        response.headers = headers or {}
        response.json.return_value = data or {}
        if error:
            response.raise_for_status.side_effect = RuntimeError(error)
        return response

    def test_research_retries_rate_limit_and_honors_retry_after(self):
        client = ResearchClient()
        limited = self._http_response(429, headers={"Retry-After": "1.25"})
        success = self._http_response(200, data={"results": []})
        client.session = Mock()
        client.session.get.side_effect = [limited, success]

        with patch("src.research.time.sleep") as sleep:
            result = client._get_json("https://example.test/works", {"search": "topic"})

        self.assertEqual(result, {"results": []})
        self.assertEqual(client.session.get.call_count, 2)
        sleep.assert_called_once_with(1.25)

    def test_research_rate_limit_retries_are_bounded_and_fail_closed(self):
        client = ResearchClient()
        limited_responses = [self._http_response(429, error="HTTP 429") for _ in range(3)]
        client.session = Mock()
        client.session.get.side_effect = limited_responses

        with patch("src.research.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                client._get_json("https://example.test/works", {"search": "topic"})

        self.assertEqual(client.session.get.call_count, 3)
        self.assertEqual([args.args[0] for args in sleep.call_args_list], [0.5, 1.0])

    def test_research_does_not_retry_other_http_errors(self):
        client = ResearchClient()
        not_found = self._http_response(404, error="HTTP 404")
        client.session = Mock()
        client.session.get.return_value = not_found

        with patch("src.research.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "HTTP 404"):
                client._get_json("https://example.test/works", {"search": "topic"})

        self.assertEqual(client.session.get.call_count, 1)
        sleep.assert_not_called()

    def test_api_record_merge_marks_scholarly_abstracts_explicitly(self):
        merged = ResearchClient._merge_records([{
            "doi": "10.5555/merge.1",
            "title": "A scholarly result",
            "url": "https://doi.org/10.5555/merge.1",
            "abstract": "A verified scholarly abstract describing an observed result. " * 4,
            "record_provider": "Crossref",
            "provider_record_url": "https://doi.org/10.5555/merge.1",
            "work_type": "journal-article",
        }], max_sources=8)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["source_type"], "scholarly_work")
        self.assertEqual(merged[0]["abstract_type"], "scholarly_abstract")

    def test_sufficient_research_packet_and_cited_plan_pass(self):
        packet = sample_packet()
        plan = sample_plan(packet)
        self.assertTrue(validate_research_packet(packet)["ok"])
        self.assertTrue(validate_cited_plan(plan, packet)["ok"])

    def test_weak_intro_and_non_curiosity_hook_are_rejected(self):
        plan = sample_plan()
        plan["hook"] = "Welcome to today's documentary about a disputed observation."
        plan["scenes"][0]["narration"] = plan["hook"]
        result = validate_cited_plan(plan, plan["research_packet"])
        self.assertFalse(result["ok"])
        self.assertTrue(any("intro fluff" in error for error in result["errors"]))
        self.assertTrue(any("curiosity/mystery" in error for error in result["errors"]))

    def test_surprising_hook_signal_allows_longer_scene_one_narration(self):
        plan = sample_plan()
        plan["hook"] = "A surprising result breaks the expected pattern."
        plan["scenes"][0]["narration"] = (
            plan["hook"] + " Researchers compare the original measurements with independent records, "
            "test alternative explanations, and trace how each result changed the accepted model. "
            "The final analysis explains the remaining uncertainty and answers the opening question "
            "with the strongest evidence available."
        )
        result = validate_cited_plan(plan, plan["research_packet"])
        self.assertTrue(result["ok"], result["errors"])
        self.assertGreater(len(plan["scenes"][0]["narration"].split()), 35)

    def test_hook_must_be_spoken_first_and_timed_between_five_and_fifteen_seconds(self):
        plan = sample_plan()
        plan["hook"] = "Why is this result still unexplained?"
        plan["scenes"][0]["hook_duration_seconds"] = 20
        result = validate_cited_plan(plan, plan["research_packet"])
        self.assertFalse(result["ok"])
        self.assertTrue(any("spoken verbatim" in error for error in result["errors"]))
        self.assertTrue(any("between 5 and 15" in error for error in result["errors"]))

    def test_story_stages_must_advance_in_order(self):
        plan = sample_plan()
        plan["scenes"][1]["stage"] = "mechanism"
        plan["scenes"][2]["stage"] = "context"
        result = validate_cited_plan(plan, plan["research_packet"])
        self.assertFalse(result["ok"])
        self.assertTrue(any("must follow" in error for error in result["errors"]))

    def test_repeated_long_sentence_and_wrong_total_duration_are_rejected(self):
        plan = sample_plan()
        repeated = "The evidence reveals a complicated mechanism that changes the entire scientific interpretation."
        plan["scenes"][1]["narration"] = repeated
        plan["scenes"][2]["narration"] = repeated
        for scene in plan["scenes"]:
            scene["duration_seconds"] = 50
        result = validate_cited_plan(plan, plan["research_packet"])
        self.assertFalse(result["ok"])
        self.assertTrue(any("repeats a full narration sentence" in error for error in result["errors"]))
        self.assertTrue(any("planned narration duration" in error for error in result["errors"]))

    def test_public_page_summaries_do_not_count_as_scholarly_abstracts(self):
        packet = sample_packet()
        for source in packet["sources"][1:]:
            source["abstract"] = ""
            source["abstract_type"] = "not_applicable"
            source["source_type"] = "public_science_page"
            source["summary"] = "A long editorial summary must not be counted as a scholarly abstract. " * 5
        result = validate_research_packet(packet, minimum_sources=3, minimum_abstract_sources=2)
        self.assertFalse(result["ok"])
        self.assertEqual(result["distinct_source_count"], 3)
        self.assertEqual(result["abstract_source_count"], 1)
        self.assertTrue(any("usable source abstracts" in error for error in result["errors"]))

    def test_unresolved_claim_source_id_fails_closed(self):
        packet = sample_packet()
        plan = sample_plan(packet)
        plan["claims"][0]["source_ids"] = ["SRC-1", "SRC-not-in-packet"]
        self.assertFalse(validate_cited_plan(plan, packet)["ok"])

    def test_evidence_mode_planner_rejects_invalid_citations_without_fallback(self):
        from src.llm_client import LLMClient

        packet = sample_packet()
        plan = sample_plan(packet)
        raw = {
            "title": plan["title"], "hook": plan["hook"], "hook_duration_seconds": 5,
            "narrative_arc": ["context", "mechanism", "evidence", "turning point", "consequences", "payoff"],
            "claims": plan["claims"], "scenes": plan["scenes"], "thumbnail_prompt": "A clear evidence-led visual",
        }
        client = object.__new__(LLMClient)
        client.config = {"documentary": {"target_duration_seconds": 600, "target_scene_count": 18, "words_per_second": 2.35}}
        calls = []

        def constant_response(**kwargs):
            calls.append(kwargs)
            return json.dumps(raw)

        client.generate_text = constant_response
        good = client.generate_documentary_plan("Sample topic", research_packet=packet)
        self.assertEqual(good["source"], "research_grounded_llm")
        raw["claims"][0]["source_ids"] = ["SRC-1", "not-a-source"]
        calls.clear()
        with self.assertRaisesRegex(RuntimeError, "no fallback script is allowed"):
            client.generate_documentary_plan("Sample topic", research_packet=packet)
        self.assertEqual(len(calls), 4)

    def test_evidence_mode_planner_repairs_invalid_drafts_with_validator_feedback(self):
        from src.llm_client import LLMClient

        packet = sample_packet()
        valid_plan = sample_plan(packet)
        valid_raw = {
            "title": valid_plan["title"], "hook": valid_plan["hook"], "hook_duration_seconds": 5,
            "narrative_arc": ["hook", "context", "mechanism", "evidence", "turning_point", "consequences", "payoff"],
            "claims": valid_plan["claims"], "scenes": valid_plan["scenes"], "thumbnail_prompt": "Evidence-led visual",
        }
        invalid_raw = json.loads(json.dumps(valid_raw))
        invalid_raw["claims"][0]["source_ids"] = ["SRC-1", "not-a-source"]
        second_invalid_raw = json.loads(json.dumps(valid_raw))
        second_invalid_raw["scenes"][1]["claim_ids"] = []
        second_invalid_raw["scenes"][1]["visual_claim_ids"] = []
        third_invalid_raw = json.loads(json.dumps(valid_raw))
        third_invalid_raw["scenes"][1]["visual_claim_ids"] = []
        responses = [
            json.dumps(invalid_raw),
            json.dumps(second_invalid_raw),
            json.dumps(third_invalid_raw),
            json.dumps(valid_raw),
        ]
        prompts = []

        client = object.__new__(LLMClient)
        client.config = {"documentary": {"target_duration_seconds": 600, "target_scene_count": 18, "words_per_second": 2.35}}

        def generate_text(**kwargs):
            prompts.append(kwargs["user_prompt"])
            return responses.pop(0)

        client.generate_text = generate_text
        result = client.generate_documentary_plan("Sample topic", research_packet=packet)

        self.assertEqual(result["source"], "research_grounded_llm")
        self.assertEqual(len(prompts), 4)
        self.assertIn('["SRC-1", "SRC-2", "SRC-3"]', prompts[0])
        self.assertIn('"source_ids"', prompts[0])
        self.assertIn('"claim_ids"', prompts[0])
        self.assertIn('"visual_claim_ids"', prompts[0])
        self.assertIn("exactly the same IDs", prompts[0])
        self.assertIn("sum of all scene durations must be 600 seconds", prompts[0])
        self.assertIn("CORRECTION REQUIRED", prompts[1])
        self.assertIn("unknown source ID", prompts[1])
        self.assertIn("not-a-source", prompts[1])
        self.assertIn("scene 2 must reference known claim IDs", prompts[2])
        self.assertIn("scene 2 does not explicitly map narrated claims to visuals", prompts[3])

    def test_valid_root_hook_duration_fills_missing_scene_copy_only(self):
        from src.llm_client import _normalize_evidence_plan

        packet = sample_packet()
        plan = sample_plan(packet)
        raw = {
            "title": plan["title"], "hook": plan["hook"], "hook_duration_seconds": 5,
            "narrative_arc": ["hook", "context", "mechanism", "evidence", "turning_point", "consequences", "payoff"],
            "claims": plan["claims"], "scenes": plan["scenes"], "thumbnail_prompt": "Evidence-led visual",
        }
        raw["scenes"][0]["hook_duration_seconds"] = None
        normalized = _normalize_evidence_plan(raw, "Sample topic", 600, packet)
        self.assertEqual(normalized["scenes"][0]["hook_duration_seconds"], 5)

        scene_only = json.loads(json.dumps(raw))
        scene_only.pop("hook_duration_seconds")
        scene_only["scenes"][0]["hook_duration_seconds"] = 5
        normalized_scene_only = _normalize_evidence_plan(scene_only, "Sample topic", 600, packet)
        self.assertEqual(normalized_scene_only["hook_duration_seconds"], 5)

        conflicting = json.loads(json.dumps(raw))
        conflicting["scenes"][0]["hook_duration_seconds"] = 20
        with self.assertRaisesRegex(RuntimeError, "fields must be numeric and match"):
            _normalize_evidence_plan(conflicting, "Sample topic", 600, packet)

    def test_sentence_srt_is_written_and_duration_checked(self):
        plan = sample_plan()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "captions.srt"
            write_srt(plan, [10] * 8, path)
            result = validate_subtitle_file(path, expected_duration=80)
            self.assertTrue(result["ok"], result["errors"])
            self.assertGreaterEqual(result["cue_count"], 8)
            self.assertFalse(validate_subtitle_file(path, expected_duration=20)["ok"])

    def test_word_boundary_cues_use_crossfade_adjusted_scene_offsets(self):
        plan = sample_plan()
        cues = [[{"text": "A strange result", "start_seconds": 1.0, "end_seconds": 2.0,
                  "timing_method": "edge_tts_word_boundary"}]] + [[] for _ in range(7)]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "offset.srt"
            write_srt(plan, [10] * 8, path, scene_cues=cues, scene_offsets=[5.0] + [15.0 + i * 10 for i in range(7)])
            first_time = path.read_text(encoding="utf-8").splitlines()[1]
            self.assertTrue(first_time.startswith("00:00:06,000 --> 00:00:07,000"), first_time)

    def test_crossfade_overlap_is_removed_from_adjacent_caption_cues(self):
        plan = sample_plan()
        plan["scenes"] = plan["scenes"][:2]
        cues = [
            [{"text": "The first sentence ends", "start_seconds": 0.1, "end_seconds": 2.0,
              "timing_method": "edge_tts_sentence_boundary"}],
            [{"text": "The next sentence begins", "start_seconds": 0.1, "end_seconds": 1.5,
              "timing_method": "edge_tts_sentence_boundary"}],
        ]
        offsets = [0.0, 1.75]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "crossfade.srt"
            write_srt(plan, [2.0] * 2, path, scene_cues=cues, scene_offsets=offsets)
            result = validate_subtitle_file(path, expected_duration=4.0)
            self.assertTrue(result["ok"], result["errors"])
            time_rows = [line for line in path.read_text(encoding="utf-8").splitlines() if " --> " in line]
            self.assertEqual(len(time_rows), result["cue_count"])
            first_end = time_rows[0].split(" --> ")[1]
            next_start = time_rows[1].split(" --> ")[0]
            self.assertLessEqual(first_end, next_start)

    def test_edge_tts_boundary_transcript_must_match_script_tokens(self):
        from src.voice import VoiceEngine

        boundaries = [
            {"text": "A", "start_seconds": 0.1, "end_seconds": 0.2},
            {"text": "strange", "start_seconds": 0.2, "end_seconds": 0.5},
            {"text": "result.", "start_seconds": 0.5, "end_seconds": 0.9},
        ]
        cues, transcript, matched = VoiceEngine._captions_from_word_boundaries("A strange result.", boundaries)
        self.assertTrue(matched)
        self.assertEqual(transcript.lower(), "a strange result.")
        self.assertEqual(cues[0]["timing_method"], "edge_tts_word_boundary")
        _, _, mismatch = VoiceEngine._captions_from_word_boundaries("A changed result.", boundaries)
        self.assertFalse(mismatch)

    def test_edge_tts_sentence_boundaries_produce_exact_aligned_cues(self):
        from src.voice import VoiceEngine

        sentence = "A small probe checks timing while a second clause tests readable captions."
        boundaries = [{
            "text": sentence,
            "start_seconds": 0.1,
            "end_seconds": 4.8,
            "event_type": "SentenceBoundary",
        }]
        cues, transcript, matched = VoiceEngine._captions_from_word_boundaries(sentence, boundaries)
        self.assertTrue(matched)
        self.assertEqual(transcript, sentence)
        self.assertGreater(len(cues), 1)
        self.assertTrue(all(cue["timing_method"] == "edge_tts_sentence_boundary" for cue in cues))
        self.assertAlmostEqual(cues[0]["start_seconds"], 0.1)
        self.assertAlmostEqual(cues[-1]["end_seconds"], 4.8)

    def test_thumbnail_dimensions_contrast_and_visual_detail_are_checked(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            good = Path(temp_dir) / "good.png"
            image = Image.new("RGB", (1280, 720))
            draw = ImageDraw.Draw(image)
            for y in range(720):
                color = (y % 256, (y * 3) % 256, (y * 7) % 256)
                draw.line((0, y, 1279, y), fill=color)
            draw.rectangle((100, 100, 700, 500), fill=(250, 160, 20))
            image.save(good)
            self.assertTrue(validate_thumbnail(good)["ok"])
            wrong_size = Path(temp_dir) / "wrong.png"
            Image.new("RGB", (640, 360), "white").save(wrong_size)
            failed = validate_thumbnail(wrong_size)
            self.assertFalse(failed["ok"])
            self.assertTrue(any("dimensions" in error for error in failed["errors"]))

    def test_short_thumbnail_fallback_has_portrait_visual_detail(self):
        from autonomous_publisher.metadata_studio import MetadataAndThumbnailStudio

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "short.png"
            studio = MetadataAndThumbnailStudio(
                config={"project": {"work_dir": temp_dir}, "thumbnail": {"use_ai_art": False}},
                llm_client=None,
            )
            studio.render_thumbnail("The Galaxy's Hidden Weight", path, format_type="short", badge_text="SHORT")
            result = validate_thumbnail(path, format_type="short")
            self.assertTrue(result["ok"], result["errors"])
            self.assertEqual(result["details"]["width"], 1080)
            self.assertEqual(result["details"]["height"], 1920)
            self.assertGreater(result["details"]["grayscale_entropy_bits"], 1.5)

    def test_scene_visual_claim_mapping_rejects_unrelated_visual(self):
        plan = sample_plan()
        plan["scenes"][1]["visual_brief"] = "A graphic about deep ocean tides and coastal reefs."
        plan["scenes"][1]["on_screen_text"] = "Ocean reefs"
        plan["scenes"][1]["narration"] = "This passage explains quantum processors and algorithmic networks."
        result = validate_scene_visual_alignment(plan)
        self.assertFalse(result["ok"])
        self.assertTrue(any("shared subject terms" in error for error in result["errors"]))

    def test_unknown_license_and_hash_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            media = Path(temp_dir) / "asset.jpg"
            media.write_bytes(b"not really a photo but a deterministic fixture")
            manifest = {
                "assets": [{
                    "asset_id": "asset-1", "scene_id": "1", "source_url": "https://example.org/asset",
                    "license_url": "https://example.org/license", "license_name": "Unknown terms",
                    "license_family": "unknown", "sha256": "0" * 64, "local_path": str(media),
                    "rights_status": "license_recorded", "creator": "Example",
                }]
            }
            result = validate_rights_manifest(manifest)
            self.assertFalse(result["ok"])
            self.assertTrue(any("unsupported/unknown" in error for error in result["errors"]))
            self.assertTrue(any("hash does not match" in error for error in result["errors"]))

    def test_broll_scene_without_manifest_record_is_rejected(self):
        plan = sample_plan()
        plan["scenes"][1]["visual_mode"] = "broll"
        result = validate_rights_manifest({"assets": []}, plan=plan)
        self.assertFalse(result["ok"])
        self.assertTrue(any("no rights-manifest asset" in error for error in result["errors"]))

    def test_long_visual_coverage_requires_verified_video_not_still_images(self):
        plan = sample_plan()
        for scene in plan["scenes"][:4]:
            scene["visual_mode"] = "broll"
        video_manifest = {"assets": [
            {"scene_id": str(index), "media_type": "video", "rights_status": "license_recorded"}
            for index in range(1, 5)
        ]}
        passing = validate_moving_footage_coverage(plan, video_manifest)
        self.assertTrue(passing["ok"], passing["errors"])
        self.assertEqual(passing["video_scene_count"], 4)

        still_manifest = {"assets": [
            {"scene_id": str(index), "media_type": "image", "rights_status": "license_recorded"}
            for index in range(1, 5)
        ]}
        failing = validate_moving_footage_coverage(plan, still_manifest)
        self.assertFalse(failing["ok"])
        self.assertEqual(failing["video_scene_count"], 0)

    def test_invalid_caption_package_blocks_content_gate(self):
        packet = sample_packet()
        plan = sample_plan(packet)
        with tempfile.TemporaryDirectory() as temp_dir:
            bad_srt = Path(temp_dir) / "bad.srt"
            bad_srt.write_text("1\n00:00:08,000 --> 00:00:03,000\nBad interval\n", encoding="utf-8")
            result = validate_content_package(plan, packet, {"assets": []}, bad_srt, expected_duration=80)
            self.assertFalse(result["ok"])
            self.assertTrue(any("subtitles:" in error for error in result["errors"]))
            self.assertFalse(result["checks"]["moving_footage_coverage"]["ok"])


class PublisherContentBlockTests(unittest.TestCase):
    def test_missing_package_blocks_before_metadata_and_network(self):
        from autonomous_publisher import social_publisher

        with tempfile.TemporaryDirectory() as temp_dir:
            video = Path(temp_dir) / "video.mp4"
            video.write_bytes(b"synthetic file fixture")
            publisher = social_publisher.SocialPublisher(
                {"project": {"work_dir": temp_dir}, "publishing": {"youtube_enabled": True, "facebook_enabled": True}},
                Path(temp_dir) / "queue",
            )
            passing_qc = {"ok": True, "errors": [], "details": {"duration_seconds": 600}}
            with patch.object(social_publisher, "validate_video", return_value=passing_qc), patch.object(
                social_publisher, "generate_youtube_metadata"
            ) as yt_metadata, patch.object(social_publisher, "generate_facebook_metadata") as fb_metadata, patch.object(
                social_publisher, "requests"
            ) as requests_mock:
                result = publisher.publish_asset({
                    "topic": "Evidence topic", "format": "long", "video_path": str(video),
                    "plan": sample_plan(),
                })
            self.assertEqual(result["youtube"]["status"], "blocked_quality")
            self.assertEqual(result["facebook"]["status"], "blocked_quality")
            self.assertFalse(result["content_quality_check"]["ok"])
            yt_metadata.assert_not_called()
            fb_metadata.assert_not_called()
            requests_mock.post.assert_not_called()


class FootageProvenanceTests(unittest.TestCase):
    def test_allowed_license_fetch_returns_sha256_and_creator_metadata(self):
        from src.footage import FootageFetcher

        with tempfile.TemporaryDirectory() as temp_dir:
            fetcher = FootageFetcher({"project": {"work_dir": temp_dir}, "footage": {"sources": ["pexels"]}})
            url = "https://videos.pexels.com/video-files/example.mp4"
            media = Path(temp_dir) / "verified.mp4"

            def fake_download(_url, ext, label):
                media.write_bytes(b"fixture media bytes")
                return str(media)

            fetcher._remember_asset(
                "pexels", url, "asset-123", "https://www.pexels.com/video/example/",
                "Pexels License", "https://www.pexels.com/license/", "pexels",
                creator="Photographer Name", attribution="https://www.pexels.com/@photographer/",
            )
            with patch.object(fetcher, "_search_source", return_value=[(url, ".mp4")]), patch.object(
                fetcher, "_download_media", side_effect=fake_download
            ):
                result = fetcher.fetch_media_with_provenance("documentary subject", media_type="video")
            self.assertIsNotNone(result)
            path, record = result
            self.assertEqual(record["license_family"], "pexels")
            self.assertEqual(record["media_type"], "video")
            self.assertEqual(record["creator"], "Photographer Name")
            self.assertEqual(len(record["sha256"]), 64)
            self.assertEqual(Path(path), media)

    def test_unknown_rights_candidate_is_not_downloaded(self):
        from src.footage import FootageFetcher

        with tempfile.TemporaryDirectory() as temp_dir:
            fetcher = FootageFetcher({"project": {"work_dir": temp_dir}, "footage": {"sources": ["nasa"]}})
            url = "https://images-assets.nasa.gov/image/example.jpg"
            fetcher._remember_asset("nasa", url, "NASA-1", "", "", "", "unknown")
            with patch.object(fetcher, "_search_source", return_value=[(url, ".jpg")]), patch.object(
                fetcher, "_download_media"
            ) as download:
                result = fetcher.fetch_media_with_provenance("planet surface", media_type="image")
            self.assertIsNone(result)
            download.assert_not_called()

    def test_wikimedia_overfetch_skips_unknown_restricted_and_unattributed_candidates(self):
        from src.footage import FootageFetcher

        with tempfile.TemporaryDirectory() as temp_dir:
            fetcher = FootageFetcher({
                "project": {"work_dir": temp_dir},
                "footage": {"sources": ["wikimedia"], "per_source_limit": 2},
            })
            accepted_url = "https://upload.wikimedia.org/commons/example-licensed.jpg"

            def page(page_id, title, url, license_name, license_url, artist=""):
                return {
                    "pageid": page_id,
                    "title": title,
                    "imageinfo": [{
                        "url": url,
                        "width": 1600,
                        "height": 900,
                        "extmetadata": {
                            "LicenseShortName": {"value": license_name},
                            "LicenseUrl": {"value": license_url},
                            "Artist": {"value": artist},
                        },
                    }],
                }

            response = Mock()
            response.status_code = 200
            response.json.return_value = {"query": {"pages": {
                "1": page(1, "File:unknown.jpg", "https://upload.wikimedia.org/commons/unknown.jpg", "Unknown", "", "Unknown creator"),
                "2": page(2, "File:noncommercial.jpg", "https://upload.wikimedia.org/commons/noncommercial.jpg", "CC BY-NC 4.0", "https://creativecommons.org/licenses/by-nc/4.0/", "Creator Name"),
                "3": page(3, "File:noderivatives.jpg", "https://upload.wikimedia.org/commons/noderivatives.jpg", "CC BY-ND 4.0", "https://creativecommons.org/licenses/by-nd/4.0/", "Creator Name"),
                "4": page(4, "File:unattributed.jpg", "https://upload.wikimedia.org/commons/unattributed.jpg", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
                "5": page(5, "File:licensed.jpg", accepted_url, "CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/", "<a>Creator Name</a>"),
            }}}

            with patch("src.footage.requests.get", return_value=response) as get:
                results = fetcher._search_wikimedia("Yellowstone wolf", "image")

        self.assertEqual(results, [(accepted_url, ".jpg")])
        self.assertEqual(fetcher._asset_metadata[accepted_url]["license_family"], "cc_by_sa")
        self.assertEqual(fetcher._asset_metadata[accepted_url]["creator"], "Creator Name")
        self.assertGreaterEqual(get.call_args.kwargs["params"]["gsrlimit"], 20)

    def test_manifest_license_detector_rejects_nc_and_nd_variants(self):
        from src.content_quality import _license_family

        self.assertEqual(_license_family({
            "license_name": "CC BY-NC 4.0",
            "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
        }), "unknown")
        self.assertEqual(_license_family({
            "license_name": "CC BY-ND 4.0",
            "license_url": "https://creativecommons.org/licenses/by-nd/4.0/",
        }), "unknown")


class ReserveContentBlockTests(unittest.TestCase):
    @staticmethod
    def _reserve_manager_class():
        drive_module = ModuleType("src.drive")
        drive_module.DriveManager = object
        with patch.dict(sys.modules, {"src.drive": drive_module}):
            module = importlib.import_module("src.reserve_manager")
        return module.ReserveManager

    def test_reserve_upload_without_content_package_is_blocked(self):
        ReserveManager = self._reserve_manager_class()
        with tempfile.TemporaryDirectory() as temp_dir:
            video = Path(temp_dir) / "video.mp4"
            video.write_bytes(b"synthetic file fixture")
            manager = object.__new__(ReserveManager)
            manager.enabled = True
            manager.config = {"documentary": {"min_duration_seconds": 480, "max_duration_seconds": 720}}
            manager.drive = SimpleNamespace(upload_file=lambda **kwargs: self.fail("Drive upload must be blocked"))
            with patch("src.reserve_manager.validate_video", return_value={"ok": True, "errors": [], "details": {"duration_seconds": 600}}):
                result = manager.add_to_reserve(str(video), metadata={})
            self.assertIsNone(result)

    def test_legacy_reserve_item_without_package_is_not_promoted(self):
        ReserveManager = self._reserve_manager_class()
        manager = object.__new__(ReserveManager)
        manager.enabled = True
        manager.state = {"items": [{"id": "legacy", "status": "ready"}]}
        manager.drive = SimpleNamespace(upload_file=lambda **kwargs: self.fail("Legacy reserve cannot be promoted"))
        manager._save_state = lambda: None
        with tempfile.TemporaryDirectory() as temp_dir:
            result = manager.deploy_from_reserve(temp_dir)
        self.assertIsNone(result)
        self.assertEqual(manager.state["items"][0]["status"], "blocked_quality")


class RealFfmpegShortExcerptTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/ffprobe unavailable")
    def test_extracts_vertical_captioned_excerpt_from_long_video(self):
        from autonomous_publisher.media_factory import MediaFactory

        class StudioStub:
            def build_package(self, plan, format_type, slot_index):
                return {"title": "Evidence sample Short", "description": "", "tags": []}

            def render_thumbnail(self, title, path, format_type, badge_text):
                image = Image.new("RGB", (1080, 1920))
                draw = ImageDraw.Draw(image)
                for y in range(1920):
                    draw.line((0, y, 1079, y), fill=(y % 256, (y * 3) % 256, (y * 7) % 256))
                draw.rectangle((100, 200, 900, 1500), fill=(240, 130, 30))
                image.save(path)

        packet = sample_packet()
        plan = {
            "title": "Evidence-led sample",
            "topic": "Sample topic",
            "hook": "A strange result appears before we know why.",
            "research_packet": packet,
            "claims": [{"claim_id": "C1", "text": "A precise source-backed claim for the excerpt scene.", "source_ids": ["SRC-1", "SRC-2"]}],
            "scenes": [{
                "scene_number": 4,
                "stage": "evidence",
                "visual_mode": "graphic",
                "visual_type": "board_sketch",
                "visual_brief": "A graphic showing the strange measurement result and how researchers interpret it.",
                "duration_seconds": 25,
                "narration": "A strange measurement changed how researchers understood the process.",
                "claim_ids": ["C1"],
                "visual_claim_ids": ["C1"],
                "on_screen_text": "Evidence",
            }],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            long_video = root / "long.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=10:duration=25",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=25",
                "-vf", "drawtext=text='SOURCE_CAPTION':fontcolor=white:fontsize=24:x=20:y=300",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-shortest", str(long_video),
            ], check=True, capture_output=True, timeout=90)
            source_manifest = root / "source_assets.json"
            source_manifest.write_text(json.dumps({"assets": []}), encoding="utf-8")
            voice_manifest = root / "long_voice_manifest.json"
            voice_manifest.write_text(json.dumps({"scenes": [{
                "scene_id": "4",
                "boundary_transcript": "A strange measurement changed how researchers understood the process.",
                "alignment_mode": "edge_tts_word_boundary",
                "cues": [],
            }]}), encoding="utf-8")
            factory = object.__new__(MediaFactory)
            factory.stage_dir = root / "out"
            factory.stage_dir.mkdir()
            factory.studio = StudioStub()
            factory.fps = 30
            factory.vcodec = "libx264"
            factory.acodec = "aac"
            factory.crf = 30
            factory.preset = "ultrafast"
            factory.config = {"documentary": {"min_duration_seconds": 480, "max_duration_seconds": 720}}
            render_commands = []
            actual_run = subprocess.run

            def record_run(command, *args, **kwargs):
                render_commands.append(command)
                return actual_run(command, *args, **kwargs)

            with patch("autonomous_publisher.media_factory.subprocess.run", side_effect=record_run):
                built = factory.build_short_from_long({
                    "video_path": str(long_video),
                    "rights_manifest_path": str(source_manifest),
                    "voice_manifest_path": str(voice_manifest),
                    "timeline": [{
                        "scene_number": "4", "stage": "evidence", "start_seconds": 0.0,
                        "end_seconds": 25.0, "duration_seconds": 25.0,
                    }],
                }, plan, stem="test", slot_index=1)
            self.assertTrue(Path(built["video_path"]).is_file())
            self.assertTrue(Path(built["subtitle_path"]).is_file())
            self.assertTrue(built["content_qc"]["ok"], built["content_qc"]["errors"])
            self.assertTrue(render_commands)
            self.assertFalse(any("subtitles=" in str(arg) for command in render_commands for arg in command))
            probe = subprocess.run([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                "-of", "csv=s=x:p=0", built["video_path"],
            ], check=True, capture_output=True, text=True)
            self.assertEqual(probe.stdout.strip(), "1080x1920")


if __name__ == "__main__":
    unittest.main()

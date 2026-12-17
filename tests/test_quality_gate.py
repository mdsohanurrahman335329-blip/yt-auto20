import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.quality_gate import validate_video


class NarrationFailureTests(unittest.TestCase):
    def test_primary_renderer_does_not_replace_failed_voice_with_silence(self):
        from src.renderer import DocumentaryRenderer

        renderer = object.__new__(DocumentaryRenderer)
        renderer.voice_engine = None
        with tempfile.TemporaryDirectory() as temp_dir, patch("src.renderer.shutil.which", return_value=None):
            audio_path, _ = renderer._synthesize_scene_audio("Narration text", Path(temp_dir) / "scene.mp3", 12.0)
        self.assertIsNone(audio_path)

    def test_autonomous_factory_does_not_replace_failed_voice_with_silence(self):
        from autonomous_publisher.media_factory import MediaFactory

        factory = object.__new__(MediaFactory)
        factory.voice = None
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "autonomous_publisher.media_factory.shutil.which", return_value=None
        ):
            audio_path, _ = factory._synth_voice("Narration text", Path(temp_dir) / "scene.mp3", 12.0)
        self.assertIsNone(audio_path)


class QualityGateTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.video_path = Path(self.temp_dir.name) / "sample.mp4"
        self.video_path.write_bytes(b"x" * 4096)

    def _run_probe_and_audio(self, duration=42.0, width=1080, height=1920, max_volume="-18.0"):
        payload = {
            "format": {"duration": str(duration), "format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": width, "height": height},
                {"codec_type": "audio", "codec_name": "aac"},
            ],
        }

        def fake_run(command, **kwargs):
            if str(command[0]).endswith("ffprobe"):
                return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr=f"[Parsed_volumedetect] max_volume: {max_volume} dB")

        return patch("src.quality_gate.shutil.which", side_effect=lambda name: f"/mock/{name}"), patch(
            "src.quality_gate.subprocess.run", side_effect=fake_run
        )

    def test_valid_short_passes_technical_gate(self):
        which_patch, run_patch = self._run_probe_and_audio()
        with which_patch, run_patch:
            result = validate_video(str(self.video_path), profile="short")
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["details"]["profile"], "short")
        self.assertEqual(result["details"]["audio_codec"], "aac")

    def test_silent_video_fails_closed(self):
        which_patch, run_patch = self._run_probe_and_audio(max_volume="-inf")
        with which_patch, run_patch:
            result = validate_video(str(self.video_path), profile="short")
        self.assertFalse(result["ok"])
        self.assertIn("audio stream is silent", result["errors"])

    def test_landscape_file_cannot_pass_short_profile(self):
        which_patch, run_patch = self._run_probe_and_audio(width=1920, height=1080)
        with which_patch, run_patch:
            result = validate_video(str(self.video_path), profile="short")
        self.assertFalse(result["ok"])
        self.assertTrue(any("portrait" in error for error in result["errors"]))

    def test_out_of_range_duration_fails(self):
        which_patch, run_patch = self._run_probe_and_audio(duration=5.0)
        with which_patch, run_patch:
            result = validate_video(str(self.video_path), profile="short")
        self.assertFalse(result["ok"])
        self.assertTrue(any("outside" in error for error in result["errors"]))

    def test_missing_file_fails_without_external_probe(self):
        with patch("src.quality_gate.subprocess.run") as run_mock:
            result = validate_video(str(Path(self.temp_dir.name) / "missing.mp4"), profile="short")
        self.assertFalse(result["ok"])
        run_mock.assert_not_called()


class PublisherGateTests(unittest.TestCase):
    def test_bad_quality_blocks_before_metadata_or_network(self):
        from autonomous_publisher import social_publisher

        with tempfile.TemporaryDirectory() as temp_dir:
            video = Path(temp_dir) / "bad.mp4"
            video.write_bytes(b"x" * 4096)
            config = {
                "project": {"work_dir": temp_dir},
                "publishing": {"youtube_enabled": True, "facebook_enabled": True},
            }
            publisher = social_publisher.SocialPublisher(config, Path(temp_dir) / "queue")
            failed_qc = {"ok": False, "errors": ["audio stream is silent"], "details": {}}
            with patch.object(social_publisher, "validate_video", return_value=failed_qc), patch.object(
                social_publisher, "generate_youtube_metadata"
            ) as yt_metadata, patch.object(social_publisher, "generate_facebook_metadata") as fb_metadata, patch.object(
                social_publisher, "requests"
            ) as requests_mock:
                result = publisher.publish_asset({"topic": "test", "format": "short", "video_path": str(video)})

            self.assertEqual(result["youtube"]["status"], "blocked_quality")
            self.assertEqual(result["facebook"]["status"], "blocked_quality")
            yt_metadata.assert_not_called()
            fb_metadata.assert_not_called()
            requests_mock.post.assert_not_called()
            self.assertTrue(publisher.outbox_log.exists())

    def test_public_upload_requires_explicit_approval_flag(self):
        from autonomous_publisher.social_publisher import SocialPublisher

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(os.environ, {"ENABLE_PUBLIC_PUBLISHING": ""}):
            publisher = SocialPublisher(
                {"project": {"work_dir": temp_dir}, "publishing": {"youtube_enabled": True}},
                Path(temp_dir) / "queue",
            )
            with patch("autonomous_publisher.social_publisher.requests") as requests_mock:
                result = publisher._publish_youtube_video(
                    video_path="video.mp4", title="Test", description="", tags=[], thumb_path=""
                )
            self.assertEqual(result["status"], "blocked_approval")
            requests_mock.post.assert_not_called()

    def test_ambiguous_facebook_upload_is_not_retried(self):
        from autonomous_publisher import social_publisher

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            os.environ,
            {
                "ENABLE_PUBLIC_PUBLISHING": "true",
                "FB_PAGE_ID": "test-page",
                "FB_PAGE_ACCESS_TOKEN": "test-token",
            },
        ):
            video = Path(temp_dir) / "test.mp4"
            video.write_bytes(b"x" * 4096)
            publisher = social_publisher.SocialPublisher(
                {"project": {"work_dir": temp_dir}, "publishing": {"facebook_enabled": True}},
                Path(temp_dir) / "queue",
            )
            requests_mock = SimpleNamespace(post=Mock(side_effect=ConnectionResetError("connection reset")))
            with patch.object(social_publisher, "requests", requests_mock):
                first = publisher._publish_facebook_video(str(video), "Test title", "", is_short=False)
                second = publisher._publish_facebook_video(str(video), "Test title", "", is_short=False)
            self.assertEqual(first["status"], "unknown_outcome")
            self.assertEqual(second["status"], "unknown_outcome")
            requests_mock.post.assert_called_once()


class WorkflowSafetyTests(unittest.TestCase):
    def test_topic_is_passed_through_environment_not_shell_expression(self):
        workflow = Path(__file__).parents[1] / ".github" / "workflows" / "auto_docu.yml"
        content = workflow.read_text(encoding="utf-8")
        command_block = content.split("      - name: Run yt-auto20 pipeline", 1)[1]
        self.assertIn("REQUESTED_TOPIC: ${{ inputs.topic }}", command_block)
        run_section = command_block.split("        run: |", 1)[1].split("      - name:", 1)[0]
        self.assertNotIn("${{ inputs.topic }}", run_section)
        self.assertIn('python main.py --topic="$REQUESTED_TOPIC"', run_section)
        self.assertIn('ENABLE_PUBLIC_PUBLISHING: "false"', command_block)


if __name__ == "__main__":
    unittest.main()

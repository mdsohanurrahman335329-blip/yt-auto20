import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.quality_gate import _visual_scan, validate_video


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


class CompositionRegressionTests(unittest.TestCase):
    def test_graphic_card_lines_wrap_to_the_available_pixel_width(self):
        from PIL import Image, ImageDraw, ImageFont
        from src.renderer import DocumentaryRenderer

        draw = ImageDraw.Draw(Image.new("RGB", (1280, 720)))
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
        text = "A long galaxy-rotation headline and explanatory text that must remain inside the rendered frame"
        lines = DocumentaryRenderer._wrap_text_by_pixels(draw, text, font, 1060)
        self.assertGreater(len(lines), 1)
        self.assertTrue(all(draw.textbbox((0, 0), line, font=font)[2] <= 1060 for line in lines))

    def test_portrait_short_composition_keeps_full_landscape_frame(self):
        from autonomous_publisher.media_factory import MediaFactory

        expression = MediaFactory._portrait_composite_filter(30)
        self.assertIn("[0:v]split=2[background][foreground]", expression)
        self.assertIn("boxblur=24:12", expression)
        self.assertIn("force_original_aspect_ratio=decrease[foreground_fit]", expression)
        self.assertIn("overlay=(W-w)/2:(H-h)/2", expression)
        self.assertEqual(expression.count("crop=1080:1920"), 1)  # Background only; foreground remains uncropped.

    def test_subtitle_filters_use_the_native_video_canvas(self):
        from src.renderer import DocumentaryRenderer

        renderer = object.__new__(DocumentaryRenderer)
        renderer.width = 1280
        renderer.height = 720
        long_filter = renderer._subtitle_filter("captions.srt")
        self.assertIn("original_size=1280x720", long_filter)


class StageAwareAudioTests(unittest.TestCase):
    def test_hook_is_more_tense_than_payoff_for_same_topic(self):
        from src.voice import VoiceEngine

        hook = VoiceEngine.select_sound_profile("a general research finding", stage="hook")
        payoff = VoiceEngine.select_sound_profile("a general research finding", stage="payoff")
        self.assertEqual(hook["name"], payoff["name"])
        self.assertGreater(hook["pulse_hz"], payoff["pulse_hz"])
        self.assertGreater(hook["noise_vol"], payoff["noise_vol"])
        self.assertGreater(payoff["pad_vol"], hook["pad_vol"])

    def test_renderer_passes_stage_and_keeps_sound_profile_metadata(self):
        from src.renderer import DocumentaryRenderer

        with tempfile.TemporaryDirectory() as temp_dir:
            audio = Path(temp_dir) / "narration.wav"
            audio.write_bytes(b"x" * 1024)
            engine = Mock()
            engine.synthesize.return_value = {
                "audio_path": str(audio), "duration_seconds": 7.0,
                "sound_profile": "science_tech", "alignment_mode": "estimated",
            }
            renderer = object.__new__(DocumentaryRenderer)
            renderer.voice_engine = engine
            renderer._last_voice_meta = {}
            path, duration = renderer._synthesize_scene_audio(
                "Narration text", audio, 6.0, stage="payoff"
            )
            engine.synthesize.assert_called_once_with("Narration text", str(audio), stage="payoff")
            self.assertEqual(path, str(audio))
            self.assertGreaterEqual(duration, 6.0)
            self.assertEqual(renderer._last_voice_meta["sound_profile"], "science_tech")


class BrollFallbackTests(unittest.TestCase):
    def test_missing_scene_clip_aborts_instead_of_producing_partial_documentary(self):
        from src.renderer import DocumentaryRenderer

        with tempfile.TemporaryDirectory() as temp_dir:
            renderer = object.__new__(DocumentaryRenderer)
            renderer.build_dir = Path(temp_dir)
            renderer.max_scene_sec = 60
            renderer._last_voice_meta = {}
            renderer._synthesize_scene_audio = Mock(return_value=(str(Path(temp_dir) / "voice.mp3"), 12.0))
            renderer._build_scene_clip = Mock(return_value=None)
            with self.assertRaisesRegex(RuntimeError, "refusing to omit it"):
                renderer.render_documentary({"scenes": [{"narration": "A documented finding changes the explanation.", "duration_seconds": 12}]})

    def test_failed_broll_encode_does_not_fall_back_to_graphic_card(self):
        from src.renderer import DocumentaryRenderer

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            media = root / "licensed.mp4"
            media.write_bytes(b"synthetic video fixture")
            renderer = object.__new__(DocumentaryRenderer)
            renderer.build_dir = root
            renderer.footage = SimpleNamespace(fetch_media_with_provenance=lambda **kwargs: (
                str(media), {"asset_id": "asset-1", "license_family": "pexels"}
            ))
            renderer.asset_records = []
            renderer.width = 1280
            renderer.height = 720
            renderer.fps = 10
            renderer.video_codec = "libx264"
            renderer.audio_codec = "aac"
            renderer.preset = "ultrafast"
            renderer.crf = 28
            renderer.timeout_sec = 30
            renderer.cinematic_grade_enabled = False
            renderer.enable_captions = False
            renderer._create_graphic_slide = Mock(return_value=str(root / "fallback.png"))
            scene = {"scene_number": 1, "visual_mode": "broll", "footage_query": "verified subject footage"}
            with patch("src.renderer.shutil.which", return_value="/mock/ffmpeg"), patch(
                "src.renderer.subprocess.run", side_effect=subprocess.CalledProcessError(1, ["ffmpeg"])
            ):
                result = renderer._build_scene_clip(scene, 1, None, 5.0)

            self.assertIsNone(result)
            renderer._create_graphic_slide.assert_not_called()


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


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/ffprobe unavailable")
class RealFfmpegVisualDefectTests(unittest.TestCase):
    def _make_clip(self, root, name, source, duration):
        path = Path(root) / name
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", f"{source}:rate=10:duration={duration}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path),
        ], check=True, capture_output=True, timeout=60)
        return path

    def test_black_interval_is_reported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clip = self._make_clip(temp_dir, "black.mp4", "color=c=black:size=160x90", 3)
            result = _visual_scan(clip, 3.0, {"quality_control": {"visual_scan": {
                "enabled": True, "sample_fps": 2, "scale_width": 160,
                "black_min_seconds": 1.0, "black_pixel_threshold": 0.1,
                "freeze_min_seconds": 8.0,
            }}})
            self.assertFalse(result["ok"])
            self.assertTrue(any("black-frame" in error for error in result["errors"]), result)

    def test_frozen_nonblack_interval_is_reported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clip = self._make_clip(temp_dir, "frozen.mp4", "color=c=blue:size=160x90", 4)
            result = _visual_scan(clip, 4.0, {"quality_control": {"visual_scan": {
                "enabled": True, "sample_fps": 2, "scale_width": 160,
                "black_min_seconds": 1.0, "black_pixel_threshold": 0.1,
                "freeze_min_seconds": 2.0,
            }}})
            self.assertFalse(result["ok"])
            self.assertTrue(any("frozen-frame" in error for error in result["errors"]), result)

    def test_corrupt_video_fails_decode_scan(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            corrupt = Path(temp_dir) / "corrupt.mp4"
            corrupt.write_bytes(b"not-an-mp4" * 1024)
            result = _visual_scan(corrupt, 5.0, {"quality_control": {"visual_scan": {"enabled": True}}})
            self.assertFalse(result["ok"])
            self.assertTrue(any("undecodable/corrupt" in error for error in result["errors"]), result)

    def test_generated_soundscape_mix_has_digital_headroom(self):
        from src.voice import SOUND_PROFILES, VoiceEngine

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "voice.wav"
            mixed = root / "mixed.wav"
            subprocess.run([
                "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=220:duration=4:sample_rate=44100",
                "-c:a", "pcm_s16le", str(source),
            ], check=True, capture_output=True, timeout=30)
            engine = VoiceEngine({"project": {"work_dir": temp_dir}, "voice": {"sample_rate": 44100}})
            self.assertTrue(engine._mix_soundscape_wav(source, mixed, SOUND_PROFILES[0]))
            analysis = subprocess.run([
                "ffmpeg", "-hide_banner", "-i", str(mixed), "-af", "volumedetect", "-f", "null", "-",
            ], capture_output=True, text=True, timeout=30)
            import re
            match = re.search(r"max_volume:\s*(-?[\d.]+) dB", analysis.stderr)
            self.assertIsNotNone(match, analysis.stderr)
            self.assertLess(float(match.group(1)), -0.1)

    def test_renderer_keeps_still_graphics_moving_without_freeze(self):
        from src.renderer import DocumentaryRenderer, _probe_media_duration

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = {
                "project": {"work_dir": temp_dir},
                "render": {
                    "output_width": 1280, "output_height": 720, "fps": 10,
                    "video_codec": "libx264", "audio_codec": "aac", "crf": 28,
                    "preset": "ultrafast", "cinematic_grade_enabled": True,
                },
                "quality_control": {"visual_scan": {
                    "enabled": True, "sample_fps": 2, "scale_width": 320,
                    "black_min_seconds": 1.0, "black_pixel_threshold": 0.1,
                    "freeze_min_seconds": 4.0, "freeze_noise_db": "-50dB",
                }},
            }
            audio = root / "tone.wav"
            subprocess.run([
                "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=220:duration=12:sample_rate=44100",
                "-c:a", "pcm_s16le", str(audio),
            ], check=True, capture_output=True, timeout=30)
            renderer = DocumentaryRenderer(config)
            scene = {
                "visual_mode": "graphic", "visual_type": "board_sketch", "stage": "evidence",
                "on_screen_text": "Observed motion", "board_lines": [
                    "Galaxy rotation curve", "Visible stellar disk", "Outer stars and gravity",
                ],
            }
            clip = renderer._build_scene_clip(scene, 1, str(audio), 12.0)
            self.assertTrue(clip and Path(clip).is_file())
            scan = _visual_scan(Path(clip), _probe_media_duration(clip), config)
            self.assertTrue(scan["ok"], scan)

    def test_transition_assembly_limits_encoded_audio_peaks(self):
        from src.renderer import DocumentaryRenderer
        import re

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            clips = []
            for index, color in enumerate(("navy", "orange")):
                clip = root / f"loud{index}.mp4"
                subprocess.run([
                    "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c={color}:size=320x180:rate=10:duration=2",
                    "-f", "lavfi", "-i", "sine=frequency=220:duration=2:sample_rate=44100,volume=8",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(clip),
                ], check=True, capture_output=True, timeout=45)
                clips.append(str(clip))
            renderer = object.__new__(DocumentaryRenderer)
            renderer.transition_seconds = 0.25
            renderer.video_codec = "libx264"
            renderer.audio_codec = "aac"
            renderer.preset = "ultrafast"
            renderer.crf = 30
            output = root / "limited.mp4"
            self.assertTrue(renderer._assemble_transition_clips(clips, output))
            analysis = subprocess.run([
                "ffmpeg", "-hide_banner", "-i", str(output), "-map", "0:a:0",
                "-af", "volumedetect", "-f", "null", "-",
            ], capture_output=True, text=True, timeout=60)
            match = re.search(r"max_volume:\s*(-?[\d.]+) dB", analysis.stderr)
            self.assertIsNotNone(match, analysis.stderr)
            self.assertLess(float(match.group(1)), -1.5, analysis.stderr)

    def test_renderer_fadeblack_transition_assembles_matching_video_and_audio(self):
        from src.renderer import DocumentaryRenderer, _probe_media_duration

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            clips = []
            for index, color in enumerate(("navy", "orange")):
                clip = root / f"clip{index}.mp4"
                subprocess.run([
                    "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c={color}:size=320x180:rate=10:duration=2",
                    "-f", "lavfi", "-i", "sine=frequency={}:duration=2:sample_rate=44100".format(220 + index * 110),
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(clip),
                ], check=True, capture_output=True, timeout=45)
                clips.append(str(clip))
            renderer = object.__new__(DocumentaryRenderer)
            renderer.transition_seconds = 0.25
            renderer.video_codec = "libx264"
            renderer.audio_codec = "aac"
            renderer.preset = "ultrafast"
            renderer.crf = 30
            output = root / "transition.mp4"
            self.assertTrue(renderer._assemble_transition_clips(clips, output))
            duration = _probe_media_duration(str(output), fallback=0)
            self.assertGreater(duration, 3.6)
            self.assertLess(duration, 3.9)
            probe = subprocess.run([
                "ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(output),
            ], check=True, capture_output=True, text=True)
            self.assertIn("video", probe.stdout)
            self.assertIn("audio", probe.stdout)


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

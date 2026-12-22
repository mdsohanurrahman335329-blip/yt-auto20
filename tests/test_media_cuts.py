"""Tests for the multi-cut visual planner and camera-move rendering."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from autonomous_publisher.media_factory import MediaFactory
from autonomous_publisher.retention_brain import RetentionBrain

NARRATION = (
    "In the spring of 1943, a body washed ashore on the Spanish coast. "
    "It carried papers that were never meant to be found by the wrong people. "
    "British planners had spent months inventing a man who never lived, down to the ticket stubs in his pockets. "
    "Within days, German intelligence was reading every line. "
    "What they believed next would shape the invasion of Sicily, and thousands of lives."
)


def _factory(tmp: Path, cut_seconds: float = 6.0) -> MediaFactory:
    config = {
        "project": {"work_dir": str(tmp)},
        "render": {"fps": 30, "crf": 28, "preset": "ultrafast"},
        "footage": {"target_cut_seconds": cut_seconds},
    }
    return MediaFactory(config, tmp, RetentionBrain(tmp / "state"), None)  # studio is not needed here


class PlanCutsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_cuts_add_up_exactly_and_respect_target_length(self):
        factory = _factory(self.tmp)
        for duration in (12.0, 27.5, 41.0, 58.3):
            cuts = factory._plan_cuts(NARRATION, duration)
            self.assertAlmostEqual(sum(d for _, d in cuts), duration, places=2)
            self.assertTrue(all(d >= 1.0 for _, d in cuts))
            self.assertLessEqual(len(cuts), max(1, int(duration // 2.5)))
            if duration >= 24:
                self.assertGreaterEqual(len(cuts), 3, "long scenes must be cut more than the old two halves")
            self.assertEqual(" ".join(t for t, _ in cuts).split(), NARRATION.split())

    def test_short_scene_is_a_single_cut(self):
        cuts = _factory(self.tmp)._plan_cuts("One short sentence.", 5.0)
        self.assertEqual(len(cuts), 1)

    def test_target_cut_seconds_is_clamped(self):
        self.assertEqual(_factory(self.tmp, cut_seconds=0.5).target_cut_seconds, 3.0)
        self.assertEqual(_factory(self.tmp, cut_seconds=99).target_cut_seconds, 15.0)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
class CameraMoveRenderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_every_camera_variant_renders_the_requested_duration(self):
        from PIL import Image, ImageDraw

        image = self.tmp / "photo.png"
        img = Image.new("RGB", (1600, 900), (80, 70, 60))
        draw = ImageDraw.Draw(img)
        for x in range(0, 1600, 80):
            draw.rectangle((x, 100, x + 40, 800), fill=(180, 160, 120))
        img.save(image)
        factory = _factory(self.tmp)
        for variant in range(4):
            out = self.tmp / f"v{variant}.mp4"
            scene = {"visual_mode": "broll", "on_screen_text": "Spain, 1943" if variant == 0 else "", "_cut_variant": variant}
            self.assertTrue(factory._render_clip_with_motion(str(image), scene, None, 2.0, out, 1280, 720))
            probe = json.loads(
                subprocess.run(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(out)],
                    capture_output=True, text=True, check=True,
                ).stdout
            )
            self.assertAlmostEqual(float(probe["format"]["duration"]), 2.0, delta=0.15)


if __name__ == "__main__":
    unittest.main()

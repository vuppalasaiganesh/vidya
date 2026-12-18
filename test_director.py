"""Tests for director.py: prompt mistake fixing, visual QA image gen, and 12s story-consistent videos."""
from io import BytesIO
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np
from PIL import Image

from artwork import Artist
import director
from senses import LocalVideoGen, Senses


def _make_png(arr):
    buf = BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _textured_image(size=(128, 128), base=(60, 110, 170)):
    h, w = size[1], size[0]
    y, x = np.mgrid[0:h, 0:w]
    checker = (((x // 8) + (y // 8)) % 2) * 80
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(base[0] + checker + (x * 40 // w), 0, 255)
    arr[:, :, 1] = np.clip(base[1] + (80 - checker) + (y * 40 // h), 0, 255)
    arr[:, :, 2] = np.clip(base[2] + checker // 2, 0, 255)
    return arr


def _write_wav(path, seconds, rate=24000):
    n = int(seconds * rate)
    tone = (np.sin(np.linspace(0, 40 * np.pi * seconds, n, dtype=np.float32)) * 0.25 * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(tone.tobytes())


class PromptIntelligenceChecks(unittest.TestCase):
    def test_fixes_spelling_word_splits_grammar_and_wording(self):
        messy = (
            "imporve it more supporting videos upto 12 seconds maintianing story and consistancy "
            "using analyzing an dunderstanding powerfull engine and fix that pelling wording grammer"
        )
        info = director.analyze_prompt(messy)
        self.assertTrue(info["changed"])
        fixed = info["corrected"]
        for expected in (
            "improve", "up to", "maintaining", "consistency",
            "and understanding", "powerful", "spelling", "grammar",
        ):
            self.assertIn(expected, fixed)
        kinds = {f["kind"] for f in info["fixes"]}
        self.assertTrue({"spelling", "word_split"} <= kinds)

    def test_articles_duplicates_contractions_and_subject_verb(self):
        res = director.analyze_prompt(
            "the the red fox saw a orange elephant on an mountain in a hour near a university and they was happy but it dont stop"
        )
        c = res["corrected"]
        self.assertNotIn("the the", c)
        self.assertIn("an orange elephant", c)
        self.assertIn("a mountain", c)
        self.assertIn("an hour", c)
        self.assertIn("a university", c)
        self.assertIn("they were happy", c)
        self.assertIn("it doesn't stop", c)

    def test_preserves_code_paths_urls_and_foreign_words(self):
        raw = "Check `maintianing_fn()` in /tmp/grammer.py and https://example.com/pelling then say Bonjour"
        res = director.analyze_prompt(raw)
        self.assertIn("`maintianing_fn()`", res["corrected"])
        self.assertIn("/tmp/grammer.py", res["corrected"])
        self.assertIn("https://example.com/pelling", res["corrected"])
        self.assertIn("Bonjour", res["corrected"])

    def test_misspelled_blocked_prompts_still_refused(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        s = Senses([tmp], out=tmp / "out")
        self.assertIn("Refused", s.draw("make a deepfke of a celebrity"))
        self.assertIn("Refused", s.generate_video("make a deepfke of a president", seconds=4))


class VisualQAAndImageGenChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_visual_spec_respects_medium_and_char_limits(self):
        spec = director.build_visual_spec("a watercolr portriat of a astronaut in a forrest")
        self.assertIn("watercolor portrait of an astronaut in a forest", spec["corrected"])
        self.assertNotIn("photorealistic", spec["enhanced"].lower())
        self.assertLessEqual(len(spec["enhanced"]), 580)
        self.assertIn("extra fingers", spec["negative_prompt"])

    def test_analyze_image_and_closed_loop_retry_in_draw(self):
        dark_png = _make_png(np.zeros((128, 128, 3), dtype=np.uint8))
        good_png = _make_png(_textured_image((128, 128)))
        qa_dark = director.analyze_image(dark_png)
        qa_good = director.analyze_image(good_png)
        self.assertFalse(qa_dark["ok"])
        self.assertIn("underexposed", qa_dark["issues"])
        self.assertTrue(qa_good["ok"])
        self.assertGreater(qa_good["score"], qa_dark["score"])

        # VLM semantic critique catches mismatch
        fake_media = SimpleNamespace(
            vision="local",
            describe=lambda raw, q, limit=80: {"text": "The image is blank and missing the requested red fox."},
        )
        qa_vlm = director.analyze_image(good_png, spec={"corrected": "a red fox"}, media=fake_media)
        self.assertIn("semantic_mismatch", qa_vlm["issues"])

        # Closed-loop Senses.draw retries blank attempt 1 and saves high-scoring attempt 2 with PNG metadata
        renders = []
        class RetryPainter:
            def render(self, prompt, width=768, height=768, seed=None, negative_prompt=None):
                renders.append((prompt, seed, negative_prompt))
                return dark_png if len(renders) == 1 else good_png

        s = Senses([self.tmp], painter=RetryPainter(), out=self.tmp / "out")
        res = s.draw("a cinamatic sunrize over mountians", width=128, height=128, seed=10)
        self.assertTrue(res.startswith("Saved image to "))
        self.assertEqual(len(renders), 2)
        self.assertIn("cinematic sunrise over mountains", renders[0][0])
        self.assertEqual(renders[1][1], 107)  # deterministic retry seed offset
        saved = Path(res.removeprefix("Saved image to "))
        with Image.open(saved) as im:
            self.assertIn("cinematic sunrise over mountains", im.info.get("CorrectedPrompt", ""))
            self.assertGreaterEqual(float(im.info.get("QualityScore", "0")), 0.55)

    def test_artist_polishes_prompt_and_respects_safety(self):
        folder = self.tmp / "sd"
        folder.mkdir()
        (folder / "model_index.json").write_text("{}")
        artist = Artist(folder, SimpleNamespace(type="cpu"))
        seen_prompts = []
        class FakePipe:
            safety_checker = object()
            def __call__(self, prompt, **kw):
                seen_prompts.append((prompt, kw.get("negative_prompt")))
                return SimpleNamespace(
                    images=[Image.fromarray(_textured_image((64, 64)), mode="RGB")],
                    nsfw_content_detected=[False],
                )
        artist.pipeline = FakePipe()
        with self.assertRaises(ValueError):
            artist.render("a deepfke of someone", width=256, height=256)
        png = artist.render("a beautifull mountian lake", width=256, height=256)
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertIn("beautiful mountain lake", seen_prompts[0][0])
        self.assertTrue(seen_prompts[0][1])


class StoryConsistentVideoChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_plan_story_up_to_12s_continuity_anchors(self):
        p12 = director.plan_story(
            "a red fox in a snowy forrest then crossing a frozen stream finally resting under northern lights",
            seconds=20, seed=42, narration="a powerfull stroy about a fox",
        )
        self.assertEqual(p12["seconds"], 12)  # clamped to MAX_VIDEO_SECONDS = 12
        self.assertEqual([s["seconds"] for s in p12["shots"]], [4, 4, 4])
        self.assertIn("powerful story", p12["narration"])
        for shot in p12["shots"]:
            self.assertIn("red fox", shot["prompt"].lower())
            self.assertIn(p12["style_anchor"], shot["prompt"])
        self.assertEqual([s["seconds"] for s in director.plan_story("ocean waves", seconds=8)["shots"]], [4, 4])
        self.assertEqual([s["seconds"] for s in director.plan_story("ocean waves", seconds=4)["shots"]], [4])

    def test_color_palette_matching_and_blend_frames(self):
        ref = _textured_image((64, 64), base=(140, 120, 80))
        shifted = _textured_image((64, 64), base=(20, 30, 180))
        matched = director.match_color_palette(shifted, ref, strength=0.8)
        self.assertLess(abs(float(matched.mean()) - float(ref.mean())), abs(float(shifted.mean()) - float(ref.mean())))
        s1 = [np.full((32, 32, 3), 20, dtype=np.uint8) for _ in range(12)]
        s2 = [np.full((32, 32, 3), 220, dtype=np.uint8) for _ in range(12)]
        blended = director.blend_frames([s1, s2], overlap=4)
        self.assertEqual(len(blended), 20)
        # Transition frame should be smoothly mid-way between 20 and 220.
        mid_val = float(blended[9].mean())
        self.assertGreater(mid_val, 50)
        self.assertLess(mid_val, 190)

    def test_local_video_gen_render_story_chains_last_frame(self):
        vg = LocalVideoGen(self.tmp / "wan", device="cpu")
        story = director.plan_story("a fox in snow then running finally resting", seconds=12, seed=5)
        calls = []
        def fake_gen(prompt, seconds=4, fps=16, image=None, width=768, height=512, seed=None, steps=None):
            calls.append(dict(prompt=prompt, seconds=seconds, has_image=image is not None, seed=seed))
            base = (60 + len(calls) * 30, 90, 120)
            return [_textured_image((64, 64), base=base) for _ in range(12)]

        encoded = []
        with patch.object(vg, "_generate_frames", side_effect=fake_gen), \
             patch("senses.encode_frames_mp4", side_effect=lambda frames, out, fps, audio_file=None: (encoded.append(len(frames)), Path(out).write_bytes(b"MP4"))[1]):
            s = Senses([self.tmp], video_gen=vg, out=self.tmp / "out")
            res = s.generate_video("a fox in snow then running finally resting", seconds=12, fps=12, width=256, height=128, seed=5)
        self.assertTrue(res.startswith("Saved generated video to "))
        self.assertEqual(len(calls), 3)
        self.assertFalse(calls[0]["has_image"])
        self.assertTrue(calls[1]["has_image"])  # chained from Shot 0 last frame
        self.assertTrue(calls[2]["has_image"])  # chained from Shot 1 last frame
        self.assertGreater(encoded[0], 24)

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_12s_consistent_storyboard_video_and_over_12s_narration_fit(self):
        drawn = []
        class MultiShotPainter:
            def render(self, prompt, width=768, height=512, seed=None, negative_prompt=None):
                drawn.append((prompt, seed))
                bases = [(50, 100, 160), (90, 110, 140), (70, 120, 170)]
                return _make_png(_textured_image((width, height), base=bases[(len(drawn) - 1) % 3]))

        out_dir = self.tmp / "out"
        s = Senses([self.tmp], painter=MultiShotPainter(), out=out_dir)
        speak_calls = []
        def fake_speak(text, voice=None, play=False, speed=1.0):
            speak_calls.append((text, speed))
            p = out_dir / f"narr-{len(speak_calls)}.wav"
            # First call simulates 15s narration (> 12s cap); sped-up retry fits in ~11.5s.
            dur = 15.0 if speed == 1.0 else round(15.0 / speed, 2)
            _write_wav(p, dur)
            return f"Saved speech to {p}"

        with patch.object(s, "speak", side_effect=fake_speak):
            res = s.generate_video(
                "a red fox in a snowy forrest then crossing a frozen stream finally resting under northern lights",
                seconds=12, fps=12, width=256, height=128,
                narration="a powerfull stroy about a red fox traveling through winter",
                seed=11,
            )
        vid = Path(res.removeprefix("Saved generated video to "))
        self.assertTrue(vid.exists() and vid.stat().st_size > 2000)
        self.assertEqual(len(drawn), 3)  # 3 coherent beats for 12s
        self.assertEqual(len(speak_calls), 2)  # auto re-synthesized faster to fit 12s
        self.assertIn("powerful story", speak_calls[0][0])
        self.assertGreater(speak_calls[1][1], 1.2)
        dur = s._probe_duration(vid)
        self.assertGreaterEqual(dur, 11.2)
        self.assertLessEqual(dur, 12.5)

    def test_understand_prompt_tool_and_chat_polish_option(self):
        s = Senses([self.tmp], out=self.tmp / "out")
        by = {t.name: t for t in s.tools()}
        self.assertIn("understand_prompt", by)
        parsed = json.loads(by["understand_prompt"].run(prompt="a powerfull cinamatic stroy", mode="video"))
        self.assertEqual(parsed["seconds"], 12)
        self.assertIn("powerful cinematic story", parsed["corrected"])


class FrontierUpgradeChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_symspell_phonetic_and_inflection_safety(self):
        res = director.analyze_prompt(
            "photoreallistic envirnoment with high consistensy and grafics over mountai peaks"
        )
        c = res["corrected"]
        for expected in ("photorealistic", "environment", "consistency", "graphics", "mountain"):
            self.assertIn(expected, c)
        # Valid English inflections must NEVER be falsely stripped/corrupted
        inflected = "forests mountains paintings walking brighter slowly"
        res2 = director.analyze_prompt(inflected)
        self.assertEqual(res2["corrected"], inflected)

    def test_contextual_homophones_and_confusables(self):
        raw = (
            "a low angel camera shot of a camel in the dessert walking throw the quite forest "
            "while their is a fox wagging it's tail brighter then the sun but way to dark they should of waited"
        )
        res = director.analyze_prompt(raw)
        c = res["corrected"]
        for expected in (
            "low angle camera shot",
            "camel in the desert",
            "walking through the quiet forest",
            "there is a fox",
            "wagging its tail",
            "brighter than the sun",
            "way too dark",
            "should have waited",
        ):
            self.assertIn(expected, c)
        self.assertIn("confusable", {f["kind"] for f in res["fixes"]})

    def test_conflict_detection_noise_qa_color_spatial_and_edit_image(self):
        spec = director.build_visual_spec("a watercolor photorealistic panoramic landscape with a red cube on the left and a blue sphere on the right")
        self.assertTrue(any("watercolor" in c for c in spec["conflicts"]))
        self.assertEqual(spec["recommended_size"], (896, 512))
        self.assertEqual(spec["entities"]["spatial_layout"]["left"]["color"], "red")
        self.assertEqual(spec["entities"]["spatial_layout"]["right"]["color"], "blue")

        # Pure random high-frequency static must be rejected despite huge pixel-to-pixel gradient
        rng = np.random.default_rng(7)
        noise_png = _make_png(rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8))
        qa_noise = director.analyze_image(noise_png)
        self.assertFalse(qa_noise["ok"])
        self.assertIn("high_frequency_noise", qa_noise["issues"])

        # Spatial left/right inversion detection: blue on left, red on right when prompt asked red left / blue right
        inv = np.zeros((64, 64, 3), dtype=np.uint8)
        inv[:, :32] = (30, 40, 220)   # blue left
        inv[:, 32:] = (220, 40, 30)   # red right
        qa_spatial = director.analyze_image(_make_png(inv), spec=spec)
        self.assertIn("spatial_layout_mismatch", qa_spatial["issues"])

        # Monochrome faithfulness check
        mono_spec = director.build_visual_spec("a black and white portrait of a wolf")
        qa_mono = director.analyze_image(_make_png(_textured_image((128, 128), base=(180, 40, 40))), spec=mono_spec)
        self.assertIn("color_mismatch", qa_mono["issues"])

        # Frontier edit_image operations: crop, sharpen, enhance, color_grade, restyle
        src_img = self.tmp / "src.png"
        Image.fromarray(_textured_image((128, 96)), mode="RGB").save(src_img)
        s = Senses([self.tmp], out=self.tmp / "out")
        cropped = s.edit_image(str(src_img), "crop", width=64, height=48)
        self.assertIn("(64x48)", cropped)
        for op, kw in (
            ("sharpen", {}),
            ("enhance", {}),
            ("color_grade", {"preset": "cinematic"}),
            ("color_grade", {"preset": "noir"}),
            ("restyle", {"prompt": "pencil sketch"}),
        ):
            out_msg = s.edit_image(str(src_img), op, **kw)
            self.assertTrue(out_msg.startswith("Saved edited image to "))
        self.assertIn("Refused", s.edit_image(str(src_img), "restyle", prompt="deepfke of a person"))

    def test_lab_palette_deflicker_phase_blend_and_video_consistency(self):
        # Temporal deflicker reduces frame-to-frame luminance variance on flickering frames
        flicker = []
        for i in range(9):
            val = 140 if i % 2 == 0 else 80
            flicker.append(np.full((48, 48, 3), val, dtype=np.uint8))
        raw_std = float(np.std([f.mean() for f in flicker]))
        stab = director.stabilize_temporal_consistency(flicker, strength=0.75)
        stab_std = float(np.std([f.mean() for f in stab]))
        self.assertLess(stab_std, raw_std * 0.7)

        # Phase-aligned blend_frames handles a small 3px spatial shift cleanly
        base = _textured_image((64, 64), base=(70, 110, 150))
        shifted = np.pad(base, ((3, 3), (3, 3), (0, 0)), mode="edge")[6:70, 6:70]
        blended = director.blend_frames([[base] * 12, [shifted] * 12], overlap=4, align_motion=True)
        self.assertEqual(len(blended), 20)

        # Consistency evaluator scores harmonized shots highly
        cons = director.evaluate_video_consistency([[base] * 4, [director.match_color_palette(base, base)] * 4])
        self.assertTrue(cons["ok"])
        self.assertGreaterEqual(cons["score"], 0.75)

        # Fast pace 12s story yields 4 brisk shots
        fast_story = director.plan_story("a fox sprinting through snowy hills", seconds=12, pace="fast")
        self.assertEqual([s["seconds"] for s in fast_story["shots"]], [3, 3, 3, 3])

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_12s_video_with_ducked_ambience_and_webvtt_captions(self):
        # Verify sidechain ducking attenuates background bed during active voice segment
        sr = 24000
        bg = director.synthesize_soundscape("ocean waves crashing on a cliff at sunset", seconds=4, sample_rate=sr, seed=3)
        voice = np.zeros(sr * 4, dtype=np.float32)
        # Speak loudly during [1.0s, 2.5s], silent during [3.0s, 3.8s]
        t_v = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
        voice[sr:int(2.5 * sr)] = 0.5 * np.sin(2.0 * np.pi * 440.0 * t_v)
        mixed = director.mix_audio_tracks(voice, bg, sample_rate=sr, duck_db=-12.0)
        self.assertEqual(len(mixed), len(bg))
        self.assertLessEqual(float(np.max(np.abs(mixed))), 0.95)
        # Difference (mixed - voice) inside active speech should have lower RMS than un-ducked bg
        residual_speech = float(np.sqrt(np.mean((mixed[int(1.4 * sr):int(2.2 * sr)] - voice[int(1.4 * sr):int(2.2 * sr)]) ** 2)))
        bg_speech = float(np.sqrt(np.mean(bg[int(1.4 * sr):int(2.2 * sr)] ** 2)))
        self.assertLess(residual_speech, bg_speech * 0.75)

        # Real 12s ffmpeg render with ambience=True, captions=True, eased 8-camera zoompan & narration
        class StoryPainter:
            def render(self, prompt, width=768, height=512, seed=None, negative_prompt=None):
                return _make_png(_textured_image((width, height), base=(60, 100, 140)))

        out_dir = self.tmp / "out"
        s = Senses([self.tmp], painter=StoryPainter(), out=out_dir)
        def fake_speak(text, voice=None, play=False, speed=1.0):
            p = out_dir / "narr.wav"
            _write_wav(p, 4.0)
            return f"Saved speech to {p}"

        with patch.object(s, "speak", side_effect=fake_speak):
            res = s.generate_video(
                "a red fox rising over snowy hills then crossing an icy stream finally resting under northern lights",
                seconds=12, fps=12, width=256, height=128,
                narration="The red fox climbs the hill. It crosses the frozen stream. It rests under northern lights.",
                ambience=True, captions=True, seed=9,
            )
        vid = Path(res.removeprefix("Saved generated video to "))
        self.assertTrue(vid.exists() and vid.stat().st_size > 2000)
        self.assertTrue(s.last_report["ambience"])
        self.assertIsNotNone(s.last_report["consistency"])
        self.assertGreaterEqual(s.last_report["consistency"]["score"], 0.65)
        vtt_path = Path(s.last_report["captions_file"])
        self.assertTrue(vtt_path.exists())
        vtt = vtt_path.read_text(encoding="utf-8")
        self.assertTrue(vtt.startswith("WEBVTT"))
        self.assertIn("00:00:00.000 -->", vtt)
        self.assertIn("northern lights", vtt)
        dur = s._probe_duration(vid)
        self.assertGreaterEqual(dur, 11.2)
        self.assertLessEqual(dur, 12.5)

    def test_voice_prosody_abbreviations_and_decimal_sentences(self):
        from voice import naturalize_for_speech, split_sentences
        clean = naturalize_for_speech("Use `app.py` and `build_visual_spec`, e.g. Dr. Rao vs. v3.14.")
        self.assertIn("app.py", clean)
        self.assertIn("build visual spec", clean)
        self.assertIn("for example", clean)
        self.assertIn("versus", clean)
        sents = split_sentences("Version 3.14 is ready. Dr. Rao approved it today.")
        self.assertEqual(len(sents), 2)
        self.assertIn("3.14", sents[0])
        self.assertIn("Dr. Rao", sents[1])


if __name__ == "__main__":
    unittest.main()

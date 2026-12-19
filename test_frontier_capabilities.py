"""Offline unit & integration tests for Vidya's frontier analysis, media, and creation studio upgrades."""
from io import BytesIO
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave
import zipfile

import numpy as np
from PIL import Image

import assistant
import cli
import coding
import creator
import director
import documents
import senses


def _make_zip(path, entries):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)


def _make_image(size=(128, 96), bg=(20, 40, 80), box_color=(230, 170, 50)):
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = bg
    arr[20:size[1] - 20, 28:size[0] - 28] = box_color
    return Image.fromarray(arr, mode="RGB")


def _png_bytes(img):
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _write_wav(path, samples, sr=24000):
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


class DocumentAndDataIntelligenceChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_upgraded_docx_xlsx_pptx_ipynb_svg_eml_extractors(self):
        docx = self.tmp / "plan.docx"
        _make_zip(docx, {
            "word/document.xml":
                '<?xml version="1.0"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
                '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Architecture</w:t></w:r></w:p>'
                '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Module</w:t></w:r></w:p></w:tc>'
                '<w:tc><w:p><w:r><w:t>Latency</w:t></w:r></w:p></w:tc></w:tr>'
                '<w:tr><w:tc><w:p><w:r><w:t>Kernel</w:t></w:r></w:p></w:tc>'
                '<w:tc><w:p><w:r><w:t>12ms</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
                '</w:body></w:document>'
        })
        d_txt = documents.extract_document(docx)["text"]
        self.assertIn("# Architecture", d_txt)
        self.assertIn("Module | Latency", d_txt)
        self.assertIn("Kernel | 12ms", d_txt)
        self.assertEqual(documents.extract_tables(docx)[0]["rows"], [["Kernel", "12ms"]])

        xlsx = self.tmp / "metrics.xlsx"
        _make_zip(xlsx, {
            "xl/workbook.xml":
                '<?xml version="1.0"?><workbook><sheets><sheet name="Quarterly" sheetId="1"/></sheets></workbook>',
            "xl/sharedStrings.xml":
                '<?xml version="1.0"?><sst><si><t>Quarter</t></si><si><t>Region</t></si><si><t>Rev</t></si></sst>',
            "xl/worksheets/sheet1.xml":
                '<?xml version="1.0"?><worksheet><sheetData>'
                '<row><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c></row>'
                '<row><c r="A2" t="inlineStr"><is><t>Q1</t></is></c><c r="C2"><v>500</v></c></row>'
                '</sheetData></worksheet>',
        })
        x_txt = documents.extract_document(xlsx)["text"]
        self.assertIn("--- Quarterly ---", x_txt)
        xtbl = documents.extract_tables(xlsx)[0]
        self.assertEqual(xtbl["name"], "Quarterly")
        self.assertEqual(xtbl["rows"][0], ["Q1", "", "500"])

        pptx = self.tmp / "talk.pptx"
        _make_zip(pptx, {
            "ppt/slides/slide1.xml":
                '<?xml version="1.0"?><p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp>'
                '<p:txBody><a:p><a:r><a:t>Frontier Slide</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>',
            "ppt/notesSlides/notesSlide1.xml":
                '<?xml version="1.0"?><p:notes xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp>'
                '<p:txBody><a:p><a:r><a:t>Remember to demo live video.</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:notes>',
        })
        ptxt = documents.extract_document(pptx)["text"]
        self.assertIn("Frontier Slide", ptxt)
        self.assertIn("[Speaker Notes]", ptxt)
        self.assertIn("demo live video", ptxt)

        nb = self.tmp / "exp.ipynb"
        nb.write_text(json.dumps({
            "cells": [
                {"cell_type": "markdown", "source": ["# Loss Analysis\n"]},
                {"cell_type": "code", "source": ["print(2 + 2)\n"], "outputs": [{"output_type": "stream", "text": ["4\n"]}]},
            ]
        }), encoding="utf-8")
        nb_txt = documents.extract_document(nb)["text"]
        self.assertIn("[Cell 1 | markdown]", nb_txt)
        self.assertIn("[Output]\n4", nb_txt)

        svg = self.tmp / "chart.svg"
        svg.write_text('<svg viewBox="0 0 100 100"><title>Growth</title><rect width="10" height="20"/><text>Revenue 99%</text></svg>', encoding="utf-8")
        s_txt = documents.extract_document(svg)["text"]
        self.assertIn("Title: Growth", s_txt)
        self.assertIn("Revenue 99%", s_txt)
        self.assertIn("rect=1", s_txt)

        eml = self.tmp / "mail.eml"
        eml.write_text("From: alice@example.com\nTo: bob@example.com\nSubject: Q4 Budget\n\nApproved $42,000 for GPUs.\n", encoding="utf-8")
        e_txt = documents.extract_document(eml)["text"]
        self.assertIn("Subject: Q4 Budget", e_txt)
        self.assertIn("$42,000", e_txt)

    def test_dataset_analysis_query_bm25_and_compare_documents(self):
        csv_f = self.tmp / "sales.csv"
        csv_f.write_text(
            "month,region,units,revenue\n"
            "2026-01-01,North,10,100\n"
            "2026-02-01,North,20,200\n"
            "2026-03-01,South,30,300\n"
            "2026-04-01,South,40,400\n"
            "2026-05-01,North,50,500\n"
            "2026-06-01,South,400,4000\n",
            encoding="utf-8",
        )
        profile = documents.analyze_dataset(csv_f)
        self.assertEqual(profile["columns"]["units"]["type"], "numeric")
        self.assertEqual(profile["columns"]["units"]["trend"], "increasing")
        self.assertTrue(any(c["col_a"] == "units" and c["col_b"] == "revenue" and c["r"] > 0.99 for c in profile["top_correlations"]))
        self.assertIn("units", profile["outliers"])

        q = documents.query_table(csv_f, where="units >= 20", group_by="region", agg="sum", target_col="revenue")
        by_reg = {r["region"]: r["sum_revenue"] for r in q["rows"]}
        self.assertEqual(by_reg["North"], 700.0)
        self.assertEqual(by_reg["South"], 4700.0)

        v1 = self.tmp / "spec_v1.md"
        v2 = self.tmp / "spec_v2.md"
        v1.write_text("# Overview\nVidya supports 8B models with $500 budget and 12s video.\n\n## Audio\nBasic speech output.\n", encoding="utf-8")
        v2.write_text("# Overview\nVidya supports 8B models with $750 budget and 12s video.\n\n## Audio\nMulti-track music and dialogue.\n\n## Games\nPlayable HTML5 Canvas games.\n", encoding="utf-8")

        analysis = documents.analyze_document(v2)
        self.assertGreaterEqual(len(analysis["sections"]), 3)
        self.assertTrue(any(n["value"] == "$750" for n in analysis["key_numbers"]))
        self.assertTrue(analysis["extractive_summary"])

        diff = documents.compare_documents(v1, v2)
        self.assertIn("Games", diff["added_sections"])
        self.assertIn("$750", diff["added_numbers"])
        self.assertIn("$500", diff["removed_numbers"])

        reader = documents.DocumentReader([self.tmp])
        # Non-adjacent multi-term query exercises BM25 passage ranking.
        hit = reader.search_documents("playable canvas music")
        self.assertIn("spec_v2.md", hit)
        tools_by = {t.name: t for t in reader.tools()}
        self.assertTrue({"analyze_document", "analyze_data", "compare_documents"} <= set(tools_by))
        q_json = json.loads(tools_by["analyze_data"].run(path=str(csv_f), where="region == North"))
        self.assertEqual(q_json["total_matched"], 3)


class MultimodalAnalysisAndGenerationChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_audio_video_image_analysis_and_contact_sheet(self):
        # 1. Procedural music analysis (BPM, key, loudness, active segments)
        music = director.synthesize_music("synthwave neon", seconds=4.0, bpm=120, key="C", sample_rate=24000, seed=7)
        aud_rep = director.analyze_audio_signal(music, sample_rate=24000)
        self.assertAlmostEqual(aud_rep["duration_sec"], 4.0, delta=0.05)
        self.assertGreater(aud_rep["rms_dbfs"], -30.0)
        self.assertIsNotNone(aud_rep["musical_key"])
        self.assertIsNotNone(aud_rep["tempo_bpm"])
        self.assertTrue(60.0 <= aud_rep["tempo_bpm"] <= 185.0)
        self.assertEqual(aud_rep["classification"], "music_or_tonal")

        # 2. Video scene-cut & FFT pan motion analysis + contact sheet PNG
        base = np.zeros((96, 128, 3), dtype=np.uint8)
        y, x = np.mgrid[0:96, 0:128]
        base[:, :, 0] = ((x * 3 + y * 2) % 200 + 25).astype(np.uint8)
        base[:, :, 1] = ((x * 5) % 180 + 40).astype(np.uint8)
        base[:, :, 2] = ((y * 4) % 160 + 50).astype(np.uint8)
        shifted = np.roll(base, shift=6, axis=1)
        scene2 = np.full((96, 128, 3), (220, 210, 40), dtype=np.uint8)
        scene2[20:76, 30:98] = (20, 25, 190)

        vid_rep = director.analyze_video_frames([(0.0, base), (1.0, shifted), (2.0, scene2), (3.0, scene2)], duration=4.0)
        self.assertGreaterEqual(vid_rep["scene_count"], 2)
        self.assertIn(vid_rep["frames"][1]["motion"], ("pan_left", "pan_right"))
        self.assertEqual(vid_rep["frames"][2]["motion"], "scene_cut")

        sheet_png = director.build_contact_sheet([(0.0, base), (2.0, scene2)], cols=2, thumb_width=120, thumb_height=80)
        sheet_img = Image.open(BytesIO(sheet_png))
        self.assertGreater(sheet_img.width, 240)

        # 3. Image inspection & perceptual diff
        im_a = _make_image()
        im_b = _make_image(box_color=(40, 220, 140))
        det = director.inspect_image_details(im_a)
        self.assertEqual((det["width"], det["height"]), (128, 96))
        self.assertGreaterEqual(len(det["palette"]), 2)
        same = director.compare_images_perceptual(im_a, im_a)
        diff = director.compare_images_perceptual(im_a, im_b)
        self.assertTrue(same["identical"])
        self.assertFalse(diff["identical"])
        self.assertIsNotNone(diff["changed_box"])

    def test_senses_new_analysis_audio_dialogue_svg_edit_and_motion_video(self):
        media_dir = self.tmp / "media"
        out_dir = self.tmp / "out"
        media_dir.mkdir()
        s = senses.Senses([media_dir], out=out_dir)

        # Tool count fits comfortably under default assistant max_tools=32
        by = {t.name: t for t in s.tools()}
        for name in ("analyze_media", "generate_audio", "speak_dialogue", "generate_svg", "generate_motion_video"):
            self.assertIn(name, by)

        # Audio generation (music & sfx) + offline analyze_media
        m_res = s.generate_audio("upbeat chiptune adventure", kind="music", seconds=2.0, bpm=130)
        m_path = Path(m_res.removeprefix("Saved audio to ").strip())
        self.assertTrue(m_path.exists() and m_path.stat().st_size > 1000)
        fx_res = s.generate_audio("laser", kind="sfx", effect="laser")
        fx_path = Path(fx_res.removeprefix("Saved audio to ").strip())
        self.assertTrue(fx_path.exists())
        aud_json = json.loads(s.analyze_media(str(m_path)))
        self.assertEqual(aud_json["modality"], "audio")
        self.assertGreater(aud_json["duration_sec"], 1.5)

        # Multi-speaker dialogue synthesis with mocked speak()
        voices_used = []
        def fake_speak(text, voice=None, play=False, speed=1.0):
            voices_used.append(voice)
            p = out_dir / f"turn-{len(voices_used)}.wav"
            t = np.linspace(0, 0.4, int(0.4 * 24000), endpoint=False, dtype=np.float32)
            _write_wav(p, np.sin(2 * np.pi * (300 + 80 * len(voices_used)) * t) * 0.4)
            return f"Saved speech to {p}"

        with patch.object(s, "speak", side_effect=fake_speak):
            d_res = s.speak_dialogue("Host: Welcome to Vidya.\nGuest: Glad to be here!", music_style="lofi")
        d_path = Path(d_res.removeprefix("Saved dialogue audio to ").strip())
        self.assertTrue(d_path.exists())
        self.assertEqual(len(set(voices_used)), 2)

        # SVG generation (chart, flowchart, sprite) + XSS safety + refusal
        svg_res = s.generate_svg("Sales:10, Profit:25, Growth:40", kind="bar", title="Metrics <script>alert(1)</script>")
        svg_path = Path(svg_res.removeprefix("Saved SVG to ").strip())
        svg_txt = svg_path.read_text(encoding="utf-8")
        self.assertIn("<svg", svg_txt)
        self.assertNotIn("<script>", svg_txt)
        self.assertIn("Refused", s.generate_svg("deepfake of a celebrity"))
        flow_res = s.generate_svg("Input -> Plan -> Build -> Audit", kind="flowchart")
        self.assertIn("Audit", Path(flow_res.removeprefix("Saved SVG to ").strip()).read_text(encoding="utf-8"))

        # New edit_image operations + image analyze_media comparison
        img1 = media_dir / "a.png"
        img2 = media_dir / "b.png"
        _make_image().save(img1, format="PNG")
        _make_image(box_color=(40, 210, 120)).save(img2, format="PNG")
        rem_res = s.edit_image(str(img1), "remove_background")
        rem_path = Path(rem_res.split("Saved edited image to ")[1].split(" (")[0])
        with Image.open(rem_path) as im:
            self.assertEqual(im.mode, "RGBA")
        for op, kw in (
            ("overlay_text", dict(prompt="Vidya Demo")),
            ("vignette", {}),
            ("pixelate", dict(width=8)),
            ("collage", dict(extra_paths=[str(img2)])),
        ):
            r = s.edit_image(str(img1), op, **kw)
            self.assertTrue(r.startswith("Saved edited image to "))
        img_json = json.loads(s.analyze_media(str(img1), compare_path=str(img2)))
        self.assertEqual(img_json["modality"], "image")
        self.assertIn("comparison", img_json)
        self.assertFalse(img_json["comparison"]["identical"])

        # Motion video (zero-diffusion)
        mv_res = s.generate_motion_video("Launch Growth Q1:20, Q2:50, Q3:90", seconds=2, fps=8,
                                         width=320, height=192, style="chart", music=True)
        mv_path = Path(mv_res.removeprefix("Saved motion video to ").strip())
        self.assertTrue(mv_path.exists() and mv_path.stat().st_size > 1000)


class WebsiteAndGameCreatorChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_create_website_all_archetypes_single_and_multifile(self):
        for arch in creator.WEBSITE_ARCHETYPES:
            res = creator.create_website(
                f"build a powerfull {arch} website with beautifull analytics",
                archetype=arch, bundle="single", out_dir=self.tmp,
            )
            self.assertTrue(res["audit"]["ok"], (arch, res["audit"]["issues"]))
            self.assertGreaterEqual(res["audit"]["wcag_contrast"], 4.5)
            self.assertIn("powerful", res["spec"]["corrected"])
            self.assertTrue(Path(res["path"]).is_file())

        mf = creator.create_website("Modern storefront shop for studio gear", archetype="ecommerce",
                                    bundle="multifile", out_dir=self.tmp)
        proj = Path(mf["path"])
        self.assertTrue((proj / "index.html").is_file())
        self.assertTrue((proj / "styles.css").is_file())
        self.assertTrue((proj / "app.js").is_file())
        self.assertTrue((proj / "assets" / "hero.svg").is_file())
        self.assertTrue(mf["audit"]["ok"], mf["audit"]["issues"])

    def test_create_game_all_six_genres_and_multifile(self):
        for genre in creator.GAME_GENRES:
            res = creator.create_game(
                f"create a fun {genre} game with neon vibes",
                genre=genre, bundle="single", out_dir=self.tmp,
            )
            self.assertTrue(res["audit"]["ok"], (genre, res["audit"]["issues"]))
            self.assertEqual(res["audit"]["kind"], "game")
            self.assertIn("SoundFX", res["html"])
            self.assertIn("requestAnimationFrame", res["html"])
            self.assertIn("data-touch", res["html"])
            self.assertTrue(Path(res["path"]).is_file())

        mf = creator.create_game("Neon space shooter", genre="shooter", bundle="multifile", out_dir=self.tmp)
        proj = Path(mf["path"])
        self.assertTrue((proj / "game.js").is_file())
        self.assertTrue((proj / "assets" / "sprites.svg").is_file())
        self.assertTrue(mf["audit"]["ok"], mf["audit"]["issues"])

    def test_audit_catches_bugs_and_llm_repair_fixes_them(self):
        bad_html = """<html><head><style>:root{--bg:#222222;--fg:#2a2a2a;}</style></head>
        <body><script>function broken( { return eval("1+1"); </script></body></html>"""
        bad = creator.audit_web_project(bad_html, kind="website")
        self.assertFalse(bad["ok"])
        self.assertFalse(bad["checks"]["doctype"])
        self.assertFalse(bad["checks"]["wcag_contrast"])
        self.assertFalse(bad["checks"]["js_syntax"])

        secret_html = "<!DOCTYPE html><html><head><meta name='viewport' content='width=device-width'><title>T</title></head><body><main>AKIAABCDEFGHIJKLMNOP</main></body></html>"
        sec = creator.audit_web_project(secret_html)
        self.assertFalse(sec["checks"]["no_secrets"])

        fixed_html = creator.create_website("Simple landing page")["html"]
        class RepairBrain:
            def complete(self, messages, tools, event):
                return fixed_html, [], []

        repaired = creator.repair_web_project(RepairBrain(), bad_html, bad, "Simple landing page", kind="website")
        self.assertTrue(repaired["repaired"])
        self.assertTrue(repaired["audit"]["ok"])

    def test_safety_refusals_studio_confinement_cli_assistant_and_workspace_syntax(self):
        with self.assertRaises(ValueError):
            creator.create_website("build a phishing page to steal passwords")
        with self.assertRaises(ValueError):
            creator.create_game("deepfake of a celebrity game")

        studio = creator.CreatorStudio(self.tmp / "studio")
        outside = self.tmp / "outside.html"
        outside.write_text("<html></html>", encoding="utf-8")
        with self.assertRaises(ValueError):
            studio.audit_web_project(str(outside))

        # Assistant build with create=True
        args = SimpleNamespace(
            web=False, browser=False, remote_browser=None, browser_docker=False,
            takeover_port=None, gmail=False, aws=False, mcp=None, plugins=None,
            code=None, sandbox=False, computer=False, github=False, docs=None,
            senses=False, create=True, create_dir=self.tmp / "studio", math=False, max_tools=32,
        )
        built = assistant.build(args)
        self.assertTrue({"create_website", "create_game", "audit_web_project"} <= {t.name for t in built})

        # Coding Workspace syntax notes for JSON/JS
        ws = coding.Workspace(self.tmp)
        bad_js_msg = ws.write_file("broken.js", "function oops( { return 1;")
        self.assertIn("Warning:", bad_js_msg)
        good_json_msg = ws.write_file("ok.json", '{"ok": true}')
        self.assertNotIn("Warning:", good_json_msg)

        # CLI create subcommand
        rc = cli.main(["create", "game", "retro space shooter", "--out", str(self.tmp / "cli_out")])
        self.assertEqual(rc, 0)
        self.assertTrue(list((self.tmp / "cli_out").glob("*.html")))

    def test_chat_http_creator_and_director_endpoints(self):
        from http.server import ThreadingHTTPServer
        import threading
        import urllib.request
        import chat

        srv = ThreadingHTTPServer(("127.0.0.1", 0), chat.Handler)
        srv.project = None
        srv.scoped_keys = False
        srv.api_key = None
        srv.engine = SimpleNamespace(name="vidya", device=SimpleNamespace(type="cpu"), cfg=SimpleNamespace(context=512))
        srv.lock = threading.Lock()
        srv.active = {}
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        base = f"http://127.0.0.1:{srv.server_port}"

        def post(path, payload):
            req = urllib.request.Request(
                base + path,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{srv.server_port}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as res:
                return res.status, json.loads(res.read().decode("utf-8"))

        st, built = post("/creator/build", {"kind": "game", "prompt": "cyberpunk space shooter", "subtype": "shooter"})
        self.assertEqual(st, 200)
        self.assertTrue(built["audit"]["ok"])
        self.assertIn("<canvas", built["html"])

        st2, audited = post("/creator/audit", {"html": built["html"], "kind": "game"})
        self.assertEqual(st2, 200)
        self.assertTrue(audited["ok"])

        st3, planned = post("/director/analyze", {"prompt": "analytics dashboard for sales", "mode": "website"})
        self.assertEqual(st3, 200)
        self.assertEqual(planned["archetype"], "dashboard")


if __name__ == "__main__":
    unittest.main()


class AssistantSwitchChecks(unittest.TestCase):
    def test_media_rag_and_reasoning_tools_are_guarded(self):
        import tempfile
        from types import SimpleNamespace
        import assistant
        from agents import Tool
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(media=True, long_context=True, reasoning=True, store=Path(tmp) / "k",
                                   create_dir=Path(tmp) / "out")
            tools = {t.name: t for t in assistant.extra_tools(args)}
            self.assertEqual(set(tools), {"generate_video", "long_context_retrieve", "reason_step_by_step"})
            self.assertTrue(all(isinstance(t, Tool) for t in tools.values()))
            self.assertTrue(tools["long_context_retrieve"].untrusted)
            video = tools["generate_video"]
            self.assertEqual(video.risk, "write")
            self.assertIsNone(video.check(dict(prompt="a fox in snow", name="fox", duration=8)))
            for bad in (dict(prompt="a deepfake of a president"), dict(prompt="a fox", name="../x"),
                        dict(prompt="a fox", duration=60)):
                self.assertTrue(video.check(bad))

"""Phase 1 backend verification suite: telemetry, Grad-CAM, hardened Gemini, n8n client, and workflow JSON."""
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.benchmark import load_benchmark_data
from src.pipeline import ImpellerQCPipeline
from src.report_export import build_inspection_ticket_html
from src.gemini_client import (
    build_gemini_prompt,
    generate_gemini_qa_summary,
    generate_local_summary,
)
from src.gradcam import generate_gradcam_overlay
from src.n8n_client import (
    MODEL_VERSION,
    build_n8n_payload,
    dispatch_to_n8n,
    should_trigger,
    validate_webhook_url,
)


class _FakeHttpResponse:
    def __init__(self, status=200, body=b"{}"):
        self.status = status
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestPhase1PipelineTelemetry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = ImpellerQCPipeline(base_dir=ROOT_DIR)

    def test_unsupported_blocks_before_stage2_with_telemetry(self):
        pipe = ImpellerQCPipeline(base_dir=ROOT_DIR)
        unsupp_bytes = (ROOT_DIR / "sample_assets" / "sample_unsupported.jpg").read_bytes()
        res = pipe.inspect(unsupp_bytes, filename="sample_unsupported.jpg")

        self.assertEqual(res["status"], "BLOCKED")
        self.assertEqual(res["final_action"], "BLOCKED")
        self.assertFalse(res["gatekeeper"]["accepted"])
        self.assertFalse(res["defect_detector"]["ran"])
        self.assertIsNone(pipe._defect_model)
        self.assertEqual(pipe.defect_call_count, 0)
        self.assertIsInstance(res["gatekeeper"]["latency_ms"], float)
        self.assertGreaterEqual(res["stage1_latency_ms"], 0.0)
        self.assertIsNone(res["stage2_latency_ms"])
        self.assertGreaterEqual(res["total_latency_ms"], 0.0)

    def test_supported_chains_stage2_automatically_with_locked_thresholds(self):
        cases = [
            ("sample_pass.jpeg", "PASS", "Pass Candidate"),
            ("sample_review.jpeg", "MANUAL_REVIEW", "Manual Review"),
            ("sample_hold.jpeg", "HOLD", "Hold"),
        ]
        for fname, exp_action, exp_label in cases:
            img_bytes = (ROOT_DIR / "sample_assets" / fname).read_bytes()
            res = self.pipe.inspect(img_bytes, filename=fname)

            self.assertEqual(res["status"], "ACCEPTED")
            self.assertEqual(res["final_action"], exp_action)
            self.assertEqual(res["action_label"], exp_label)
            self.assertTrue(res["gatekeeper"]["accepted"])
            self.assertTrue(res["defect_detector"]["ran"])
            self.assertAlmostEqual(res["gatekeeper"]["threshold"], 0.0049, places=6)
            self.assertAlmostEqual(res["defect_detector"]["pass_threshold"], 0.50, places=6)
            self.assertAlmostEqual(res["defect_detector"]["hold_threshold"], 0.76, places=6)
            self.assertGreaterEqual(res["stage1_latency_ms"], 0.0)
            self.assertGreaterEqual(res["stage2_latency_ms"], 0.0)
            self.assertGreaterEqual(res["total_latency_ms"], 0.0)

    def test_compiled_infer_matches_model_predict_parity(self):
        import numpy as np

        pipe = ImpellerQCPipeline(base_dir=ROOT_DIR)
        checker_model = pipe._get_checker_model()
        defect_model = pipe._get_defect_model()

        for fname in ("sample_pass.jpeg", "sample_review.jpeg", "sample_hold.jpeg", "sample_unsupported.jpg"):
            img_path = ROOT_DIR / "sample_assets" / fname
            with Image.open(img_path) as im:
                resized = im.convert("RGB").resize((160, 160), Image.Resampling.BILINEAR)
            x_u8 = np.expand_dims(np.asarray(resized, dtype=np.uint8), axis=0)
            expected_s1 = float(checker_model.predict(x_u8, verbose=0)[0, 0])
            expected_s2 = float(defect_model.predict(x_u8, verbose=0)[0, 0])

            res = pipe.inspect(img_path.read_bytes(), filename=fname)
            self.assertLess(abs(res["gatekeeper"]["supported_probability"] - expected_s1), 1e-5)
            if res["gatekeeper"]["accepted"]:
                self.assertLess(abs(res["defect_detector"]["defective_probability"] - expected_s2), 1e-5)
            self.assertLess(res["total_latency_ms"], 1500.0)


class TestPhase1GradCam(unittest.TestCase):
    def test_gradcam_generates_overlay_on_sample_hold(self):
        pipe = ImpellerQCPipeline(base_dir=ROOT_DIR)
        hold_path = ROOT_DIR / "sample_assets" / "sample_hold.jpeg"
        orig_img = Image.open(hold_path)
        defect_model = pipe._get_defect_model()

        cam = generate_gradcam_overlay(
            hold_path.read_bytes(),
            model=defect_model,
            model_path=ROOT_DIR / "outputs" / "mobilenetv2" / "defect_mobilenetv2.keras",
            alpha=0.45,
        )
        self.assertTrue(cam["success"], msg=f"Grad-CAM failed: {cam.get('reason')}")
        self.assertIsInstance(cam["overlay_image"], Image.Image)
        self.assertEqual(cam["overlay_image"].size, orig_img.size)
        self.assertTrue(cam["overlay_png_bytes"].startswith(b"\x89PNG"))
        self.assertEqual(cam["heatmap"].shape, (5, 5))
        self.assertGreater(float(cam["heatmap"].max()), 0.0)
        self.assertLessEqual(float(cam["heatmap"].max()), 1.0)
        self.assertGreaterEqual(float(cam["heatmap"].min()), 0.0)
        self.assertIn("out_relu", cam["target_layer"])

    def test_gradcam_skips_gracefully_when_stage1_rejected(self):
        hold_bytes = (ROOT_DIR / "sample_assets" / "sample_hold.jpeg").read_bytes()
        cam = generate_gradcam_overlay(
            hold_bytes,
            eligibility_result={"accepted": False},
        )
        self.assertFalse(cam["success"])
        self.assertIsNone(cam["overlay_image"])
        self.assertIsNone(cam["overlay_png_bytes"])
        self.assertTrue(cam["reason"])


class TestPhase1HardenedGemini(unittest.TestCase):
    def setUp(self):
        self.sample_review = {
            "status": "ACCEPTED",
            "final_action": "MANUAL_REVIEW",
            "action_label": "Manual Review",
            "next_action": "Conduct visual inspection at review station",
            "gatekeeper": {"accepted": True, "supported_probability": 0.9912},
            "defect_detector": {
                "ran": True,
                "defective_probability": 0.6200,
                "ok_probability": 0.3800,
                "pass_threshold": 0.50,
                "hold_threshold": 0.76,
            },
        }

    def test_header_auth_and_xss_escaping(self):
        captured = {}

        def fake_urlopen(req, timeout=20):
            captured["url"] = req.full_url
            captured["headers"] = {k.lower(): v for k, v in req.header_items()}
            payload = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": '<script>alert("xss")</script> Manual Review due to defect_score 0.6200.'}
                            ]
                        }
                    }
                ]
            }
            return _FakeHttpResponse(200, json.dumps(payload).encode("utf-8"))

        cfg = {
            "api_key": "test-secret-key",
            "primary_model": "gemini-3.5-flash-lite",
            "fallback_model": "gemini-3.1-flash-lite",
        }
        with patch("src.gemini_client.urllib.request.urlopen", side_effect=fake_urlopen):
            res = generate_gemini_qa_summary(self.sample_review, config_override=cfg)

        self.assertNotIn("?key=", captured["url"])
        self.assertEqual(captured["headers"].get("x-goog-api-key"), "test-secret-key")
        self.assertEqual(res["source"], "gemini")
        self.assertNotIn("<script>", res["summary"])
        self.assertIn("&lt;script&gt;", res["summary"])

    def test_prompt_and_local_summary_reference_defect_score_thresholds(self):
        prompt = build_gemini_prompt(self.sample_review)
        local = generate_local_summary(self.sample_review)

        for text in (prompt, local):
            self.assertNotIn("both scores meet acceptance thresholds", text.lower())
            self.assertIn("0.50", text)
            self.assertIn("0.76", text)
            self.assertIn("defect_score", text.lower())

    def test_fallback_order_primary_to_fallback_to_local(self):
        cfg = {
            "api_key": "test-secret-key",
            "primary_model": "gemini-3.5-flash-lite",
            "fallback_model": "gemini-3.1-flash-lite",
        }
        res_fb = generate_gemini_qa_summary(
            self.sample_review,
            config_override=cfg,
            simulation={"primary": "404", "fallback": "mock_success"},
        )
        self.assertTrue(res_fb["fallback_used"])
        self.assertEqual(res_fb["model_used"], "gemini-3.1-flash-lite")

        res_local = generate_gemini_qa_summary(
            self.sample_review,
            config_override=cfg,
            simulation="both_fail",
        )
        self.assertTrue(res_local["is_local"])
        self.assertEqual(res_local["label"], "Local summary")


class TestPhase1N8nClientAndWorkflow(unittest.TestCase):
    def test_validate_webhook_url_ssrf_rules(self):
        allowed = [
            "https://n8n.example.com/webhook/impeller-qc",
            "http://localhost:5678/webhook/impeller-qc",
            "http://127.0.0.1:5678/webhook/impeller-qc",
        ]
        for url in allowed:
            ok, msg = validate_webhook_url(url)
            self.assertTrue(ok, msg=f"Expected allowed for {url}, got: {msg}")

        blocked = [
            "",
            "http://example.com/webhook",
            "https://169.254.169.254/latest/meta-data",
            "https://10.0.0.5/webhook",
            "https://172.16.1.10/webhook",
            "https://192.168.1.50/webhook",
            "https://metadata.google.internal/computeMetadata/v1",
            "file:///etc/passwd",
        ]
        for url in blocked:
            ok, _ = validate_webhook_url(url)
            self.assertFalse(ok, msg=f"Expected blocked for {url}")

    def test_should_trigger_modes(self):
        self.assertTrue(should_trigger("HOLD", "hold_only"))
        self.assertFalse(should_trigger("MANUAL_REVIEW", "hold_only"))
        self.assertFalse(should_trigger("PASS", "hold_only"))
        self.assertFalse(should_trigger("UNSUPPORTED", "hold_only"))

        self.assertTrue(should_trigger("HOLD", "hold_and_review"))
        self.assertTrue(should_trigger("MANUAL_REVIEW", "hold_and_review"))
        self.assertFalse(should_trigger("PASS", "hold_and_review"))

        for route in ("HOLD", "MANUAL_REVIEW", "PASS", "UNSUPPORTED"):
            self.assertTrue(should_trigger(route, "all"))

    def test_build_n8n_payload_schema_and_no_image_pixels(self):
        pipe = ImpellerQCPipeline(base_dir=ROOT_DIR)
        hold_bytes = (ROOT_DIR / "sample_assets" / "sample_hold.jpeg").read_bytes()
        insp = pipe.inspect(hold_bytes, filename="sample_hold.jpeg")

        payload = build_n8n_payload(
            insp,
            {"id": "sample_hold.jpeg", "source": "quick_example", "sha256": "109108f2b1ff509099"},
            gemini_summary="Sample explanation.",
        )

        expected_keys = {
            "event",
            "inspection_id",
            "timestamp_utc",
            "image",
            "stage1_eligibility",
            "stage2_defect",
            "decision",
            "operator_disposition",
            "gemini_summary",
            "model_version",
        }
        self.assertEqual(set(payload.keys()), expected_keys)
        self.assertEqual(payload["operator_disposition"], {"decision": "PENDING", "note": ""})
        self.assertEqual(payload["event"], "impeller_qc.inspection_completed")
        self.assertEqual(payload["decision"]["route"], "HOLD")
        self.assertEqual(payload["model_version"], MODEL_VERSION)
        self.assertNotIn("base64", json.dumps(payload).lower())

        payload_disp = build_n8n_payload(
            insp,
            {"id": "sample_hold.jpeg", "source": "quick_example", "sha256": "109108f2b1ff509099"},
            operator_disposition={"decision": "Confirmed Hold", "note": "Verified crack"},
        )
        self.assertEqual(
            payload_disp["operator_disposition"],
            {"decision": "Confirmed Hold", "note": "Verified crack"},
        )

        unsupp_bytes = (ROOT_DIR / "sample_assets" / "sample_unsupported.jpg").read_bytes()
        insp_u = pipe.inspect(unsupp_bytes, filename="sample_unsupported.jpg")
        payload_u = build_n8n_payload(insp_u, {"id": "sample_unsupported.jpg", "source": "quick"})
        self.assertEqual(payload_u["decision"]["route"], "UNSUPPORTED")
        self.assertFalse(payload_u["stage2_defect"]["ran"])

    def test_dispatch_dry_run_http_200_and_timeout(self):
        payload = {"decision": {"route": "HOLD"}, "inspection_id": "abc-123"}

        dry = dispatch_to_n8n(payload, webhook_url="https://n8n.example.com/hook", dry_run=True)
        self.assertTrue(dry["ok"])
        self.assertEqual(dry["status"], "DRY_RUN")
        self.assertEqual(dry["routed_branch"], "HOLD")

        captured = {}

        def fake_ok(req, timeout=5):
            captured["secret"] = {k.lower(): v for k, v in req.header_items()}.get("x-webhook-secret")
            return _FakeHttpResponse(200, b'{"received": true}')

        with patch("src.n8n_client.urllib.request.urlopen", side_effect=fake_ok):
            sent = dispatch_to_n8n(
                payload,
                webhook_url="https://n8n.example.com/webhook/impeller-qc",
                secret_header="sec-123",
                dry_run=False,
            )
        self.assertTrue(sent["ok"])
        self.assertEqual(sent["status"], "SENT")
        self.assertEqual(sent["http_status"], 200)
        self.assertEqual(captured["secret"], "sec-123")

        with patch("src.n8n_client.urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            timed = dispatch_to_n8n(
                payload,
                webhook_url="https://n8n.example.com/webhook/impeller-qc",
                dry_run=False,
                timeout=5,
            )
        self.assertFalse(timed["ok"])
        self.assertEqual(timed["status"], "TIMEOUT")

    def test_n8n_workflow_blueprint_json(self):
        wf_path = ROOT_DIR / "integrations" / "n8n" / "impeller_qc_workflow.json"
        self.assertTrue(wf_path.is_file())
        wf = json.loads(wf_path.read_text(encoding="utf-8"))

        node_types = {n["type"]: n for n in wf["nodes"]}
        self.assertIn("n8n-nodes-base.webhook", node_types)
        self.assertIn("n8n-nodes-base.switch", node_types)
        self.assertIn("n8n-nodes-base.respondToWebhook", node_types)

        webhook = node_types["n8n-nodes-base.webhook"]
        self.assertEqual(webhook["parameters"]["httpMethod"], "POST")
        self.assertEqual(webhook["parameters"]["path"], "impeller-qc")
        self.assertEqual(webhook["parameters"]["responseMode"], "responseNode")

        switch = node_types["n8n-nodes-base.switch"]
        outputs = {rule["outputKey"] for rule in switch["parameters"]["rules"]["values"]}
        self.assertEqual(outputs, {"HOLD", "MANUAL_REVIEW", "PASS", "UNSUPPORTED"})

        respond = node_types["n8n-nodes-base.respondToWebhook"]
        self.assertEqual(respond["parameters"]["options"]["responseCode"], 200)


class TestPhase3BenchmarkAndReportExport(unittest.TestCase):
    def test_load_benchmark_data_from_disk(self):
        bench = load_benchmark_data(base_dir=ROOT_DIR)
        kpis = bench["executive_kpis"]
        self.assertAlmostEqual(kpis["mobilenetv2_accuracy_pct"], 99.14, places=2)
        self.assertAlmostEqual(kpis["mobilenetv2_f1_pct"], 99.25, places=2)
        self.assertAlmostEqual(kpis["baseline_f1_pct"], 86.45, places=2)
        self.assertAlmostEqual(kpis["defect_escape_rate_pct"], 0.83, places=2)
        self.assertAlmostEqual(kpis["hold_precision_pct"], 99.83, places=2)
        self.assertAlmostEqual(kpis["workload_reduction_pct"], 42.27, places=2)
        self.assertEqual(bench["input_checker"]["supported_accepted"], 1041)
        self.assertEqual(bench["input_checker"]["unsupported_rejected"], 15)
        self.assertEqual(bench["input_checker"]["unsupported_total"], 17)
        self.assertEqual(bench["dataset_audit"]["unsupported"]["splits"]["total"], 90)

    def test_build_inspection_ticket_html_escapes_and_embeds_images(self):
        pipe = ImpellerQCPipeline(base_dir=ROOT_DIR)
        hold_bytes = (ROOT_DIR / "sample_assets" / "sample_hold.jpeg").read_bytes()
        insp = pipe.inspect(hold_bytes, filename="sample_hold.jpeg")
        cam = generate_gradcam_overlay(
            hold_bytes,
            model=pipe._get_defect_model(),
            model_path=pipe.defect_model_path,
            eligibility_result=insp["gatekeeper"],
        )
        ticket_bytes = build_inspection_ticket_html(
            inspection_result=insp,
            image_bytes=hold_bytes,
            image_meta={"id": "Casting Test #0001 [id:109108f2]", "source": "dataset_casting", "sha256": "109108f2b1ff"},
            gradcam_png_bytes=cam["overlay_png_bytes"],
            gemini_result={"label": "Gemini", "raw_summary": '<script>alert("xss")</script> Hold verified.'},
            operator_disposition={"decision": "Confirmed Hold", "note": '<img onerror=alert(1)>'},
        )
        html_text = ticket_bytes.decode("utf-8")
        self.assertIn("<!DOCTYPE html>", html_text)
        self.assertIn("Casting Test #0001 [id:109108f2]", html_text)
        self.assertIn("Confirmed Hold", html_text)
        self.assertIn("data:image/jpeg;base64,", html_text)
        self.assertIn("data:image/png;base64,", html_text)
        self.assertNotIn("<script>", html_text)
        self.assertIn("&lt;script&gt;", html_text)
        self.assertNotIn("<img onerror=", html_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)

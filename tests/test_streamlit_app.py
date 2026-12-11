"""Unit verification script for Smart Factory Streamlit app, automated pipeline, Grad-CAM, telemetry, n8n, and Gemini."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import app
from src.benchmark import load_benchmark_data
from src.gradcam import generate_gradcam_overlay
from src.n8n_client import build_n8n_payload, dispatch_to_n8n
from src.report_export import build_inspection_ticket_html
from src.theme import build_smart_factory_css
from src.ui_components import audit_log_to_csv_bytes, compute_telemetry_summary


def test_gemini_config():
    print("\n--- 1. Testing Gemini Configuration ---")
    cfg = app.get_gemini_config()
    print(f"Key configured: {cfg['key_configured']} (source: {cfg['key_source']})")
    print(f"Primary model:  {cfg['primary_model']}")
    print(f"Fallback model: {cfg['fallback_model']}")
    assert cfg["key_configured"], "GEMINI_API_KEY should be configured"
    assert cfg["primary_model"] == "gemini-3.5-flash-lite"
    assert cfg["fallback_model"] == "gemini-3.1-flash-lite"
    print("PASS: Gemini configuration loaded successfully.")


def test_four_quick_examples_automated():
    print("\n--- 2. Testing Quick Examples via Automated Pipeline (inspect) ---")
    pipe = app.load_pipeline()
    expected_outcomes = {
        "unsupported": ("BLOCKED", "Unsupported Image", "Please upload a clear top-view photo of a pump impeller."),
        "pass": ("ACCEPTED", "Pass Candidate", "Pass candidate. Follow your normal release procedure."),
        "review": ("ACCEPTED", "Manual Review", "Conduct visual inspection at review station"),
        "hold": ("ACCEPTED", "Hold", "Hold for supervisor review."),
    }

    results = {}
    for key, info in app.QUICK_EXAMPLES.items():
        assert info["path"].is_file(), f"Missing quick example file: {info['path']}"
        raw_bytes = info["path"].read_bytes()
        res = pipe.inspect(raw_bytes, filename=info["filename"])
        results[key] = res

        exp_status, exp_label, exp_action = expected_outcomes[key]
        assert res["status"] == exp_status
        assert res["action_label"] == exp_label
        assert res["next_action"] == exp_action
        assert res["stage1_latency_ms"] >= 0.0
        assert res["total_latency_ms"] >= 0.0

        if key == "unsupported":
            assert res["gatekeeper"]["accepted"] is False
            assert res["defect_detector"]["ran"] is False
            assert res["stage2_latency_ms"] is None
            print(f"Quick example '{key}' -> Stage 1 BLOCKED in {res['total_latency_ms']:.1f} ms")
        else:
            assert res["gatekeeper"]["accepted"] is True
            assert res["defect_detector"]["ran"] is True
            assert res["stage2_latency_ms"] >= 0.0
            p_ok = res["defect_detector"]["ok_probability"]
            p_def = res["defect_detector"]["defective_probability"]
            assert abs((p_ok + p_def) - 1.0) < 1e-6
            print(
                f"Quick example '{key}' -> {res['action_label']} "
                f"(OK={p_ok:.4f}, Defect={p_def:.4f}, total={res['total_latency_ms']:.1f} ms)"
            )
    return results


def test_gradcam_telemetry_and_n8n(results):
    print("\n--- 3. Testing Grad-CAM, Telemetry Summary, and n8n Dry-Run ---")
    pipe = app.load_pipeline()
    hold_bytes = app.QUICK_EXAMPLES["hold"]["path"].read_bytes()
    cam_res = generate_gradcam_overlay(
        hold_bytes,
        model=pipe._get_defect_model(),
        model_path=pipe.defect_model_path,
        eligibility_result=results["hold"]["gatekeeper"],
    )
    assert cam_res["success"] is True, f"Grad-CAM failed: {cam_res.get('reason')}"
    assert cam_res["overlay_png_bytes"].startswith(b"\x89PNG")

    payload = build_n8n_payload(
        results["hold"],
        {"id": "sample_hold.jpeg", "source": "quick", "sha256": "109108f2b1ff5090"},
    )
    dry_res = dispatch_to_n8n(payload, webhook_url=None, dry_run=True)
    assert dry_res["ok"] is True
    assert dry_res["status"] == "DRY_RUN"
    assert dry_res["routed_branch"] == "HOLD"

    audit_rows = [
        {"route": "UNSUPPORTED", "latency_ms": results["unsupported"]["total_latency_ms"], "n8n_status": "SKIPPED"},
        {"route": "PASS", "latency_ms": results["pass"]["total_latency_ms"], "n8n_status": "SKIPPED"},
        {"route": "HOLD", "latency_ms": results["hold"]["total_latency_ms"], "n8n_status": "DRY_RUN"},
    ]
    telem = compute_telemetry_summary(audit_rows, results["hold"])
    assert telem["total_inspected"] == 3
    assert telem["supported_count"] == 2
    assert telem["unsupported_count"] == 1
    assert telem["pass_count"] == 1
    assert telem["hold_count"] == 1
    assert telem["n8n_dry_run"] == 1

    assert app.N8N_WORKFLOW_PATH.is_file(), "Missing n8n workflow JSON"
    wf = json.loads(app.N8N_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert wf["name"] == "Impeller QC Smart Factory Router"

    css = build_smart_factory_css(ROOT_DIR)
    assert ".stApp::before" in css
    assert "position: fixed;" in css

    bench = load_benchmark_data(base_dir=ROOT_DIR)
    assert bench["executive_kpis"]["mobilenetv2_accuracy_pct"] == 99.14

    csv_text = audit_log_to_csv_bytes([
        {
            "timestamp": "2026-12-11 00:00:00 UTC",
            "image_id": "Casting Test #0001 [id:109108f2]",
            "source": "dataset_casting",
            "stage1_score": 0.9999,
            "defect_score": 0.9950,
            "route": "HOLD",
            "operator_decision": "Confirmed Hold",
            "operator_note": "Checked at station",
            "latency_ms": 75.0,
            "n8n_status": "SKIPPED",
        }
    ]).decode("utf-8")
    assert "operator_decision" in csv_text
    assert "Confirmed Hold" in csv_text

    ticket = build_inspection_ticket_html(
        results["hold"],
        hold_bytes,
        {"id": "sample_hold.jpeg", "source": "quick"},
        gradcam_png_bytes=cam_res["overlay_png_bytes"],
        operator_disposition={"decision": "Confirmed Hold", "note": "OK"},
    ).decode("utf-8")
    assert "Pump Impeller QC Inspection Ticket" in ticket
    print("PASS: Grad-CAM, telemetry, n8n dry-run, benchmark loader, CSV disposition, and QC ticket verified.")


def test_gemini_live_and_fallback(pass_result):
    print("\n--- 4. Testing Gemini Live Explanation & Fallback ---")
    res_live = app.generate_gemini_qa_summary(pass_result)
    print(f"Live Gemini source={res_live['source']} label={res_live['label']}")
    print(f"Summary: {res_live['summary']}")
    assert res_live["success"] is True

    res_fallback = app.generate_gemini_qa_summary(
        pass_result, simulation={"primary": "404", "fallback": "mock_success"}
    )
    assert res_fallback["fallback_used"] is True
    assert res_fallback["model_used"] == "gemini-3.1-flash-lite"
    print("PASS: Primary 404 fell back to gemini-3.1-flash-lite.")

    res_local = app.generate_gemini_qa_summary(pass_result, simulation="both_fail")
    assert res_local["is_local"] is True
    assert res_local["label"] == "Local summary"
    assert "Pass candidate. Follow your normal release procedure." in res_local["summary"]
    print("PASS: Dual failure triggered deterministic Local summary guardrail.")


def test_held_out_bundles_and_attribution():
    print("\n--- 5. Testing Held-Out Test Bundles & Manifest Splits ---")
    assert app.CASTING_HELD_OUT_ZIP.is_file(), "Missing casting_held_out_test.zip"
    assert app.UNSUPP_HELD_OUT_ZIP.is_file(), "Missing unsupported_held_out_test.zip"

    with zipfile.ZipFile(app.CASTING_HELD_OUT_ZIP, "r") as zf:
        names = zf.namelist()
        assert "casting_test_ground_truth.csv" in names
        assert "ATTRIBUTION.md" in names
        img_names = [n for n in names if n.startswith("images/")]
        assert len(img_names) == 1041

    with zipfile.ZipFile(app.UNSUPP_HELD_OUT_ZIP, "r") as zf:
        names = zf.namelist()
        assert "unsupported_test_ground_truth.csv" in names
        assert "ATTRIBUTION.md" in names
        img_names = [n for n in names if n.startswith("images/")]
        assert len(img_names) == 17

    cat = app.load_test_catalog()
    assert cat["split_counts"] == {"train": 5199, "validation": 1044, "test": 1041}
    assert cat["unsupp_counts"] == {"train": 60, "validation": 13, "test": 17}
    assert len(cat["casting"]) == 1041
    assert len(cat["unsupported"]) == 17
    raw = app.read_test_image_bytes(cat["casting"][0])
    assert hashlib.sha256(raw).hexdigest() == cat["casting"][0]["sha256"]
    print("PASS: Held-out ZIPs (1,041 + 17) and manifests verified with exact SHA-256 preservation.")


if __name__ == "__main__":
    test_gemini_config()
    results = test_four_quick_examples_automated()
    test_gradcam_telemetry_and_n8n(results)
    test_gemini_live_and_fallback(results["pass"])
    test_held_out_bundles_and_attribution()
    print("\n" + "=" * 60)
    print("ALL STREAMLIT APP UNIT TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)

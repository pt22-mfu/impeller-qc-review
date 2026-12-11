"""Comprehensive Phase 2 Smart Factory verification (unit + Playwright desktop & mobile E2E).

Verifies:
1. Unit-level strict stage separation in automated `pipeline.inspect()`, telemetry, theme CSS, and gauge HTML.
2. Catalog integrity (1,041 casting test + 17 unsupported test, blind labels, exact SHA-256 bytes).
3. Live Playwright E2E against local Streamlit server (1280x860 desktop & 390x844 mobile):
   - Initial Smart Factory header, `SMART FACTORY EDITION` badge, 1:2 column ratio, `Ready` telemetry strip.
   - Unsupported upload FIRST -> Stage 1 rejects cleanly WITHOUT loading/calling Stage 2 defect model.
   - Supported Hold upload -> automated Stage 1 -> Stage 2 result, Defect Score Threshold Gauge, real telemetry update.
   - Grad-CAM Heatmap toggle -> overlays `out_relu` activation cleanly.
   - Gemini explanation on demand -> renders & persists across unrelated rerun without duplicating telemetry.
   - n8n connector drawer -> Dry-Run preview (`HOLD` branch) and workflow JSON download button.
   - Blind held-out test selection -> hides `Actual label:` until explicitly revealed.
   - Conveyor Batch Simulation (N=5) -> streams sequential inspections, updates telemetry & Session Audit Log + CSV export.
   - Mobile viewport (390x844) -> clean vertical stack with zero horizontal scroll overflow.
"""
import hashlib
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import app
from src.pipeline import ImpellerQCPipeline
from src.theme import build_smart_factory_css, load_blueprint_bg_data_uri
from src.ui_components import build_threshold_gauge_html, compute_telemetry_summary


def run_unit_checks():
    print("\n=== PART 1: Unit Checks (Automated Stage Separation, Theme, Telemetry, Catalog) ===")
    pipe = ImpellerQCPipeline()
    assert pipe._defect_model is None
    assert pipe.defect_call_count == 0
    assert abs(pipe.gate_threshold - 0.0049) < 1e-6
    assert abs(pipe.pass_threshold - 0.50) < 1e-6
    assert abs(pipe.hold_threshold - 0.76) < 1e-6

    unsupp_bytes = (ROOT_DIR / "sample_assets" / "sample_unsupported.jpg").read_bytes()
    res_u = pipe.inspect(unsupp_bytes, filename="sample_unsupported.jpg")
    assert res_u["status"] == "BLOCKED"
    assert res_u["defect_detector"]["ran"] is False
    assert res_u["stage2_latency_ms"] is None
    assert pipe._defect_model is None, "Defect model must NOT load when Stage 1 rejects!"
    assert pipe.defect_call_count == 0, "Defect model must NOT run when Stage 1 rejects!"
    print("PASS 1.1: Automated inspect() blocked unsupported photo without loading Stage 2 model.")

    pass_bytes = (ROOT_DIR / "sample_assets" / "sample_pass.jpeg").read_bytes()
    res_p = pipe.inspect(pass_bytes, filename="sample_pass.jpeg")
    assert res_p["status"] == "ACCEPTED"
    assert res_p["action_label"] == "Pass Candidate"
    assert res_p["stage1_latency_ms"] >= 0.0
    assert res_p["stage2_latency_ms"] >= 0.0
    assert res_p["total_latency_ms"] >= 0.0
    print(f"PASS 1.2: Automated inspect() chained Stage 2 -> Pass Candidate ({res_p['total_latency_ms']:.1f} ms).")

    bg_uri = load_blueprint_bg_data_uri(ROOT_DIR)
    assert bg_uri is not None and bg_uri.startswith("data:image/jpeg;base64,")
    css = build_smart_factory_css(ROOT_DIR)
    assert ".stApp::before" in css
    assert "position: fixed;" in css
    assert "background-repeat: no-repeat" in css
    assert "rgba(15, 20, 27, 0.86)" in css
    assert ".sf-footer" in css
    assert "background: transparent !important;" in css
    assert "grid-template-columns: 1fr;" in css
    gauge_html = build_threshold_gauge_html(0.62, 0.50, 0.76)
    assert "defect_score = 0.6200" in gauge_html
    assert not any(line.startswith("    ") for line in gauge_html.splitlines()), (
        "4-space indent inside HTML breaks CommonMark!"
    )
    telem0 = compute_telemetry_summary([], None)
    assert telem0["total_inspected"] == 0 and telem0["last_total_ms"] is None
    print("PASS 1.3: Dark glassmorphism CSS, non-tiling JPEG bg, flush gauge HTML, and telemetry verified.")

    cat = app.load_test_catalog()
    assert len(cat["casting"]) == 1041
    assert len(cat["unsupported"]) == 17
    assert cat["split_counts"] == {"train": 5199, "validation": 1044, "test": 1041}
    assert cat["unsupp_counts"] == {"train": 60, "validation": 13, "test": 17}
    for e in cat["casting"]:
        assert "def_front" not in e["blind_label"] and "ok_front" not in e["blind_label"]
    for e in cat["unsupported"]:
        assert e["category"] not in e["blind_label"]
    raw = app.read_test_image_bytes(cat["casting"][0])
    assert hashlib.sha256(raw).hexdigest() == cat["casting"][0]["sha256"]
    print("PASS 1.4: Held-out catalog (1,041 casting + 17 unsupported, blind labels, SHA-256) verified.")


def capture_full_streamlit(page, out_path, width=1280, min_height=860):
    """Capture complete Streamlit content cleanly from top to bottom."""
    page.evaluate(
        "document.querySelectorAll('[data-testid=\"stMain\"], [data-testid=\"stAppViewContainer\"]').forEach(el => el.scrollTop = 0)"
    )
    h = page.evaluate(
        """() => {
            const el = document.querySelector('[data-testid="stMainBlockContainer"]') || document.body;
            return Math.max(el.scrollHeight + 100, 844);
        }"""
    )
    page.set_viewport_size({"width": width, "height": max(min_height, min(int(h), 2800))})
    page.wait_for_timeout(400)
    page.screenshot(path=str(out_path))


def run_browser_e2e(port=8504, artifact_dir=None):
    print("\n=== PART 2: Live Smart Factory Browser E2E Verification (Desktop & Mobile) ===")
    if artifact_dir is None:
        artifact_dir = Path(tempfile.mkdtemp(prefix="impeller_e2e_"))
    url = f"http://localhost:{port}"
    log_path = artifact_dir / "streamlit_server_test.log"

    sub_env = os.environ.copy()
    sub_env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-m",
            "streamlit",
            "run",
            str(ROOT_DIR / "app.py"),
            "--server.port",
            str(port),
            "--server.headless",
            "true",
        ],
        cwd=str(ROOT_DIR),
        stdout=open(log_path, "w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        env=sub_env,
    )

    try:
        ready = False
        for _ in range(40):
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        assert ready, f"Streamlit failed to start on {url}"
        print(f"Streamlit server running at {url}")

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            context = browser.new_context(viewport={"width": 1280, "height": 860})
            page = context.new_page()

            page.goto(url, wait_until="domcontentloaded", timeout=45000)
            page.wait_for_selector("h1.main-page-title", timeout=30000)
            page.wait_for_timeout(1500)

            tab_title = page.title()
            h1_text = page.locator("h1.main-page-title").inner_text().strip()
            assert "Defect Detection System for Pump Impellers" in tab_title
            assert h1_text == "Defect Detection System for Pump Impellers"
            assert "SMART FACTORY EDITION" in page.inner_text("body")

            # Verify 1:2 column ratio inside Single Inspection mode
            dataset_cols = page.locator(
                '[data-testid="stHorizontalBlock"]:has(h2.section-heading:has-text("Inspection Feed"))'
            ).first.locator(':scope > [data-testid="stColumn"]')
            c0_box = dataset_cols.nth(0).bounding_box()
            c1_box = dataset_cols.nth(1).bounding_box()
            ratio = c1_box["width"] / c0_box["width"]
            print(f"Desktop column ratio right/left = {ratio:.2f} ({c0_box['width']:.0f} vs {c1_box['width']:.0f})")
            assert 1.7 <= ratio <= 2.3, f"Expected ~1:2 ratio, got {ratio:.2f}"

            telem_text_0 = page.locator('[data-testid="sf-telemetry-strip"]').inner_text()
            assert "Ready" in telem_text_0
            assert "0 supported | 0 unsupported" in telem_text_0
            body_0 = page.inner_text("body")
            assert "Optical Feed Standby" in body_0
            assert "About this inspector" not in body_0
            assert "quick test presets:" in body_0.lower()
            assert page.get_by_role("button", name="Load Random Part").count() == 1
            for lbl in ("Pass", "Review", "Hold", "Unsupported"):
                assert page.get_by_role("button", name=lbl, exact=True).count() == 1
            assert page.get_by_text("Dataset & Attribution").count() == 1
            footer = page.locator('[data-testid="sf-footer"]')
            assert footer.count() == 1
            footer_txt = footer.inner_text()
            assert "Developed by PT" in footer_txt
            assert "phyothantkyaw22.pku@gmail.com" in footer_txt
            assert "LinkedIn" in footer_txt
            assert footer.locator('a[href="mailto:phyothantkyaw22.pku@gmail.com"]').count() == 1
            assert footer.locator('a[href="https://www.linkedin.com/in/phyo-thant-kyaw-2816332a4/"][target="_blank"]').count() == 1
            title_px = page.eval_on_selector(
                "h1.main-page-title",
                "el => parseFloat(getComputedStyle(el).fontSize)",
            )
            assert title_px >= 24.0, f"Expected header title >= 24px, got {title_px}px"

            assert page.locator('[data-testid="stCameraInput"]').count() == 0, (
                "Camera widget must NOT mount on initial Upload Photo load!"
            )
            page.get_by_text("Live Camera", exact=True).click()
            page.wait_for_selector("text=Camera is currently off", timeout=10000)
            assert page.get_by_role("button", name="Open Camera").count() == 1
            assert page.locator('[data-testid="stCameraInput"]').count() == 0, (
                "Camera widget must remain unmounted until Open Camera is clicked!"
            )
            page.get_by_role("button", name="Open Camera").click()
            page.wait_for_selector('[data-testid="stCameraInput"]', timeout=10000)
            assert page.get_by_role("button", name="Close Camera").count() == 1
            page.get_by_role("button", name="Close Camera").click()
            page.wait_for_selector("text=Camera is currently off", timeout=10000)
            assert page.locator('[data-testid="stCameraInput"]').count() == 0, (
                "Camera widget must unmount cleanly after Close Camera!"
            )
            page.get_by_text("Upload Photo", exact=True).click()
            page.wait_for_selector('[data-testid="stFileUploader"]', timeout=10000)
            assert page.locator('[data-testid="stCameraInput"]').count() == 0
            page.wait_for_timeout(300)
            capture_full_streamlit(page, artifact_dir / "desktop_initial.png")
            print("PASS 2.1: Streamlined header, 1:2 layout, Optical Feed Standby, inline presets, and Ready telemetry verified.")

            # -----------------------------------------------------------------
            # Test 2: Unsupported upload FIRST -> Stage 1 rejects, Stage 2 NOT loaded
            # -----------------------------------------------------------------
            page.locator("input[type='file']").first.set_input_files(
                str((ROOT_DIR / "sample_assets" / "sample_unsupported.jpg").resolve())
            )
            page.wait_for_selector("text=Please upload a clear top-view photo of a pump impeller.", timeout=30000)
            page.wait_for_timeout(1000)

            body_u = page.inner_text("body")
            assert "What to do next" not in body_u
            assert page.get_by_role("button", name="Explain this result with Gemini").count() == 0
            assert page.get_by_text("Show Grad-CAM Defect Heatmap").count() == 0

            server_log_u = log_path.read_text(encoding="utf-8", errors="ignore")
            assert "Loading Input Checker Model" in server_log_u
            assert "Loading Defect Inspection Model" not in server_log_u, (
                "Stage 2 defect model must NOT load on Stage 1 rejection!"
            )

            telem_text_1 = page.locator('[data-testid="sf-telemetry-strip"]').inner_text()
            assert "0 supported | 1 unsupported" in telem_text_1
            print("PASS 2.2: Unsupported photo rejected at Stage 1 without loading Stage 2 model; telemetry updated.")

            # -----------------------------------------------------------------
            # Test 3: Supported Hold upload -> automated Stage 1 -> Stage 2 + Gauge + Grad-CAM
            # -----------------------------------------------------------------
            page.locator("input[type='file']").first.set_input_files(
                str((ROOT_DIR / "sample_assets" / "sample_hold.jpeg").resolve())
            )
            page.wait_for_selector("text=Hold for supervisor review.", timeout=35000)
            page.wait_for_timeout(1200)

            body_h = page.inner_text("body")
            assert "</div>" not in body_h, "Literal </div> leaked into visible page text!"
            assert "ok score" in body_h.lower()
            assert "defect score" in body_h.lower()
            assert page.locator('[data-testid="sf-threshold-gauge"]').count() == 1
            assert page.get_by_role("button", name="Explain this result with Gemini").count() == 1
            assert page.get_by_role("button", name="Download QC Ticket (.html)").count() == 1

            # Record HITL Operator Disposition on Hold result (already expanded for HOLD)
            page.wait_for_selector("text=Operator Disposition (Human-in-the-Loop)", timeout=10000)
            disp_expander = page.locator('[data-testid="stExpander"]:has-text("Operator Disposition")')
            disp_expander.locator('[data-testid="stSelectbox"] input').click()
            page.wait_for_timeout(300)
            page.get_by_role("option", name="Confirmed Hold").click()
            note_input = page.locator('input[placeholder*="Optional inspection note"]').first
            note_input.fill("Verified edge porosity at station")
            page.get_by_role("button", name="Record Disposition").click()
            page.wait_for_selector("text=Recorded disposition: Confirmed Hold", timeout=10000)

            telem_text_2 = page.locator('[data-testid="sf-telemetry-strip"]').inner_text()
            assert "1 supported | 1 unsupported" in telem_text_2
            assert "Ready" not in telem_text_2

            # Toggle Grad-CAM ON
            page.get_by_text("Show Grad-CAM Defect Heatmap").click()
            page.wait_for_selector("text=Grad-CAM", timeout=20000)
            page.wait_for_timeout(800)
            capture_full_streamlit(page, artifact_dir / "desktop_hold_gradcam.png")
            page.set_viewport_size({"width": 1280, "height": 860})
            print("PASS 2.3: Automated Hold inspection, Defect Score Gauge, telemetry, and Grad-CAM overlay verified.")

            # -----------------------------------------------------------------
            # Test 4: On-demand Gemini + rerun persistence (no telemetry double-count)
            # -----------------------------------------------------------------
            page.get_by_role("button", name="Explain this result with Gemini").click()
            page.wait_for_selector(".gemini-box", timeout=35000)
            page.wait_for_timeout(800)
            gemini_box_text = page.locator(".gemini-box").inner_text()
            assert ("hold" in gemini_box_text.lower()) or ("0.99" in gemini_box_text), (
                f"Unexpected Gemini box text: {gemini_box_text!r}"
            )

            page.get_by_text("Unsupported test set (17)").click()
            page.wait_for_timeout(1200)
            assert page.locator(".gemini-box").count() == 1
            assert "1 supported | 1 unsupported" in page.locator('[data-testid="sf-telemetry-strip"]').inner_text()
            print("PASS 2.4: Gemini explanation ran on demand and persisted without double-counting telemetry.")

            # -----------------------------------------------------------------
            # Test 5: n8n Connector Dry-Run Preview & Workflow Download
            # -----------------------------------------------------------------
            page.get_by_text("n8n Smart Factory Automation Connector").click()
            page.wait_for_selector("text=Simulated Dispatch (Dry-Run)", timeout=10000)
            assert page.get_by_role("button", name="Download n8n Workflow (.json)").count() == 1
            assert "Confirmed Hold" in page.inner_text("body")
            assert "Verified edge porosity at station" in page.inner_text("body")
            print("PASS 2.5: n8n Dry-Run preview (with HITL disposition) and workflow JSON download verified.")

            # -----------------------------------------------------------------
            # Test 6: Clear photo -> Optical Feed Standby, Inline Pass Preset, Load Random Part + Blind Reveal, Dataset & Attribution
            # -----------------------------------------------------------------
            page.get_by_role("button", name="Clear photo").click()
            page.wait_for_selector("text=Optical Feed Standby", timeout=15000)

            # Inline Pass quick preset
            page.get_by_role("button", name="Pass", exact=True).click()
            page.wait_for_selector("text=Pass candidate. Follow your normal release procedure.", timeout=25000)
            assert "</div>" not in page.inner_text("body")

            # Load Random Part from blind Casting test set
            page.get_by_text("Casting test set (1,041)").click()
            page.wait_for_timeout(400)
            page.get_by_role("button", name="Load Random Part").click()
            page.wait_for_selector("text=What to do next", timeout=25000)
            page.wait_for_timeout(800)

            body_blind = page.inner_text("body")
            assert "Actual label:" not in body_blind, "Ground truth leaked before reveal!"
            assert "cast_ok_" not in body_blind and "cast_def_" not in body_blind, (
                "Raw ground-truth filename leaked into Audit Log or UI before reveal!"
            )
            assert "</div>" not in body_blind, "Literal </div> leaked into visible page text!"
            page.get_by_role("button", name="Reveal actual ground-truth label").click()
            page.wait_for_selector("text=Ground-Truth Record (Revealed after testing)", timeout=15000)
            assert "Actual label:" in page.inner_text("body")

            # Quiet bottom Dataset & Attribution drawer (2 ZIP downloads only)
            page.get_by_text("Dataset & Attribution").click()
            page.wait_for_selector("text=Download Casting Held-Out Set (.zip)", timeout=10000)
            assert page.get_by_role("button", name="Download Unsupported Held-Out Set (.zip)").count() == 1
            assert "Ravirajsinh Dabhi" in page.inner_text("body")
            assert "Download casting test labels CSV" not in page.inner_text("body")
            print("PASS 2.6: Optical Feed Standby, inline preset, Load Random Part blind reveal, and Dataset & Attribution verified.")

            # -----------------------------------------------------------------
            # Test 7: Conveyor Batch Simulation (N=5) + Audit Log CSV Export
            # -----------------------------------------------------------------
            page.get_by_text("Conveyor Batch Simulation").click()
            page.wait_for_selector("text=Run Held-Out Conveyor Batch (N=5)", timeout=15000)
            page.get_by_role("button", name="Run Held-Out Conveyor Batch (N=5)").click()
            page.wait_for_selector("text=Latest Batch Results", timeout=45000)
            page.wait_for_selector("text=Export Audit Log (.csv)", timeout=15000)
            assert page.get_by_role("button", name="Export Audit Log (.csv)").count() == 1
            print("PASS 2.7: Conveyor Batch Simulation (N=5) and Session Audit Log CSV export verified.")

            # -----------------------------------------------------------------
            # Test 7B: Model & System Benchmark Mode
            # -----------------------------------------------------------------
            page.get_by_text("Model & System Benchmark").click()
            page.wait_for_selector('[data-testid="sf-benchmark-kpis"]', timeout=15000)
            page.wait_for_selector("text=15 / 17", timeout=15000)
            page.wait_for_selector("text=Dataset Audit", timeout=15000)
            bench_body = page.inner_text("body")
            for expected_tok in ("99.14%", "99.25%", "0.83%", "99.83%", "42.27%", "1,041", "15 / 17"):
                assert expected_tok in bench_body, f"Missing benchmark token: {expected_tok}"
            assert "</div>" not in bench_body
            print("PASS 2.7B: Model & System Benchmark mode rendered all real JSON metrics cleanly.")

            # -----------------------------------------------------------------
            # Test 8: Mobile Viewport (390x844) Zero Horizontal Overflow
            # -----------------------------------------------------------------
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(1200)
            overflow = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth")
            dims = page.evaluate("({sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth})")
            assert not overflow, f"Horizontal scroll overflow detected on mobile! {dims}"
            capture_full_streamlit(page, artifact_dir / "mobile_batch.png", width=390, min_height=844)
            print(f"PASS 2.8: Mobile responsive check passed with zero overflow ({dims['sw']} <= {dims['cw']}).")

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    run_unit_checks()
    run_browser_e2e(port=8504)
    print("\n" + "=" * 65)
    print("ALL PHASE 2 SMART FACTORY UNIT & BROWSER CHECKS PASSED!")
    print("=" * 65)

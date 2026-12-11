"""Defect Detection System for Pump Impellers — Smart Factory Portfolio Edition.

Automated two-stage QC orchestrator powered by `pipeline.py` and `src/*`:
1. Automated Stage 1 Eligibility Gatekeeper -> conditional Stage 2 Defect Classifier (`pipeline.inspect()`).
2. Real-time session telemetry, 3-node pipeline stepper, Defect Score Threshold Gauge, and audit log.
3. On-demand Grad-CAM visual heatmap overlay (`src/gradcam.py`).
4. On-demand Gemini plain-English explanation with local guardrail (`src/gemini_client.py`).
5. Conveyor Batch Simulation (multi-upload or held-out stream) & n8n webhook connector (`src/n8n_client.py`).
"""
from datetime import datetime, timezone
import hashlib
import html
import io
import json
import os
import random
import sys
from pathlib import Path

from PIL import Image
import streamlit as st
from src.benchmark import load_benchmark_data
from src.catalog import (
    BASE_DIR,
    CASTING_HELD_OUT_ZIP,
    ORIG_CASTING_ZIP,
    ORIG_UNSUPP_ZIP,
    QUICK_EXAMPLES,
    SPLIT_MANIFEST_PATH,
    UNSUPP_HELD_OUT_ZIP,
    UNSUPP_MANIFEST_PATH,
    get_ground_truth_csv_bytes as _get_ground_truth_csv_bytes,
    load_test_catalog as _load_test_catalog,
    read_test_image_bytes,
)
from src.gemini_client import (
    generate_gemini_qa_summary,
    get_gemini_config,
)
from src.gradcam import generate_gradcam_overlay
from src.n8n_client import (
    build_n8n_payload,
    dispatch_to_n8n,
    should_trigger,
    validate_webhook_url,
)
from src.pipeline import ImpellerQCPipeline
from src.report_export import build_inspection_ticket_html
from src.theme import inject_smart_factory_theme
from src.ui_components import (
    compute_telemetry_summary,
    render_audit_log_section,
    render_benchmark_view,
    render_footer,
    render_gemini_card,
    render_header_banner,
    render_inspection_result_card,
    render_optical_standby_card,
    render_pipeline_stepper,
    render_telemetry_strip,
)

N8N_WORKFLOW_PATH = BASE_DIR / "integrations" / "n8n" / "impeller_qc_workflow.json"

TRIGGER_MODE_LABELS = {
    "Hold Only": "hold_only",
    "Hold + Manual Review": "hold_and_review",
    "All Inspections": "all",
}

st.set_page_config(
    page_title="Defect Detection System for Pump Impellers — Smart Factory Edition",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading gatekeeper and defect models...")
def load_pipeline():
    """Load and cache the two-stage inspection pipeline."""
    return ImpellerQCPipeline()


@st.cache_data
def load_test_catalog():
    """Load frozen manifests and prepare blind reviewer test catalogs (interleaved by SHA-256)."""
    return _load_test_catalog(base_dir=BASE_DIR)


@st.cache_data
def get_ground_truth_csv_bytes(kind):
    """Extract standalone held-out ground-truth CSV bytes from the held-out archive."""
    return _get_ground_truth_csv_bytes(kind, base_dir=BASE_DIR)


@st.cache_data
def get_benchmark_data():
    """Load authoritative model benchmarks and dataset audit metrics from outputs/."""
    return load_benchmark_data(base_dir=BASE_DIR)


def _lookup_initial_secret(key_name: str, default: str = "") -> str:
    """Safely inspect environment variables then Streamlit secrets without crashing outside runtime."""
    env_val = os.environ.get(key_name)
    if env_val:
        return env_val.strip()
    try:
        if hasattr(st, "secrets") and st.secrets is not None and key_name in st.secrets:
            val = st.secrets[key_name]
            if isinstance(val, str):
                return val.strip()
    except Exception:
        pass
    return default


def _init_session_state():
    defaults = {
        "active_photo_id": None,
        "active_bytes": None,
        "active_caption": None,
        "active_internal_name": None,
        "active_source_kind": None,
        "active_sha256": None,
        "active_dataset_entry": None,
        "inspection_result": None,
        "gemini_result": None,
        "label_revealed": False,
        "gradcam_toggle_key": 0,
        "gradcam_cache": {},
        "active_n8n_dispatch": None,
        "active_n8n_payload": None,
        "active_log_index": None,
        "active_operator_disposition": {"decision": "Pending", "note": ""},
        "uploader_key": 0,
        "camera_input_key": 0,
        "camera_active": False,
        "acquisition_mode": "Upload Photo",
        "casting_select_key": 0,
        "unsupp_select_key": 0,
        "disposition_key": 0,
        "gemini_call_count": 0,
        "workspace_mode": "Single Inspection",
        "audit_log": [],
        "batch_results": [],
        "n8n_webhook_url": _lookup_initial_secret("N8N_WEBHOOK_URL", ""),
        "n8n_secret": _lookup_initial_secret("N8N_WEBHOOK_SECRET", ""),
        "n8n_trigger_label": "Hold Only",
        "n8n_auto_dispatch": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _resolve_route(inspection_result: dict) -> str:
    gate = inspection_result.get("gatekeeper", {})
    action = (inspection_result.get("final_action") or "").upper()
    if action == "BLOCKED" or not gate.get("accepted", False):
        return "UNSUPPORTED"
    return action or "UNKNOWN"


def run_automated_inspection(
    pipeline: ImpellerQCPipeline,
    img_bytes: bytes,
    display_id: str,
    source_kind: str,
    internal_filename: str = "",
    sha256_hex: str | None = None,
) -> tuple[dict, dict, dict, dict]:
    """Run automated pipeline.inspect(), prepare n8n payload/dispatch, and build blind-safe audit row."""
    res = pipeline.inspect(img_bytes, filename=internal_filename)
    sha_val = sha256_hex or hashlib.sha256(img_bytes).hexdigest()
    route = _resolve_route(res)

    payload = build_n8n_payload(
        res,
        image_meta={"id": display_id, "source": source_kind, "sha256": sha_val},
        gemini_summary=None,
        operator_disposition={"decision": "Pending", "note": ""},
    )

    trigger_mode = TRIGGER_MODE_LABELS.get(
        st.session_state.get("n8n_trigger_label", "Hold Only"), "hold_only"
    )
    auto_dispatch = bool(st.session_state.get("n8n_auto_dispatch", False))
    webhook_url = (st.session_state.get("n8n_webhook_url") or "").strip()
    secret_hdr = (st.session_state.get("n8n_secret") or "").strip()

    if auto_dispatch and should_trigger(route, trigger_mode):
        dispatch_res = dispatch_to_n8n(
            payload,
            webhook_url=webhook_url or None,
            secret_header=secret_hdr or None,
            dry_run=(not bool(webhook_url)),
            timeout=5,
        )
    else:
        dispatch_res = {
            "ok": True,
            "status": "SKIPPED",
            "http_status": None,
            "routed_branch": route,
            "payload": payload,
            "response_body": None,
            "latency_ms": 0.0,
            "error": None,
        }

    gate = res.get("gatekeeper", {})
    det = res.get("defect_detector", {})
    p_supp = gate.get("supported_probability")
    p_def = det.get("defective_probability") if det.get("ran") else None

    audit_row = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "image_id": display_id,
        "source": source_kind,
        "stage1_score": round(float(p_supp), 4) if p_supp is not None else None,
        "defect_score": round(float(p_def), 4) if p_def is not None else None,
        "route": route,
        "operator_decision": "Pending",
        "operator_note": "",
        "latency_ms": res.get("total_latency_ms"),
        "stage1_latency_ms": res.get("stage1_latency_ms"),
        "stage2_latency_ms": res.get("stage2_latency_ms"),
        "n8n_status": dispatch_res["status"],
    }
    return res, payload, dispatch_res, audit_row


def set_active_photo(
    pipeline: ImpellerQCPipeline,
    img_bytes: bytes,
    photo_id: str,
    caption: str,
    source_kind: str,
    internal_filename: str = "",
    dataset_entry: dict | None = None,
):
    """Activate photo, reset prior Gemini/reveal/Grad-CAM toggle, and run automated inspection."""
    sha_hex = (
        dataset_entry["sha256"]
        if dataset_entry and dataset_entry.get("sha256")
        else hashlib.sha256(img_bytes).hexdigest()
    )

    st.session_state["active_photo_id"] = photo_id
    st.session_state["active_bytes"] = img_bytes
    st.session_state["active_caption"] = caption
    st.session_state["active_internal_name"] = internal_filename
    st.session_state["active_source_kind"] = source_kind
    st.session_state["active_sha256"] = sha_hex
    st.session_state["active_dataset_entry"] = dataset_entry
    st.session_state["gemini_result"] = None
    st.session_state["label_revealed"] = False
    st.session_state["gradcam_toggle_key"] += 1
    st.session_state["disposition_key"] += 1
    st.session_state["active_operator_disposition"] = {"decision": "Pending", "note": ""}

    if source_kind != "upload":
        st.session_state["uploader_key"] += 1
    if source_kind != "camera":
        st.session_state["camera_active"] = False
        st.session_state["camera_input_key"] += 1
    if source_kind != "dataset_casting":
        st.session_state["casting_select_key"] += 1
    if source_kind != "dataset_unsupported":
        st.session_state["unsupp_select_key"] += 1

    display_id = (
        dataset_entry["blind_label"]
        if dataset_entry is not None
        else (internal_filename or caption or photo_id)
    )
    res, payload, dispatch_res, audit_row = run_automated_inspection(
        pipeline=pipeline,
        img_bytes=img_bytes,
        display_id=display_id,
        source_kind=source_kind,
        internal_filename=internal_filename,
        sha256_hex=sha_hex,
    )
    st.session_state["inspection_result"] = res
    st.session_state["active_n8n_payload"] = payload
    st.session_state["active_n8n_dispatch"] = dispatch_res
    st.session_state["audit_log"].append(audit_row)
    st.session_state["active_log_index"] = len(st.session_state["audit_log"]) - 1


def clear_active_photo():
    """Clear active single-part inspection state while keeping session telemetry & audit log."""
    st.session_state["active_photo_id"] = None
    st.session_state["active_bytes"] = None
    st.session_state["active_caption"] = None
    st.session_state["active_internal_name"] = None
    st.session_state["active_source_kind"] = None
    st.session_state["active_sha256"] = None
    st.session_state["active_dataset_entry"] = None
    st.session_state["inspection_result"] = None
    st.session_state["gemini_result"] = None
    st.session_state["label_revealed"] = False
    st.session_state["gradcam_toggle_key"] += 1
    st.session_state["active_n8n_dispatch"] = None
    st.session_state["active_n8n_payload"] = None
    st.session_state["active_log_index"] = None
    st.session_state["active_operator_disposition"] = {"decision": "Pending", "note": ""}
    st.session_state["uploader_key"] += 1
    st.session_state["camera_active"] = False
    st.session_state["camera_input_key"] += 1
    st.session_state["disposition_key"] += 1
    st.session_state["casting_select_key"] += 1
    st.session_state["unsupp_select_key"] += 1


def _get_or_compute_gradcam(pipeline: ImpellerQCPipeline, photo_id: str, img_bytes: bytes, insp: dict):
    """Return cached Grad-CAM result per active_photo_id or compute lazily."""
    cache = st.session_state["gradcam_cache"]
    if photo_id in cache:
        return cache[photo_id]

    defect_model = pipeline._get_defect_model()
    cam_res = generate_gradcam_overlay(
        img_bytes,
        model=defect_model,
        model_path=pipeline.defect_model_path,
        alpha=0.45,
        eligibility_result=insp.get("gatekeeper"),
    )
    cache[photo_id] = cam_res
    return cam_res


def _render_single_inspection_mode(pipeline: ImpellerQCPipeline, catalog: dict):
    """Render 1:2 desktop single-part automated inspection view."""
    col_left, col_right = st.columns([1, 2], gap="large")

    # =========================================================================
    # LEFT COLUMN (1/3): Inspection Feed (Blind Held-Out Catalog, Random Part, Standby / Preview)
    # =========================================================================
    with col_left:
        st.markdown('<h2 class="section-heading">Inspection Feed</h2>', unsafe_allow_html=True)

        subset_choice = st.radio(
            "Held-out test split (ground-truth labels hidden):",
            options=[
                f"Casting test set ({len(catalog['casting']):,})",
                f"Unsupported test set ({len(catalog['unsupported'])})",
            ],
            horizontal=True,
            key="dataset_subset_radio",
        )

        is_casting_subset = "Casting test set" in subset_choice
        entries = catalog["casting"] if is_casting_subset else catalog["unsupported"]
        source_kind_sel = "dataset_casting" if is_casting_subset else "dataset_unsupported"
        id_prefix = "casting" if is_casting_subset else "unsupp"

        if st.button(
            "Load Random Part",
            type="secondary",
            key="btn_load_random_part",
            use_container_width=True,
        ):
            if entries:
                current_id = st.session_state.get("active_photo_id")
                pool = [e for e in entries if f"{id_prefix}:{e['sha256']}" != current_id] or entries
                entry = random.choice(pool)
                st.session_state["casting_select_key"] += 1
                st.session_state["unsupp_select_key"] += 1
                img_bytes = read_test_image_bytes(entry, base_dir=BASE_DIR)
                set_active_photo(
                    pipeline=pipeline,
                    img_bytes=img_bytes,
                    photo_id=f"{id_prefix}:{entry['sha256']}",
                    caption=entry["blind_label"],
                    source_kind=source_kind_sel,
                    internal_filename=entry["original_filename"],
                    dataset_entry=entry,
                )
                st.rerun()

        map_by_label = {e["blind_label"]: e for e in entries}
        if is_casting_subset:
            chosen_label = st.selectbox(
                "Select a held-out casting test image:",
                options=[e["blind_label"] for e in entries],
                index=None,
                placeholder="Choose or type ID / SHA prefix...",
                key=f"casting_select_{st.session_state['casting_select_key']}",
            )
        else:
            chosen_label = st.selectbox(
                "Select a held-out unsupported test image:",
                options=[e["blind_label"] for e in entries],
                index=None,
                placeholder="Choose from 17 unsupported test images...",
                key=f"unsupp_select_{st.session_state['unsupp_select_key']}",
            )

        if chosen_label is not None:
            entry = map_by_label[chosen_label]
            expected_id = f"{id_prefix}:{entry['sha256']}"
            if st.session_state["active_photo_id"] != expected_id:
                img_bytes = read_test_image_bytes(entry, base_dir=BASE_DIR)
                set_active_photo(
                    pipeline=pipeline,
                    img_bytes=img_bytes,
                    photo_id=expected_id,
                    caption=entry["blind_label"],
                    source_kind=source_kind_sel,
                    internal_filename=entry["original_filename"],
                    dataset_entry=entry,
                )
                st.rerun()

        # Optical Feed Standby (empty) OR Active Photo Preview + Grad-CAM Toggle
        active_bytes = st.session_state["active_bytes"]
        insp = st.session_state["inspection_result"]
        if active_bytes is None:
            render_optical_standby_card()
        else:
            stage2_ran = bool(
                insp and insp.get("status") == "ACCEPTED" and insp.get("defect_detector", {}).get("ran")
            )
            display_caption = st.session_state["active_caption"] or "Selected photo"
            preview_img = None
            gradcam_widget_key = f"gradcam_toggle_{st.session_state['gradcam_toggle_key']}"

            if stage2_ran and st.session_state.get(gradcam_widget_key, False):
                cam_res = _get_or_compute_gradcam(
                    pipeline,
                    st.session_state["active_photo_id"],
                    active_bytes,
                    insp,
                )
                if cam_res.get("success") and cam_res.get("overlay_image") is not None:
                    preview_img = cam_res["overlay_image"]
                    display_caption = f"{display_caption} · Grad-CAM ({cam_res.get('target_layer')})"
                else:
                    st.warning(cam_res.get("reason") or "Grad-CAM unavailable for this image.")

            if preview_img is None:
                try:
                    preview_img = Image.open(io.BytesIO(active_bytes))
                except Exception as exc:
                    st.error(f"Could not render preview image: {exc}")

            if preview_img is not None:
                st.image(preview_img, caption=display_caption, use_container_width=True)

            if stage2_ran:
                st.toggle(
                    "Show Grad-CAM Defect Heatmap",
                    key=gradcam_widget_key,
                    help="Overlay MobileNetV2 out_relu spatial gradient activation on the inspected impeller.",
                )

            if st.button("Clear photo", type="secondary", use_container_width=True):
                clear_active_photo()
                st.rerun()

    # =========================================================================
    # RIGHT COLUMN (2/3): Upload / Live Camera, Presets, Stepper, Result, HITL, Ticket & Gemini
    # =========================================================================
    with col_right:
        st.markdown('<h2 class="section-heading">Optical Acquisition &amp; Inspection</h2>', unsafe_allow_html=True)

        acq_mode = st.radio(
            "Acquisition Input",
            options=["Upload Photo", "Live Camera"],
            horizontal=True,
            key="acquisition_mode",
            label_visibility="collapsed",
        )
        if acq_mode == "Upload Photo":
            if st.session_state["camera_active"]:
                st.session_state["camera_active"] = False
                st.session_state["camera_input_key"] += 1

            uploaded = st.file_uploader(
                "Upload a photo",
                type=["jpg", "jpeg", "png"],
                key=f"photo_uploader_{st.session_state['uploader_key']}",
                label_visibility="collapsed",
            )

            if uploaded is not None:
                up_bytes = uploaded.getvalue()
                up_sha = hashlib.sha256(up_bytes).hexdigest()
                expected_up_id = f"upload:{uploaded.name}:{up_sha}"
                if st.session_state["active_photo_id"] != expected_up_id:
                    set_active_photo(
                        pipeline=pipeline,
                        img_bytes=up_bytes,
                        photo_id=expected_up_id,
                        caption=f"Uploaded: {uploaded.name}",
                        source_kind="upload",
                        internal_filename=uploaded.name,
                        dataset_entry=None,
                    )
                    st.rerun()
            elif st.session_state["active_source_kind"] == "upload":
                clear_active_photo()
                st.rerun()

            st.markdown('<div class="sf-presets-label">Quick test presets:</div>', unsafe_allow_html=True)
            preset_specs = [
                ("pass", "Pass"),
                ("review", "Review"),
                ("hold", "Hold"),
                ("unsupported", "Unsupported"),
            ]
            preset_cols = st.columns(4, gap="small")
            for col, (q_key, btn_label) in zip(preset_cols, preset_specs):
                q_info = QUICK_EXAMPLES[q_key]
                with col:
                    if st.button(
                        btn_label,
                        key=f"quick_btn_{q_key}",
                        type="secondary",
                        use_container_width=True,
                    ):
                        if q_info["path"].is_file():
                            set_active_photo(
                                pipeline=pipeline,
                                img_bytes=q_info["path"].read_bytes(),
                                photo_id=f"quick:{q_info['id']}",
                                caption=f"Quick preset: {btn_label}",
                                source_kind="quick",
                                internal_filename=q_info["filename"],
                            )
                            st.rerun()

        else:
            st.caption(
                "Capture a live snapshot — non-impeller objects or off-angle photos are automatically blocked by Stage 1 Input Checker."
            )
            if not st.session_state["camera_active"]:
                st.markdown(
                    "\n".join([
                        '<div class="sf-card" data-testid="sf-camera-standby">',
                        'Camera is currently off. Click <strong>Open Camera</strong> to capture a top-view impeller or test object.',
                        '</div>',
                    ]),
                    unsafe_allow_html=True,
                )
                open_lbl = (
                    "Retake / Open Camera"
                    if st.session_state["active_source_kind"] == "camera"
                    else "Open Camera"
                )
                if st.button(open_lbl, type="primary", key="btn_open_camera"):
                    st.session_state["camera_active"] = True
                    st.rerun()
            else:
                if st.button("Close Camera", type="secondary", key="btn_close_camera"):
                    st.session_state["camera_active"] = False
                    st.session_state["camera_input_key"] += 1
                    st.rerun()

                cam_snap = st.camera_input(
                    "Capture top-view impeller or test object",
                    key=f"camera_input_{st.session_state['camera_input_key']}",
                )
                if cam_snap is not None:
                    cam_bytes = cam_snap.getvalue()
                    cam_sha = hashlib.sha256(cam_bytes).hexdigest()
                    expected_cam_id = f"camera:{cam_sha}"
                    neutral_cam_label = f"Camera Capture [id:{cam_sha[:8]}]"
                    set_active_photo(
                        pipeline=pipeline,
                        img_bytes=cam_bytes,
                        photo_id=expected_cam_id,
                        caption=neutral_cam_label,
                        source_kind="camera",
                        internal_filename=neutral_cam_label,
                        dataset_entry=None,
                    )
                    st.session_state["camera_active"] = False
                    st.session_state["camera_input_key"] += 1
                    st.rerun()

        insp = st.session_state["inspection_result"]
        render_pipeline_stepper(insp, st.session_state.get("active_n8n_dispatch"))

        if st.session_state["active_bytes"] is None or insp is None:
            st.markdown(
                "\n".join([
                    '<div class="sf-card">',
                    '<strong>Automated Two-Stage QC Pipeline Ready</strong><br>',
                    'Upload a pump impeller photo above or select a held-out part from <strong>Inspection Feed</strong> ',
                    'to run Stage 1 Eligibility and Stage 2 Defect Scoring automatically.',
                    '</div>',
                ]),
                unsafe_allow_html=True,
            )
            return

        render_inspection_result_card(insp)

        stage2_ran = bool(
            insp.get("status") == "ACCEPTED" and insp.get("defect_detector", {}).get("ran")
        )
        if stage2_ran:
            is_priority_route = insp.get("final_action") in ("MANUAL_REVIEW", "HOLD")
            disp_state = st.session_state.get("active_operator_disposition", {"decision": "Pending", "note": ""})
            disp_k = st.session_state["disposition_key"]
            disp_options = ["Pending", "Confirmed Pass", "Confirmed Hold", "Override to Pass", "Scrap / Reject"]
            cur_idx = disp_options.index(disp_state["decision"]) if disp_state.get("decision") in disp_options else 0

            with st.expander("Operator Disposition (Human-in-the-Loop)", expanded=is_priority_route):
                d_col1, d_col2 = st.columns([1, 1.4], gap="medium")
                with d_col1:
                    chosen_dec = st.selectbox(
                        "Final Decision",
                        options=disp_options,
                        index=cur_idx,
                        key=f"disp_decision_{disp_k}",
                    )
                with d_col2:
                    note_val = st.text_input(
                        "Operator Note / Reason",
                        value=disp_state.get("note", ""),
                        placeholder="Optional inspection note or override reason...",
                        key=f"disp_note_{disp_k}",
                    )
                if st.button("Record Disposition", type="secondary", key="btn_record_disposition"):
                    new_disp = {"decision": chosen_dec, "note": note_val.strip()}
                    st.session_state["active_operator_disposition"] = new_disp
                    log_idx = st.session_state.get("active_log_index")
                    if log_idx is not None and 0 <= log_idx < len(st.session_state["audit_log"]):
                        st.session_state["audit_log"][log_idx]["operator_decision"] = chosen_dec
                        st.session_state["audit_log"][log_idx]["operator_note"] = note_val.strip()
                    if st.session_state.get("active_n8n_payload"):
                        st.session_state["active_n8n_payload"]["operator_disposition"] = new_disp
                    st.rerun()

                if (disp_state.get("decision") and disp_state["decision"] != "Pending") or disp_state.get("note"):
                    st.caption(
                        f"Recorded disposition: {disp_state.get('decision', 'Pending')}"
                        + (f" — {disp_state['note']}" if disp_state.get("note") else "")
                    )

        def _build_active_ticket_bytes():
            grad_bytes = None
            if stage2_ran:
                cam_res = _get_or_compute_gradcam(
                    pipeline,
                    st.session_state["active_photo_id"],
                    st.session_state["active_bytes"],
                    insp,
                )
                if cam_res.get("success"):
                    grad_bytes = cam_res.get("overlay_png_bytes")
            active_payload = st.session_state.get("active_n8n_payload") or {}
            img_meta = active_payload.get("image") or {
                "id": st.session_state.get("active_caption") or st.session_state.get("active_photo_id"),
                "source": st.session_state.get("active_source_kind") or "unknown",
                "sha256": st.session_state.get("active_sha256") or "",
            }
            return build_inspection_ticket_html(
                inspection_result=insp,
                image_bytes=st.session_state["active_bytes"],
                image_meta=img_meta,
                gradcam_png_bytes=grad_bytes,
                gemini_result=st.session_state.get("gemini_result"),
                operator_disposition=st.session_state.get("active_operator_disposition"),
                inspection_id=active_payload.get("inspection_id"),
                timestamp_utc=active_payload.get("timestamp_utc"),
            )

        act_col1, act_col2 = st.columns([1.2, 1], gap="small")
        if stage2_ran:
            with act_col1:
                if st.button(
                    "Explain this result with Gemini",
                    type="primary",
                    key="btn_explain_gemini",
                    use_container_width=True,
                ):
                    with st.spinner("Generating plain-English explanation..."):
                        st.session_state["gemini_call_count"] += 1
                        g_res = generate_gemini_qa_summary(insp)
                        st.session_state["gemini_result"] = g_res
                        if st.session_state.get("active_n8n_payload"):
                            st.session_state["active_n8n_payload"]["gemini_summary"] = g_res.get(
                                "raw_summary"
                            ) or g_res.get("summary")
                    st.rerun()

        ticket_col = act_col2 if stage2_ran else act_col1
        with ticket_col:
            st.download_button(
                label="Download QC Ticket (.html)",
                data=_build_active_ticket_bytes,
                file_name=f"impeller_qc_ticket_{(st.session_state.get('active_sha256') or 'part')[:8]}.html",
                mime="text/html",
                on_click="ignore",
                use_container_width=True,
            )

        if stage2_ran and st.session_state["gemini_result"] is not None:
            render_gemini_card(st.session_state["gemini_result"])

        entry = st.session_state.get("active_dataset_entry")
        if entry is not None:
            st.markdown("<hr style='margin: 14px 0 10px 0; border-top: 1px solid rgba(255, 255, 255, 0.10);'>", unsafe_allow_html=True)
            if not st.session_state["label_revealed"]:
                if st.button(
                    "Reveal actual ground-truth label", type="secondary", key="btn_reveal_label"
                ):
                    st.session_state["label_revealed"] = True
                    st.rerun()
            else:
                src_url = entry.get("source_url", "")
                safe_url = html.escape(src_url, quote=True)
                url_line = (
                    f"<br><strong>Source URL:</strong> <a href='{safe_url}' target='_blank' rel='noopener'>{safe_url}</a>"
                    if src_url
                    else ""
                )
                st.markdown(
                    "\n".join([
                        '<div class="panel-box">',
                        '<strong>Ground-Truth Record (Revealed after testing)</strong><br>',
                        f"<strong>Actual label:</strong> {html.escape(str(entry['actual_label']), quote=True)}<br>",
                        f"<strong>Original dataset path:</strong> <code>{html.escape(str(entry['original_path']), quote=True)}</code><br>",
                        f"<strong>Group ID:</strong> <code>{html.escape(str(entry['group_id']), quote=True)}</code> | "
                        f"<strong>SHA-256:</strong> <code>{html.escape(str(entry['sha256'][:16]), quote=True)}...</code><br>",
                        f"<strong>Attribution:</strong> {html.escape(str(entry['creator']), quote=True)} — "
                        f"{html.escape(str(entry['license']), quote=True)} ({html.escape(str(entry['source']), quote=True)}){url_line}",
                        '</div>',
                    ]),
                    unsafe_allow_html=True,
                )


def _render_batch_simulation_mode(pipeline: ImpellerQCPipeline, catalog: dict):
    """Render Conveyor Batch Simulation mode (multi-upload or held-out stream)."""
    st.markdown('<h2 class="section-heading">Conveyor Batch Simulation</h2>', unsafe_allow_html=True)
    col_up, col_stream = st.columns(2, gap="large")

    with col_up:
        st.markdown(
            "\n".join([
                '<div class="sf-card">',
                '<strong>Option A — Multi-File Production Batch</strong><br>',
                'Upload multiple impeller or shop-floor images to stream through Stage 1 &amp; Stage 2.',
                '</div>',
            ]),
            unsafe_allow_html=True,
        )
        batch_files = st.file_uploader(
            "Upload batch images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="batch_multi_uploader",
        )
        if st.button(
            "Run Uploaded Batch",
            type="primary",
            disabled=not bool(batch_files),
            key="btn_run_uploaded_batch",
            use_container_width=True,
        ):
            items = [
                (f.getvalue(), f.name, "batch_upload", f.name, hashlib.sha256(f.getvalue()).hexdigest())
                for f in batch_files
            ]
            _execute_batch_stream(pipeline, items)

    with col_stream:
        st.markdown(
            "\n".join([
                '<div class="sf-card">',
                '<strong>Option B — Held-Out Conveyor Stream</strong><br>',
                'Sample held-out casting + unsupported test parts and inspect them sequentially in real time.',
                '</div>',
            ]),
            unsafe_allow_html=True,
        )
        batch_n = st.radio("Batch size (held-out test parts):", options=[5, 10], horizontal=True, key="batch_n_radio")
        if st.button(
            f"Run Held-Out Conveyor Batch (N={batch_n})",
            type="primary",
            key="btn_run_held_out_batch",
            use_container_width=True,
        ):
            casting_pool = list(catalog["casting"])
            unsupp_pool = list(catalog["unsupported"])
            n_unsupp = min(len(unsupp_pool), 1 if batch_n <= 5 else 2)
            n_casting = min(len(casting_pool), batch_n - n_unsupp)
            rng = random.Random()
            sampled = rng.sample(casting_pool, n_casting) + rng.sample(unsupp_pool, n_unsupp)
            rng.shuffle(sampled)

            items = []
            for entry in sampled:
                raw_b = read_test_image_bytes(entry, base_dir=BASE_DIR)
                src = "batch_held_out_casting" if entry["kind"] == "casting" else "batch_held_out_unsupported"
                items.append((raw_b, entry["blind_label"], src, entry["original_filename"], entry["sha256"]))
            _execute_batch_stream(pipeline, items)

    batch_rows = st.session_state.get("batch_results") or []
    if batch_rows:
        st.markdown('<h2 class="section-heading">Latest Batch Results</h2>', unsafe_allow_html=True)
        st.dataframe(batch_rows, use_container_width=True, hide_index=True)


def _execute_batch_stream(pipeline: ImpellerQCPipeline, items: list[tuple]):
    """Run sequential automated inspections with a live progress bar, updating session telemetry."""
    progress = st.progress(0.0, text="Starting conveyor batch stream...")
    batch_summary = []
    total = len(items)
    for idx, (raw_bytes, display_id, src_kind, fname, sha_hex) in enumerate(items, start=1):
        res, payload, dispatch_res, audit_row = run_automated_inspection(
            pipeline=pipeline,
            img_bytes=raw_bytes,
            display_id=display_id,
            source_kind=src_kind,
            internal_filename=fname,
            sha256_hex=sha_hex,
        )
        st.session_state["audit_log"].append(audit_row)
        st.session_state["inspection_result"] = res
        st.session_state["active_n8n_payload"] = payload
        st.session_state["active_n8n_dispatch"] = dispatch_res
        st.session_state["active_log_index"] = len(st.session_state["audit_log"]) - 1

        batch_summary.append({
            "item": display_id,
            "route": audit_row["route"],
            "stage1_score": audit_row["stage1_score"],
            "defect_score": audit_row["defect_score"],
            "latency_ms": audit_row["latency_ms"],
            "n8n_status": audit_row["n8n_status"],
        })
        progress.progress(idx / total, text=f"Inspected {idx}/{total}: {display_id} -> {audit_row['route']}")

    st.session_state["batch_results"] = batch_summary
    st.rerun()


def _render_n8n_connector_panel():
    """Render collapsible n8n Smart Factory automation connector, dry-run preview, and workflow download."""
    with st.expander("n8n Smart Factory Automation Connector", expanded=False):
        c1, c2 = st.columns([2, 1], gap="medium")
        with c1:
            st.text_input(
                "n8n Webhook URL",
                key="n8n_webhook_url",
                placeholder="https://your-n8n-host/webhook/impeller-qc (or http://localhost:5678/webhook/impeller-qc)",
            )
        with c2:
            st.text_input(
                "X-Webhook-Secret (optional)",
                key="n8n_secret",
                type="password",
                placeholder="Optional shared secret header",
            )

        url_val = (st.session_state.get("n8n_webhook_url") or "").strip()
        if url_val:
            ok_url, url_msg = validate_webhook_url(url_val)
            if ok_url:
                st.caption(f"Webhook validation: {url_msg}")
            else:
                st.error(f"Blocked Webhook URL: {url_msg}")

        c3, c4, c5 = st.columns([1.2, 1, 1.3], gap="medium")
        with c3:
            st.selectbox(
                "Trigger Filter",
                options=list(TRIGGER_MODE_LABELS.keys()),
                key="n8n_trigger_label",
            )
        with c4:
            st.toggle("Auto-Dispatch", key="n8n_auto_dispatch")
        with c5:
            if N8N_WORKFLOW_PATH.is_file():
                st.download_button(
                    label="Download n8n Workflow (.json)",
                    data=lambda: N8N_WORKFLOW_PATH.read_bytes(),
                    file_name="impeller_qc_workflow.json",
                    mime="application/json",
                    on_click="ignore",
                    use_container_width=True,
                )

        active_payload = st.session_state.get("active_n8n_payload")
        insp = st.session_state.get("inspection_result")

        if insp is None or active_payload is None:
            st.info("Run an inspection first to preview or send the n8n event payload.")
            return

        if st.button("Send to n8n", type="primary", key="btn_send_to_n8n"):
            dispatch_res = dispatch_to_n8n(
                active_payload,
                webhook_url=url_val or None,
                secret_header=(st.session_state.get("n8n_secret") or "").strip() or None,
                dry_run=(not bool(url_val)),
                timeout=5,
            )
            st.session_state["active_n8n_dispatch"] = dispatch_res
            log_idx = st.session_state.get("active_log_index")
            if log_idx is not None and 0 <= log_idx < len(st.session_state["audit_log"]):
                st.session_state["audit_log"][log_idx]["n8n_status"] = dispatch_res["status"]
            st.rerun()

        last_dispatch = st.session_state.get("active_n8n_dispatch")
        if last_dispatch is not None:
            err_line = (
                f"<br><strong>Note:</strong> {html.escape(str(last_dispatch['error']), quote=True)}"
                if last_dispatch.get("error")
                else ""
            )
            st.markdown(
                "\n".join([
                    '<div class="sf-card" style="margin-top:8px;">',
                    f"<strong>Dispatch Status:</strong> <span class=\"sf-mono\">{html.escape(str(last_dispatch['status']), quote=True)}</span> "
                    f"&nbsp;|&nbsp; <strong>Switch Branch:</strong> <span class=\"sf-mono\">{html.escape(str(last_dispatch['routed_branch']), quote=True)}</span>{err_line}",
                    '</div>',
                ]),
                unsafe_allow_html=True,
            )

        if not url_val:
            st.markdown(
                f"**Simulated Dispatch (Dry-Run)** — Target Switch branch: `{active_payload['decision']['route']}`"
            )
        st.code(json.dumps(active_payload, indent=2), language="json")


def _render_dataset_attribution_drawer():
    """Render quiet bottom expander with 2 held-out ZIP downloads and concise attribution."""
    with st.expander("Dataset & Attribution", expanded=False):
        col_cast, col_unsupp = st.columns(2, gap="medium")
        with col_cast:
            if CASTING_HELD_OUT_ZIP.is_file():
                st.download_button(
                    label="Download Casting Held-Out Set (.zip)",
                    data=lambda: CASTING_HELD_OUT_ZIP.read_bytes(),
                    file_name="casting_held_out_test.zip",
                    mime="application/zip",
                    on_click="ignore",
                    use_container_width=True,
                )
        with col_unsupp:
            if UNSUPP_HELD_OUT_ZIP.is_file():
                st.download_button(
                    label="Download Unsupported Held-Out Set (.zip)",
                    data=lambda: UNSUPP_HELD_OUT_ZIP.read_bytes(),
                    file_name="unsupported_held_out_test.zip",
                    mime="application/zip",
                    on_click="ignore",
                    use_container_width=True,
                )
        st.caption(
            "Casting dataset: Ravirajsinh Dabhi (Kaggle Casting Product Image Data, CC BY-NC-ND 4.0). "
            "Unsupported test set: Wikimedia Commons contributors (per-image Creative Commons / Public Domain licenses included inside the ZIP)."
        )


def main():
    _init_session_state()
    inject_smart_factory_theme(base_dir=BASE_DIR)

    pipeline = load_pipeline()
    catalog = load_test_catalog()

    render_header_banner(active_mode=st.session_state["workspace_mode"], pipeline_ready=True)

    telemetry = compute_telemetry_summary(
        st.session_state["audit_log"],
        st.session_state.get("inspection_result"),
    )
    render_telemetry_strip(telemetry)

    st.radio(
        "Inspection Mode",
        options=["Single Inspection", "Conveyor Batch Simulation", "Model & System Benchmark"],
        horizontal=True,
        key="workspace_mode",
        label_visibility="collapsed",
    )

    if st.session_state["workspace_mode"] != "Single Inspection" and st.session_state.get("camera_active"):
        st.session_state["camera_active"] = False
        st.session_state["camera_input_key"] += 1

    if st.session_state["workspace_mode"] == "Single Inspection":
        _render_single_inspection_mode(pipeline, catalog)
    elif st.session_state["workspace_mode"] == "Conveyor Batch Simulation":
        _render_batch_simulation_mode(pipeline, catalog)
    else:
        render_benchmark_view(get_benchmark_data())

    st.markdown("<hr style='margin: 18px 0 12px 0; border-top: 1px solid rgba(255, 255, 255, 0.10);'>", unsafe_allow_html=True)
    _render_n8n_connector_panel()

    if render_audit_log_section(st.session_state["audit_log"]):
        st.session_state["audit_log"] = []
        st.session_state["batch_results"] = []
        st.session_state["active_log_index"] = None
        st.rerun()

    _render_dataset_attribution_drawer()
    render_footer()


if __name__ == "__main__":
    from streamlit.runtime import exists as st_runtime_exists

    if not st_runtime_exists():
        from streamlit.web import cli as stcli

        sys.argv = ["streamlit", "run", sys.argv[0]]
        sys.exit(stcli.main())
    else:
        main()

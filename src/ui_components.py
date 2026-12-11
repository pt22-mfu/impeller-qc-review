"""Reusable Dark Industrial Smart Factory HMI UI components with XSS-safe flush HTML."""
import csv
import html
import io

import streamlit as st


def _esc(val) -> str:
    """Escape dynamic text for safe HTML interpolation."""
    if val is None:
        return ""
    return html.escape(str(val), quote=True)


def compute_telemetry_summary(audit_log: list[dict], last_result: dict | None = None) -> dict:
    """Compute real-time session KPIs strictly from actual inspection audit rows."""
    rows = audit_log or []
    total_inspected = len(rows)
    supported_count = sum(1 for r in rows if r.get("route") != "UNSUPPORTED")
    unsupported_count = sum(1 for r in rows if r.get("route") == "UNSUPPORTED")
    pass_count = sum(1 for r in rows if r.get("route") == "PASS")
    review_count = sum(1 for r in rows if r.get("route") == "MANUAL_REVIEW")
    hold_count = sum(1 for r in rows if r.get("route") == "HOLD")

    n8n_sent = sum(1 for r in rows if r.get("n8n_status") == "SENT")
    n8n_dry_run = sum(1 for r in rows if r.get("n8n_status") == "DRY_RUN")
    n8n_skipped = sum(1 for r in rows if r.get("n8n_status") in ("SKIPPED", "", None))
    n8n_error = sum(
        1 for r in rows if r.get("n8n_status") in ("ERROR", "TIMEOUT", "HTTP_ERROR", "BLOCKED_URL")
    )

    last_total_ms = None
    last_s1_ms = None
    last_s2_ms = None
    if last_result is not None:
        last_total_ms = last_result.get("total_latency_ms")
        last_s1_ms = last_result.get("stage1_latency_ms")
        last_s2_ms = last_result.get("stage2_latency_ms")
    elif rows:
        last_row = rows[-1]
        last_total_ms = last_row.get("latency_ms")
        last_s1_ms = last_row.get("stage1_latency_ms")
        last_s2_ms = last_row.get("stage2_latency_ms")

    return {
        "last_total_ms": last_total_ms,
        "last_s1_ms": last_s1_ms,
        "last_s2_ms": last_s2_ms,
        "total_inspected": total_inspected,
        "supported_count": supported_count,
        "unsupported_count": unsupported_count,
        "pass_count": pass_count,
        "review_count": review_count,
        "hold_count": hold_count,
        "n8n_sent": n8n_sent,
        "n8n_dry_run": n8n_dry_run,
        "n8n_skipped": n8n_skipped,
        "n8n_error": n8n_error,
    }


def render_header_banner(active_mode: str = "Single Inspection", pipeline_ready: bool = True):
    """Render top Smart Factory header bar with edition pill and glowing status dot."""
    status_text = f"Pipeline Online · {_esc(active_mode)}" if pipeline_ready else "Pipeline Initializing"
    html_block = "\n".join([
        '<div class="sf-header-bar">',
        '<div><h1 class="main-page-title">Defect Detection System for Pump Impellers</h1></div>',
        '<div class="sf-header-meta">',
        '<span class="sf-edition-pill">SMART FACTORY EDITION</span>',
        f'<span class="sf-status-pill"><span class="sf-status-dot"></span>{_esc(status_text)}</span>',
        '</div>',
        '</div>',
    ])
    st.markdown(html_block, unsafe_allow_html=True)


def render_telemetry_strip(telemetry: dict):
    """Render 4 floating KPI cards reflecting live session metrics only."""
    last_ms = telemetry.get("last_total_ms")
    s1_ms = telemetry.get("last_s1_ms")
    s2_ms = telemetry.get("last_s2_ms")

    if last_ms is None:
        latency_val = "Ready"
        latency_sub = "Awaiting inspection"
    else:
        latency_val = f"{float(last_ms):.1f} ms"
        s2_str = f"{float(s2_ms):.1f}ms" if s2_ms is not None else "Skipped"
        s1_str = f"{float(s1_ms):.1f}ms" if s1_ms is not None else "N/A"
        latency_sub = f"S1 {s1_str} | S2 {s2_str}"

    total = telemetry["total_inspected"]
    supp = telemetry["supported_count"]
    unsupp = telemetry["unsupported_count"]

    p_cnt = telemetry["pass_count"]
    r_cnt = telemetry["review_count"]
    h_cnt = telemetry["hold_count"]

    sent = telemetry["n8n_sent"]
    dry = telemetry["n8n_dry_run"]
    skip = telemetry["n8n_skipped"]
    err = telemetry["n8n_error"]

    html_block = "\n".join([
        '<div class="sf-kpi-grid" data-testid="sf-telemetry-strip">',
        '<div class="sf-kpi-card">',
        '<div class="sf-kpi-label">Last Cycle Latency</div>',
        f'<div class="sf-kpi-value">{_esc(latency_val)}</div>',
        f'<div class="sf-kpi-sub">{_esc(latency_sub)}</div>',
        '</div>',
        '<div class="sf-kpi-card">',
        '<div class="sf-kpi-label">Session Inspected</div>',
        f'<div class="sf-kpi-value">{total}</div>',
        f'<div class="sf-kpi-sub">{supp} supported | {unsupp} unsupported</div>',
        '</div>',
        '<div class="sf-kpi-card">',
        '<div class="sf-kpi-label">Pass / Review / Hold</div>',
        '<div class="sf-kpi-value">'
        f'<span style="color:#34D399;">{p_cnt}</span> / '
        f'<span style="color:#FBBF24;">{r_cnt}</span> / '
        f'<span style="color:#F87171;">{h_cnt}</span>'
        '</div>',
        '<div class="sf-kpi-sub">Locked cutoffs: 0.50 / 0.76</div>',
        '</div>',
        '<div class="sf-kpi-card">',
        '<div class="sf-kpi-label">n8n Dispatches</div>',
        f'<div class="sf-kpi-value">{sent} sent | {dry} dry</div>',
        f'<div class="sf-kpi-sub">{skip} skipped | {err} failed</div>',
        '</div>',
        '</div>',
    ])
    st.markdown(html_block, unsafe_allow_html=True)


def render_pipeline_stepper(inspection_result: dict | None, n8n_dispatch: dict | None = None):
    """Render compact 3-node automated pipeline status stepper."""
    if inspection_result is None:
        s1_cls, s1_msg = "state-idle", "Awaiting photo"
        s2_cls, s2_msg = "state-idle", "Gated behind Stage 1"
        s3_cls, s3_msg = "state-idle", "Awaiting verdict"
    else:
        gate = inspection_result.get("gatekeeper", {})
        p_supp = gate.get("supported_probability")
        s1_lat = inspection_result.get("stage1_latency_ms", gate.get("latency_ms"))
        s1_lat_txt = f" · {float(s1_lat):.1f}ms" if s1_lat is not None else ""

        if not gate.get("accepted", False):
            s1_cls = "state-blocked"
            s1_msg = f"BLOCKED (p={p_supp:.4f}{s1_lat_txt})" if p_supp is not None else "BLOCKED"
            s2_cls = "state-idle"
            s2_msg = "Skipped (Stage 1 gated)"
            s3_cls = "state-blocked"
            s3_msg = "Route: UNSUPPORTED"
        else:
            s1_cls = "state-ok"
            s1_msg = f"ACCEPTED (p={p_supp:.4f}{s1_lat_txt})" if p_supp is not None else "ACCEPTED"
            det = inspection_result.get("defect_detector", {})
            p_def = det.get("defective_probability")
            s2_lat = inspection_result.get("stage2_latency_ms", det.get("latency_ms"))
            s2_lat_txt = f" · {float(s2_lat):.1f}ms" if s2_lat is not None else ""
            route = inspection_result.get("final_action", "UNKNOWN")

            if route == "PASS":
                s2_cls, s3_cls = "state-ok", "state-ok"
            elif route == "MANUAL_REVIEW":
                s2_cls, s3_cls = "state-warn", "state-warn"
            else:
                s2_cls, s3_cls = "state-danger", "state-danger"

            s2_msg = f"p_def={p_def:.4f}{s2_lat_txt}" if p_def is not None else "Scored"
            n8n_tag = n8n_dispatch.get("status") if n8n_dispatch else "READY"
            s3_msg = f"{route} · n8n: {n8n_tag}"

    html_block = "\n".join([
        '<div class="sf-stepper-grid" data-testid="sf-pipeline-stepper">',
        f'<div class="sf-stepper-node {s1_cls}">',
        '<div class="sf-step-title">Stage 1: Eligibility</div>',
        f'<div class="sf-step-status">{_esc(s1_msg)}</div>',
        '</div>',
        f'<div class="sf-stepper-node {s2_cls}">',
        '<div class="sf-step-title">Stage 2: Defect Scoring</div>',
        f'<div class="sf-step-status">{_esc(s2_msg)}</div>',
        '</div>',
        f'<div class="sf-stepper-node {s3_cls}">',
        '<div class="sf-step-title">Stage 3: QC Routing &amp; n8n</div>',
        f'<div class="sf-step-status">{_esc(s3_msg)}</div>',
        '</div>',
        '</div>',
    ])
    st.markdown(html_block, unsafe_allow_html=True)


def build_threshold_gauge_html(
    defect_score: float, pass_threshold: float = 0.50, hold_threshold: float = 0.76
) -> str:
    """Build flush-left HTML for the 0.00-1.00 Defect Score Threshold Gauge (no 4-space indents)."""
    clamped = max(0.0, min(1.0, float(defect_score)))
    pin_pct = clamped * 100.0
    pass_pct = max(0.0, min(100.0, float(pass_threshold) * 100.0))
    hold_pct = max(pass_pct, min(100.0, float(hold_threshold) * 100.0))
    review_width = hold_pct - pass_pct
    hold_width = 100.0 - hold_pct

    return "\n".join([
        '<div class="sf-gauge-wrap" data-testid="sf-threshold-gauge">',
        '<div class="sf-gauge-header">',
        '<span>Defect Score Policy Gauge</span>',
        f'<span class="sf-mono">defect_score = {clamped:.4f}</span>',
        '</div>',
        '<div class="sf-gauge-track">',
        f'<div class="sf-gauge-zone-pass" style="width: {pass_pct:.2f}%;"></div>',
        f'<div class="sf-gauge-zone-review" style="width: {review_width:.2f}%;"></div>',
        f'<div class="sf-gauge-zone-hold" style="width: {hold_width:.2f}%;"></div>',
        f'<div class="sf-gauge-pin" style="left: {pin_pct:.2f}%;" title="Defect score {clamped:.4f}"></div>',
        '</div>',
        '<div class="sf-gauge-ticks">',
        '<span class="sf-gauge-tick left">0.00 Pass</span>',
        f'<span class="sf-gauge-tick" style="left: {pass_pct:.2f}%;">{pass_threshold:.2f} Review</span>',
        f'<span class="sf-gauge-tick" style="left: {hold_pct:.2f}%;">{hold_threshold:.2f} Hold</span>',
        '<span class="sf-gauge-tick right">1.00</span>',
        '</div>',
        '</div>',
    ])


def render_inspection_result_card(inspection_result: dict):
    """Render the unified Stage 1 / Stage 2 inspection card, threshold gauge, and diagnostic drawer."""
    gate = inspection_result.get("gatekeeper", {})
    if not gate.get("accepted", False):
        p_supp = float(gate.get("supported_probability", 0.0))
        gate_tau = float(gate.get("threshold", 0.0049))
        s1_lat = float(inspection_result.get("stage1_latency_ms", gate.get("latency_ms", 0.0)))

        html_block = "\n".join([
            '<div class="sf-result-card">',
            '<div><span class="verdict-badge verdict-rejected">Unsupported Image</span></div>',
            '<div class="next-action-block"><strong>Stage 1 Gatekeeper</strong><br>'
            'Please upload a clear top-view photo of a pump impeller.</div>',
            f'<div class="sf-mono" style="font-size:14px; color:#CBD5E1;">'
            f'Supported score: {p_supp:.4f} (threshold &ge; {gate_tau:.4f}) · '
            f'Stage 1 latency: {s1_lat:.1f} ms · Stage 2 skipped</div>',
            '</div>',
        ])
        st.markdown(html_block, unsafe_allow_html=True)
        return

    action_label = inspection_result.get("action_label", "Unknown")
    next_action = inspection_result.get("next_action", "")
    det = inspection_result.get("defect_detector", {})
    p_ok = float(det.get("ok_probability", 0.0))
    p_def = float(det.get("defective_probability", 0.0))
    tau_pass = float(det.get("pass_threshold", 0.50))
    tau_hold = float(det.get("hold_threshold", 0.76))

    if action_label == "Pass Candidate":
        badge_cls = "verdict-pass"
    elif action_label == "Manual Review":
        badge_cls = "verdict-review"
    else:
        badge_cls = "verdict-hold"

    gauge_html = build_threshold_gauge_html(p_def, pass_threshold=tau_pass, hold_threshold=tau_hold)

    card_html = "\n".join([
        '<div class="sf-result-card">',
        f'<div><span class="verdict-badge {badge_cls}">{_esc(action_label)}</span></div>',
        f'<div class="next-action-block"><strong>What to do next</strong><br>{_esc(next_action)}</div>',
        '<div style="font-size: 13px; font-weight: 700; color: #CBD5E1; '
        'text-transform: uppercase; letter-spacing: 0.06em;">Model scores</div>',
        '<div class="scores-row">',
        '<div class="score-tile">',
        '<div class="score-tile-label">OK score</div>',
        f'<div class="score-tile-value">{p_ok:.4f}</div>',
        '</div>',
        '<div class="score-tile">',
        '<div class="score-tile-label">Defect score</div>',
        f'<div class="score-tile-value">{p_def:.4f}</div>',
        '</div>',
        '</div>',
        gauge_html,
        '</div>',
    ])
    st.markdown(card_html, unsafe_allow_html=True)

    with st.expander("Thresholds and diagnostic details", expanded=False):
        p_supp = float(gate.get("supported_probability", 0.0))
        gate_tau = float(gate.get("threshold", 0.0049))
        s1_lat = float(inspection_result.get("stage1_latency_ms", gate.get("latency_ms", 0.0)))
        s2_lat = float(inspection_result.get("stage2_latency_ms", det.get("latency_ms", 0.0)))
        total_lat = float(inspection_result.get("total_latency_ms", s1_lat + s2_lat))

        table_html = "\n".join([
            '<table class="details-table">',
            '<tr><th>Stage</th><th>Model</th><th>Scores &amp; Latency</th>'
            '<th>Decision Thresholds</th><th>Outcome</th></tr>',
            f'<tr><td>Stage 1: Eligibility</td><td>MobileNetV2 Input Checker</td>'
            f'<td class="sf-mono">Supported: {p_supp:.4f}<br>Latency: {s1_lat:.1f} ms</td>'
            f'<td class="sf-mono">Accept &ge; {gate_tau:.4f}</td><td>Accepted</td></tr>',
            f'<tr><td>Stage 2: Defect Inspection</td><td>MobileNetV2 Defect Classifier</td>'
            f'<td class="sf-mono">OK: {p_ok:.4f} | Defect: {p_def:.4f}<br>'
            f'Latency: {s2_lat:.1f} ms (Total: {total_lat:.1f} ms)</td>'
            f'<td class="sf-mono">Pass &lt; {tau_pass:.2f}<br>'
            f'Manual Review [{tau_pass:.2f}, {tau_hold:.2f})<br>'
            f'Hold &ge; {tau_hold:.2f}</td><td>{_esc(action_label)}</td></tr>',
            '</table>',
        ])
        st.markdown(table_html, unsafe_allow_html=True)


def render_gemini_card(g_res: dict):
    """Render HTML-sanitized Gemini or Local summary explanation card."""
    safe_label = _esc(g_res.get("label", "Summary"))
    safe_reason = _esc(g_res.get("reason"))
    if "raw_summary" in g_res and g_res["raw_summary"] is not None:
        safe_summary = _esc(g_res["raw_summary"])
    else:
        safe_summary = g_res.get("summary", "")

    parts = [
        '<div class="gemini-box">',
        f'<span class="gemini-source-tag">{safe_label}</span>',
        f'<div style="font-size: 16px; color: #F8FAFC; line-height: 1.6;">{safe_summary}</div>',
    ]
    if safe_reason:
        parts.append(
            f'<p style="margin: 8px 0 0 0; font-size: 14px; color: #CBD5E1;"><em>{safe_reason}</em></p>'
        )
    parts.append('</div>')
    st.markdown("\n".join(parts), unsafe_allow_html=True)


def audit_log_to_csv_bytes(audit_log: list[dict]) -> bytes:
    """Serialize session inspection audit log rows into UTF-8 CSV bytes."""
    fieldnames = [
        "timestamp",
        "image_id",
        "source",
        "stage1_score",
        "defect_score",
        "route",
        "operator_decision",
        "operator_note",
        "latency_ms",
        "n8n_status",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in audit_log:
        writer.writerow({k: row.get(k, "") for k in fieldnames})
    return buf.getvalue().encode("utf-8")


def render_audit_log_section(audit_log: list[dict]) -> bool:
    """Render Session Inspection Audit Log table, CSV export, and Clear action. Returns True if cleared."""
    st.markdown('<h2 class="section-heading">Session Inspection Audit Log</h2>', unsafe_allow_html=True)
    if not audit_log:
        st.markdown(
            '<div class="sf-card">No inspections recorded in this session yet. '
            'Upload an impeller photo, select a held-out sample, or run a Conveyor Batch Simulation '
            'to populate live telemetry and audit history.</div>',
            unsafe_allow_html=True,
        )
        return False

    display_rows = [
        {
            "timestamp": r.get("timestamp", ""),
            "image_id": r.get("image_id", ""),
            "source": r.get("source", ""),
            "stage1_score": r.get("stage1_score"),
            "defect_score": r.get("defect_score"),
            "route": r.get("route", ""),
            "operator_decision": r.get("operator_decision", "Pending"),
            "operator_note": r.get("operator_note", ""),
            "latency_ms": r.get("latency_ms"),
            "n8n_status": r.get("n8n_status", ""),
        }
        for r in reversed(audit_log)
    ]
    st.dataframe(display_rows, use_container_width=True, hide_index=True)

    col_exp, col_clr, _ = st.columns([1.4, 1, 2.6])
    with col_exp:
        st.download_button(
            label="Export Audit Log (.csv)",
            data=audit_log_to_csv_bytes(audit_log),
            file_name="impeller_qc_session_audit_log.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_clr:
        if st.button("Clear Log", type="secondary", key="btn_clear_audit_log", use_container_width=True):
            return True
    return False


def render_optical_standby_card():
    """Render compact dark glass viewfinder standby card when no photo is loaded."""
    html_block = "\n".join([
        '<div class="sf-standby-viewfinder" data-testid="sf-optical-standby">',
        '<div class="sf-standby-badge">OPTICAL SENSOR · STANDBY</div>',
        '<div class="sf-standby-title">Optical Feed Standby</div>',
        '<div class="sf-standby-sub">Upload a photo or select a held-out part</div>',
        '</div>',
    ])
    st.markdown(html_block, unsafe_allow_html=True)


def render_benchmark_view(bench: dict):
    """Render data-driven Model & System Benchmark view from disk-backed JSON metrics."""
    kpis = bench["executive_kpis"]
    comp = bench["model_comparison"]
    base_m = comp["baseline"]
    mnv2_m = comp["mobilenetv2"]
    base_cm = base_m["confusion_matrix"]
    mnv2_cm = mnv2_m["confusion_matrix"]

    routing = bench["qc_routing"]
    acts = routing["actions"]
    work = routing["workload"]

    chk = bench["input_checker"]
    audit = bench["dataset_audit"]
    cast_audit = audit["casting"]
    unsupp_audit = audit["unsupported"]

    st.markdown('<h2 class="section-heading">Model Card &amp; System Benchmark</h2>', unsafe_allow_html=True)

    kpi_html = "\n".join([
        '<div class="sf-bench-kpi-grid" data-testid="sf-benchmark-kpis">',
        '<div class="sf-kpi-card">',
        '<div class="sf-kpi-label">MobileNetV2 Accuracy</div>',
        f'<div class="sf-kpi-value">{kpis["mobilenetv2_accuracy_pct"]:.2f}%</div>',
        f'<div class="sf-kpi-sub">{kpis["test_samples"]:,} held-out test parts</div>',
        '</div>',
        '<div class="sf-kpi-card">',
        '<div class="sf-kpi-label">Defective F1-Score</div>',
        f'<div class="sf-kpi-value">{kpis["mobilenetv2_f1_pct"]:.2f}%</div>',
        f'<div class="sf-kpi-sub">vs. {kpis["baseline_f1_pct"]:.2f}% baseline</div>',
        '</div>',
        '<div class="sf-kpi-card">',
        '<div class="sf-kpi-label">Defect Escape Rate</div>',
        f'<div class="sf-kpi-value" style="color:#34D399 !important;">{kpis["defect_escape_rate_pct"]:.2f}%</div>',
        '<div class="sf-kpi-sub">Target &le; 5.0%</div>',
        '</div>',
        '<div class="sf-kpi-card">',
        '<div class="sf-kpi-label">Hold Precision</div>',
        f'<div class="sf-kpi-value" style="color:#34D399 !important;">{kpis["hold_precision_pct"]:.2f}%</div>',
        '<div class="sf-kpi-sub">Target &ge; 98.0%</div>',
        '</div>',
        '<div class="sf-kpi-card">',
        '<div class="sf-kpi-label">Workload Reduction</div>',
        f'<div class="sf-kpi-value">{kpis["workload_reduction_pct"]:.2f}%</div>',
        f'<div class="sf-kpi-sub">{work["checks_saved"]} of {work["baseline_all_checks"]:,} auto-passed</div>',
        '</div>',
        '</div>',
    ])
    st.markdown(kpi_html, unsafe_allow_html=True)

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        st.markdown('<h2 class="section-heading">Model Comparison (0.50 Cutoff)</h2>', unsafe_allow_html=True)
        comp_html = "\n".join([
            '<table class="details-table">',
            '<tr><th>Model (1,041 Test Parts)</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>TN / FP / FN / TP</th></tr>',
            '<tr><td>Logistic Regression Baseline</td>'
            f'<td class="sf-mono">{base_m["accuracy"]*100:.2f}%</td>'
            f'<td class="sf-mono">{base_m["precision"]*100:.2f}%</td>'
            f'<td class="sf-mono">{base_m["recall"]*100:.2f}%</td>'
            f'<td class="sf-mono">{base_m["f1"]*100:.2f}%</td>'
            f'<td class="sf-mono">{base_cm["tn"]} / {base_cm["fp"]} / {base_cm["fn"]} / {base_cm["tp"]}</td></tr>',
            '<tr><td><strong>MobileNetV2 Transfer Learning</strong></td>'
            f'<td class="sf-mono"><strong>{mnv2_m["accuracy"]*100:.2f}%</strong></td>'
            f'<td class="sf-mono"><strong>{mnv2_m["precision"]*100:.2f}%</strong></td>'
            f'<td class="sf-mono"><strong>{mnv2_m["recall"]*100:.2f}%</strong></td>'
            f'<td class="sf-mono"><strong>{mnv2_m["f1"]*100:.2f}%</strong></td>'
            f'<td class="sf-mono"><strong>{mnv2_cm["tn"]} / {mnv2_cm["fp"]} / {mnv2_cm["fn"]} / {mnv2_cm["tp"]}</strong></td></tr>',
            '</table>',
        ])
        st.markdown(comp_html, unsafe_allow_html=True)

    with col_right:
        st.markdown('<h2 class="section-heading">Locked 3-Way QC Routing Breakdown</h2>', unsafe_allow_html=True)
        p_act = acts["pass_candidate"]
        r_act = acts["manual_review"]
        h_act = acts["hold"]
        route_html = "\n".join([
            '<table class="details-table">',
            '<tr><th>QC Route</th><th>Score Rule</th><th>Total</th><th>Actual OK</th><th>Actual Defective</th><th>Key SLA Metric</th></tr>',
            f'<tr><td>Pass Candidate</td><td class="sf-mono">&lt; {routing["pass_threshold"]:.2f}</td>'
            f'<td class="sf-mono">{p_act["total"]}</td><td class="sf-mono">{p_act["actual_ok"]}</td>'
            f'<td class="sf-mono">{p_act["actual_defective"]}</td>'
            f'<td class="sf-mono">Escape: {p_act["defect_escape_rate_pct"]:.2f}%</td></tr>',
            f'<tr><td>Manual Review</td><td class="sf-mono">[{routing["pass_threshold"]:.2f}, {routing["hold_threshold"]:.2f})</td>'
            f'<td class="sf-mono">{r_act["total"]}</td><td class="sf-mono">{r_act["actual_ok"]}</td>'
            f'<td class="sf-mono">{r_act["actual_defective"]}</td>'
            '<td class="sf-mono">Human Review Queue</td></tr>',
            f'<tr><td>Hold</td><td class="sf-mono">&ge; {routing["hold_threshold"]:.2f}</td>'
            f'<td class="sf-mono">{h_act["total"]}</td><td class="sf-mono">{h_act["actual_ok"]}</td>'
            f'<td class="sf-mono">{h_act["actual_defective"]}</td>'
            f'<td class="sf-mono">Precision: {h_act["hold_precision_pct"]:.2f}%</td></tr>',
            '</table>',
        ])
        st.markdown(route_html, unsafe_allow_html=True)

    col_chk, col_aud = st.columns(2, gap="large")
    with col_chk:
        st.markdown('<h2 class="section-heading">Stage 1 Input Checker (OOD Gatekeeper)</h2>', unsafe_allow_html=True)
        chk_html = "\n".join([
            '<div class="sf-card">',
            f'<strong>Policy Threshold:</strong> <span class="sf-mono">&tau; = {chk["threshold"]:.4f}</span> '
            f'({chk["total_test_samples"]:,} held-out test samples; overall accuracy <span class="sf-mono">{chk["overall_accuracy_pct"]:.2f}%</span>)<br><br>',
            f'&bull; <strong>Supported Impellers Accepted:</strong> <span class="sf-mono">{chk["supported_accepted"]:,} / {chk["supported_total"]:,} ({chk["supported_acceptance_pct"]:.2f}%)</span> (0 false blocks)<br>',
            f'&bull; <strong>Unsupported Objects Rejected:</strong> <span class="sf-mono">{chk["unsupported_rejected"]} / {chk["unsupported_total"]} ({chk["unsupported_rejection_pct"]:.2f}%)</span><br>',
            f'&bull; <strong>False Accepts ({chk["unsupported_wrongly_accepted"]} / {chk["unsupported_total"]}):</strong> '
            '1 bearing (<code>bearing_011_spinbal_jpg.jpg</code>) and 1 side-view compressor impeller; '
            'note the small unsupported held-out test denominator (N=17).',
            '</div>',
        ])
        st.markdown(chk_html, unsafe_allow_html=True)

    with col_aud:
        st.markdown('<h2 class="section-heading">Dataset Audit &amp; Known Limitations</h2>', unsafe_allow_html=True)
        cs = cast_audit["counts_by_split_and_class"]
        tr_c = cs["train"]["def_front"] + cs["train"]["ok_front"]
        va_c = cs["validation"]["def_front"] + cs["validation"]["ok_front"]
        te_c = cs["test"]["def_front"] + cs["test"]["ok_front"]
        us = unsupp_audit["splits"]
        lim_items = "".join(f"<li>{_esc(lim)}</li>" for lim in bench["limitations"])
        aud_html = "\n".join([
            '<div class="sf-card">',
            f'<strong>Casting Archive:</strong> <span class="sf-mono">{cast_audit["readable_images"]:,}</span> readable &rarr; '
            f'<span class="sf-mono">{cast_audit["removed_images"]}</span> exact-pixel duplicates removed &rarr; '
            f'<span class="sf-mono">{cast_audit["retained_images"]:,}</span> retained across '
            f'<span class="sf-mono">{cast_audit["group_count"]:,}</span> pHash groups (Hamming &le; {cast_audit["phash_max_hamming_distance"]}).<br>',
            f'<strong>Casting Splits:</strong> <span class="sf-mono">Train {tr_c:,} / Val {va_c:,} / Test {te_c:,}</span><br>',
            f'<strong>Unsupported Splits (Wikimedia Commons):</strong> <span class="sf-mono">Train {us["train"]} / Val {us["validation"]} / Test {us["test"]} ({us["total"]} total)</span><br>',
            f'<ul style="margin:8px 0 0 18px; padding:0;">{lim_items}</ul>',
            '</div>',
        ])
        st.markdown(aud_html, unsafe_allow_html=True)


def render_footer():
    """Render minimal flat website footer with PT credit, Email, and LinkedIn inline links."""
    mail_svg = (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="2" y="4" width="20" height="16" rx="2"/>'
        '<path d="m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7"/>'
        '</svg>'
    )
    linkedin_svg = (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'
        '<path d="M19 3A2 2 0 0 1 21 5V19A2 2 0 0 1 19 21H5A2 2 0 0 1 3 19V5A2 2 0 0 1 5 3H19M18.5 18.5V13.2A3.26 3.26 0 0 0 15.24 9.94C14.39 9.94 13.4 10.46 12.92 11.24V10.13H10.13V18.5H12.92V13.57C12.92 12.8 13.54 12.17 14.31 12.17A1.4 1.4 0 0 1 15.71 13.57V18.5H18.5M6.88 8.56A1.68 1.68 0 0 0 8.56 6.88C8.56 5.95 7.81 5.19 6.88 5.19A1.69 1.69 0 0 0 5.19 6.88C5.19 7.81 5.95 8.56 6.88 8.56M8.27 18.5V10.13H5.5V18.5H8.27Z"/>'
        '</svg>'
    )
    html_block = "\n".join([
        '<footer class="sf-footer" data-testid="sf-footer">',
        '<div class="sf-footer-brand">Developed by <span class="sf-footer-accent">PT</span></div>',
        '<div class="sf-footer-links">',
        f'<a class="sf-footer-link" href="mailto:phyothantkyaw22.pku@gmail.com">{mail_svg}<span>phyothantkyaw22.pku@gmail.com</span></a>',
        f'<a class="sf-footer-link" href="https://www.linkedin.com/in/phyo-thant-kyaw-2816332a4/" target="_blank" rel="noopener noreferrer">{linkedin_svg}<span>LinkedIn</span></a>',
        '</div>',
        '</footer>',
    ])
    st.markdown(html_block, unsafe_allow_html=True)


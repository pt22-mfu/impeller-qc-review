"""Self-contained 1-page print-ready HTML QC Inspection Ticket exporter (stdlib only)."""
import base64
from datetime import datetime, timezone
import html
import io
import uuid

from PIL import Image


def _esc(val) -> str:
    if val is None:
        return ""
    return html.escape(str(val), quote=True)


def _image_bytes_to_data_uri(img_bytes: bytes | None) -> str | None:
    if not img_bytes:
        return None
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            fmt = (im.format or "PNG").upper()
            if fmt == "JPG":
                fmt = "JPEG"
            mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    except Exception:
        mime = "image/png"
    b64 = base64.b64encode(img_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_inspection_ticket_html(
    inspection_result: dict,
    image_bytes: bytes,
    image_meta: dict,
    gradcam_png_bytes: bytes | None = None,
    gemini_result: dict | None = None,
    operator_disposition: dict | None = None,
    inspection_id: str | None = None,
    timestamp_utc: str | None = None,
    model_version: str = "mobilenetv2-frozen-v1",
) -> bytes:
    """Build a standalone, printable 1-page HTML QC Inspection Ticket as UTF-8 bytes."""
    insp_id = inspection_id or str(uuid.uuid4())
    ts_utc = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    neutral_id = str(image_meta.get("id") or "Unknown Part")
    source_kind = str(image_meta.get("source") or "unknown")
    sha_prefix = str(image_meta.get("sha256") or image_meta.get("sha256_prefix") or "")[:12]

    gate = inspection_result.get("gatekeeper", {})
    det = inspection_result.get("defect_detector", {})
    accepted = bool(gate.get("accepted", False))
    p_supp = float(gate.get("supported_probability", 0.0))
    gate_tau = float(gate.get("threshold", 0.0049))
    s1_ms = float(inspection_result.get("stage1_latency_ms", gate.get("latency_ms", 0.0)))
    total_ms = float(inspection_result.get("total_latency_ms", s1_ms))

    action_label = inspection_result.get("action_label", "Unsupported Image")
    final_action = inspection_result.get("final_action", "BLOCKED")
    next_action = inspection_result.get("next_action", "")

    if accepted and det.get("ran"):
        p_ok = f"{float(det.get('ok_probability', 0.0)):.4f}"
        p_def = f"{float(det.get('defective_probability', 0.0)):.4f}"
        tau_pass = f"{float(det.get('pass_threshold', 0.50)):.2f}"
        tau_hold = f"{float(det.get('hold_threshold', 0.76)):.2f}"
        s2_ms = f"{float(inspection_result.get('stage2_latency_ms', det.get('latency_ms', 0.0))):.1f} ms"
    else:
        p_ok = "N/A"
        p_def = "N/A"
        tau_pass = "0.50"
        tau_hold = "0.76"
        s2_ms = "Skipped (Stage 1 Gated)"

    orig_uri = _image_bytes_to_data_uri(image_bytes)
    cam_uri = _image_bytes_to_data_uri(gradcam_png_bytes)

    disp = operator_disposition or {}
    op_decision = str(disp.get("decision") or "Pending")
    op_note = str(disp.get("note") or "").strip() or "None recorded"

    if gemini_result:
        gem_label = str(gemini_result.get("label") or "Explanation")
        gem_raw = gemini_result.get("raw_summary")
        if gem_raw is not None:
            gem_text = _esc(gem_raw)
        else:
            gem_text = str(gemini_result.get("summary") or "")
        gem_block = (
            f'<div class="box"><h3>AI / Deterministic Explanation ({_esc(gem_label)})</h3>'
            f'<p>{gem_text}</p></div>'
        )
    else:
        gem_block = (
            '<div class="box"><h3>AI Explanation</h3>'
            '<p class="muted">On-demand Gemini explanation was not requested for this ticket.</p></div>'
        )

    route_cls = "badge-unsupp"
    if final_action == "PASS":
        route_cls = "badge-pass"
    elif final_action == "MANUAL_REVIEW":
        route_cls = "badge-review"
    elif final_action == "HOLD":
        route_cls = "badge-hold"

    img_cards = []
    if orig_uri:
        img_cards.append(
            f'<div class="img-card"><div class="img-cap">Original Optical Input</div>'
            f'<img src="{orig_uri}" alt="Original Impeller"></div>'
        )
    if cam_uri:
        img_cards.append(
            f'<div class="img-card"><div class="img-cap">Grad-CAM Activation Overlay (out_relu)</div>'
            f'<img src="{cam_uri}" alt="Grad-CAM Overlay"></div>'
        )
    images_html = (
        f'<div class="img-grid">{"".join(img_cards)}</div>'
        if img_cards
        else ""
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Impeller QC Inspection Ticket - {_esc(neutral_id)}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; margin: 0; padding: 24px; background: #F1F5F9; color: #0F172A; }}
  .ticket {{ max-width: 880px; margin: 0 auto; background: #FFFFFF; border: 1px solid #CBD5E1; border-top: 6px solid #0D9488; border-radius: 10px; padding: 24px 28px; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; border-bottom: 1px solid #E2E8F0; padding-bottom: 14px; margin-bottom: 16px; }}
  .hdr h1 {{ font-size: 20px; margin: 0 0 4px 0; }}
  .meta {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #475569; line-height: 1.5; }}
  .badge {{ display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 14px; }}
  .badge-pass {{ background: #ECFDF5; color: #065F46; border: 1px solid #10B981; }}
  .badge-review {{ background: #FFFBEB; color: #92400E; border: 1px solid #F59E0B; }}
  .badge-hold {{ background: #FEF2F2; color: #991B1B; border: 1px solid #EF4444; }}
  .badge-unsupp {{ background: #F1F5F9; color: #334155; border: 1px solid #94A3B8; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }}
  .box {{ background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px 14px; margin-bottom: 12px; }}
  .box h3 {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; color: #475569; margin: 0 0 6px 0; }}
  .box p {{ margin: 0; font-size: 14px; line-height: 1.5; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 14px; }}
  th, td {{ border: 1px solid #CBD5E1; padding: 8px 10px; text-align: left; }}
  th {{ background: #F1F5F9; font-weight: 700; }}
  .img-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 14px; }}
  .img-card {{ border: 1px solid #CBD5E1; border-radius: 8px; padding: 10px; background: #FFFFFF; text-align: center; }}
  .img-cap {{ font-size: 12px; font-weight: 600; color: #475569; margin-bottom: 8px; }}
  .img-card img {{ max-width: 100%; max-height: 220px; object-fit: contain; border-radius: 4px; }}
  .muted {{ color: #64748B; }}
  .footer {{ border-top: 1px solid #E2E8F0; padding-top: 10px; font-size: 12px; color: #64748B; display: flex; justify-content: space-between; }}
  @media print {{
    body {{ background: #FFFFFF; padding: 0; }}
    .ticket {{ border: none; border-top: 5px solid #0D9488; border-radius: 0; padding: 10px 14px; }}
  }}
</style>
</head>
<body>
<div class="ticket">
  <div class="hdr">
    <div>
      <h1>Pump Impeller QC Inspection Ticket</h1>
      <div class="meta">
        Inspection ID: {_esc(insp_id)}<br>
        Timestamp (UTC): {_esc(ts_utc)}<br>
        Part / Feed ID: {_esc(neutral_id)} (Source: {_esc(source_kind)}{f", SHA256: {_esc(sha_prefix)}" if sha_prefix else ""})<br>
        Model Version: {_esc(model_version)}
      </div>
    </div>
    <div>
      <span class="badge {route_cls}">{_esc(action_label)}</span>
    </div>
  </div>
  <div class="box">
    <h3>Prescribed Operational Action</h3>
    <p>{_esc(next_action)}</p>
  </div>
  <table>
    <tr><th>Stage</th><th>Scores</th><th>Locked Thresholds</th><th>Latency</th><th>Status</th></tr>
    <tr>
      <td>Stage 1: Eligibility Gatekeeper</td>
      <td class="mono">Supported: {p_supp:.4f}</td>
      <td class="mono">Accept &ge; {gate_tau:.4f}</td>
      <td class="mono">{s1_ms:.1f} ms</td>
      <td>{"Accepted" if accepted else "Blocked"}</td>
    </tr>
    <tr>
      <td>Stage 2: Defect Classifier</td>
      <td class="mono">OK: {_esc(p_ok)} | Defect: {_esc(p_def)}</td>
      <td class="mono">Pass &lt; {tau_pass} | Review [{tau_pass}, {tau_hold}) | Hold &ge; {tau_hold}</td>
      <td class="mono">{_esc(s2_ms)} (Total: {total_ms:.1f} ms)</td>
      <td>{_esc(action_label)}</td>
    </tr>
  </table>
  {images_html}
  <div class="grid-2">
    <div class="box" style="margin-bottom:0;">
      <h3>Operator Disposition (HITL)</h3>
      <p><strong>Decision:</strong> {_esc(op_decision)}<br><strong>Note:</strong> {_esc(op_note)}</p>
    </div>
    <div class="box" style="margin-bottom:0;">
      <h3>Governance &amp; Traceability</h3>
      <p class="mono">Stage 1 Gating: Enforced<br>LLM Override: Prohibited<br>Threshold Policy: Locked</p>
    </div>
  </div>
  <div style="margin-top:12px;">{gem_block}</div>
  <div class="footer">
    <span>Defect Detection System for Pump Impellers · Smart Factory Portfolio Edition</span>
    <span>Developed by PT</span>
  </div>
</div>
</body>
</html>
"""
    return doc.encode("utf-8")

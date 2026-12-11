"""Outbound n8n automation connector with SSRF protection, payload builder, and safe dispatch."""
import ipaddress
import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone

MODEL_VERSION = "mobilenetv2-frozen-v1"
LOCALHOST_NAMES = {"localhost", "127.0.0.1", "::1"}
BLOCKED_HOSTNAMES = {"metadata.google.internal", "metadata", "169.254.169.254"}
VALID_TRIGGER_MODES = {"hold_only", "hold_and_review", "all"}


def validate_webhook_url(url: str) -> tuple[bool, str]:
    """Validate an outbound webhook URL and block SSRF targets (private/link-local/metadata IPs)."""
    if not isinstance(url, str) or not url.strip():
        return False, "Webhook URL is empty."

    cleaned = url.strip()
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except ValueError as exc:
        return False, f"Malformed URL: {exc}"

    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        return False, f"Unsupported URL scheme '{scheme}'. Use https:// (or http://localhost for local dev)."

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return False, "Webhook URL is missing a hostname."

    if scheme == "http" and hostname not in LOCALHOST_NAMES:
        return False, "Remote webhook URLs must use https:// (http:// is allowed only for localhost/127.0.0.1)."

    if hostname in BLOCKED_HOSTNAMES or hostname.endswith(".local") or hostname.endswith(".internal"):
        return False, f"Blocked internal or metadata hostname '{hostname}'."

    if hostname not in LOCALHOST_NAMES:
        try:
            ip_obj = ipaddress.ip_address(hostname)
        except ValueError:
            ip_obj = None

        if ip_obj is not None and (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            return False, f"Blocked non-public IP address '{hostname}'."

    return True, "Valid webhook URL."


def should_trigger(route: str, trigger_mode: str) -> bool:
    """Determine whether an inspection route should fire an n8n webhook for the given trigger_mode."""
    mode = (trigger_mode or "").strip().lower()
    if mode not in VALID_TRIGGER_MODES:
        raise ValueError(
            f"Unknown trigger_mode '{trigger_mode}'. Expected one of {sorted(VALID_TRIGGER_MODES)}."
        )

    normalized_route = (route or "").strip().upper()
    if mode == "hold_only":
        return normalized_route == "HOLD"
    if mode == "hold_and_review":
        return normalized_route in {"HOLD", "MANUAL_REVIEW"}
    return True


def build_n8n_payload(
    inspection_result: dict,
    image_meta: dict,
    gemini_summary=None,
    operator_disposition: dict | None = None,
) -> dict:
    """Construct a structured, image-free JSON event payload for n8n."""
    gatekeeper = inspection_result.get("gatekeeper", {})
    detector = inspection_result.get("defect_detector", {})

    raw_action = (inspection_result.get("final_action") or "").upper()
    if raw_action == "BLOCKED" or not gatekeeper.get("accepted", False):
        route = "UNSUPPORTED"
    else:
        route = raw_action or "UNKNOWN"

    if isinstance(gemini_summary, dict):
        summary_text = gemini_summary.get("raw_summary") or gemini_summary.get("summary")
    else:
        summary_text = gemini_summary

    disp = operator_disposition or {}
    disp_decision = str(disp.get("decision") or "PENDING").strip() or "PENDING"
    disp_note = str(disp.get("note") or "").strip()

    sha_val = str(image_meta.get("sha256") or image_meta.get("sha256_prefix") or "")
    sha_prefix = sha_val[:12] if sha_val else ""

    stage1_latency = inspection_result.get("stage1_latency_ms", gatekeeper.get("latency_ms"))
    stage2_latency = inspection_result.get("stage2_latency_ms", detector.get("latency_ms"))
    total_latency = inspection_result.get("total_latency_ms")
    if total_latency is None and stage1_latency is not None:
        total_latency = round(float(stage1_latency) + float(stage2_latency or 0.0), 2)

    return {
        "event": "impeller_qc.inspection_completed",
        "inspection_id": str(uuid.uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "image": {
            "id": str(image_meta.get("id") or ""),
            "source": str(image_meta.get("source") or "unknown"),
            "sha256_prefix": sha_prefix,
        },
        "stage1_eligibility": {
            "accepted": bool(gatekeeper.get("accepted", False)),
            "supported_probability": gatekeeper.get("supported_probability"),
            "threshold": gatekeeper.get("threshold"),
            "latency_ms": stage1_latency,
        },
        "stage2_defect": {
            "ran": bool(detector.get("ran", False)),
            "defective_probability": detector.get("defective_probability"),
            "ok_probability": detector.get("ok_probability"),
            "pass_threshold": detector.get("pass_threshold"),
            "hold_threshold": detector.get("hold_threshold"),
            "latency_ms": stage2_latency,
        },
        "decision": {
            "route": route,
            "label": inspection_result.get("action_label", route),
            "next_action": inspection_result.get("next_action", ""),
            "total_latency_ms": total_latency,
        },
        "operator_disposition": {
            "decision": disp_decision,
            "note": disp_note,
        },
        "gemini_summary": summary_text,
        "model_version": MODEL_VERSION,
    }


def dispatch_to_n8n(
    payload: dict,
    webhook_url: str | None = None,
    secret_header: str | None = None,
    dry_run: bool = False,
    timeout: int = 5,
) -> dict:
    """Dispatch the inspection payload to n8n or return a safe dry-run result without blocking QC."""
    routed_branch = payload.get("decision", {}).get("route", "UNKNOWN")

    if dry_run or not (webhook_url and str(webhook_url).strip()):
        return {
            "ok": True,
            "status": "DRY_RUN",
            "http_status": None,
            "routed_branch": routed_branch,
            "payload": payload,
            "response_body": None,
            "latency_ms": 0.0,
            "error": None,
        }

    is_valid, reason = validate_webhook_url(webhook_url)
    if not is_valid:
        return {
            "ok": False,
            "status": "BLOCKED_URL",
            "http_status": None,
            "routed_branch": routed_branch,
            "payload": payload,
            "response_body": None,
            "latency_ms": 0.0,
            "error": reason,
        }

    headers = {"Content-Type": "application/json"}
    if secret_header and str(secret_header).strip():
        headers["X-Webhook-Secret"] = str(secret_header).strip()

    body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        webhook_url.strip(),
        data=body_bytes,
        headers=headers,
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            resp_text = resp.read().decode("utf-8", errors="ignore")
            return {
                "ok": 200 <= resp.status < 300,
                "status": "SENT" if 200 <= resp.status < 300 else "HTTP_ERROR",
                "http_status": resp.status,
                "routed_branch": routed_branch,
                "payload": payload,
                "response_body": resp_text,
                "latency_ms": elapsed_ms,
                "error": None if 200 <= resp.status < 300 else f"HTTP {resp.status}",
            }
    except urllib.error.HTTPError as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        err_body = exc.read().decode("utf-8", errors="ignore")
        return {
            "ok": False,
            "status": "HTTP_ERROR",
            "http_status": exc.code,
            "routed_branch": routed_branch,
            "payload": payload,
            "response_body": err_body,
            "latency_ms": elapsed_ms,
            "error": f"HTTP {exc.code}: {err_body[:160]}",
        }
    except (TimeoutError, socket.timeout) as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": False,
            "status": "TIMEOUT",
            "http_status": None,
            "routed_branch": routed_branch,
            "payload": payload,
            "response_body": None,
            "latency_ms": elapsed_ms,
            "error": f"Webhook request timed out after {timeout}s: {exc}",
        }
    except urllib.error.URLError as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        is_timeout = isinstance(exc.reason, (TimeoutError, socket.timeout)) or "timed out" in str(exc.reason).lower()
        return {
            "ok": False,
            "status": "TIMEOUT" if is_timeout else "ERROR",
            "http_status": None,
            "routed_branch": routed_branch,
            "payload": payload,
            "response_body": None,
            "latency_ms": elapsed_ms,
            "error": str(exc.reason or exc),
        }
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": False,
            "status": "ERROR",
            "http_status": None,
            "routed_branch": routed_branch,
            "payload": payload,
            "response_body": None,
            "latency_ms": elapsed_ms,
            "error": str(exc),
        }

"""Hardened Gemini configuration, prompt construction, API client, and local summary fallback."""
import html
import json
import os
import socket
import sys
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_PRIMARY_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODEL = "gemini-3.1-flash-lite"


class GeminiCallError(Exception):
    """Base error for Gemini API failures."""


class ModelUnavailableError(GeminiCallError):
    """Raised when the requested Gemini model is missing or unsupported (HTTP 404/400)."""


class QuotaLimitError(GeminiCallError):
    """Raised when Gemini quota or rate limit is exceeded (HTTP 429)."""


class TemporaryServiceError(GeminiCallError):
    """Raised on transient HTTP 5xx, network, or timeout errors."""


def escape_html_text(text):
    """Escape text safely before interpolating into HTML containers."""
    if text is None:
        return ""
    return html.escape(str(text), quote=True)


def _read_streamlit_secrets(base_dir="."):
    """Safely load secrets from st.secrets (if running under Streamlit) or .streamlit/secrets.toml."""
    secrets_dict = {}
    try:
        import streamlit as st

        if hasattr(st, "secrets") and st.secrets is not None:
            secrets_dict = dict(st.secrets)
    except Exception:
        pass

    secrets_path = Path(base_dir) / ".streamlit" / "secrets.toml"
    if not secrets_dict and secrets_path.is_file():
        try:
            with open(secrets_path, "rb") as f:
                secrets_dict = tomllib.load(f)
        except Exception as e:
            sys.stderr.write(f"Warning: Failed to parse {secrets_path}: {e}\n")
    return secrets_dict


def get_gemini_config(base_dir="."):
    """Load Gemini configuration with environment variables taking precedence over Streamlit secrets."""
    secrets_dict = _read_streamlit_secrets(base_dir=base_dir)

    def lookup_secret(keys):
        for k in keys:
            val = secrets_dict.get(k)
            if isinstance(val, str) and val.strip():
                return val.strip()
            gemini_sec = secrets_dict.get("gemini", {})
            if isinstance(gemini_sec, dict):
                gval = gemini_sec.get(k)
                if isinstance(gval, str) and gval.strip():
                    return gval.strip()
        return None

    api_key = os.environ.get("GEMINI_API_KEY")
    key_src = "environment" if api_key else None
    if not api_key:
        api_key = lookup_secret(["GEMINI_API_KEY", "gemini_api_key", "api_key", "key"])
        if api_key:
            key_src = "streamlit_secrets"

    primary_model = os.environ.get("GEMINI_MODEL") or os.environ.get("GEMINI_PRIMARY_MODEL")
    if not primary_model:
        primary_model = lookup_secret(["GEMINI_MODEL", "model", "model_id", "primary_model"])
    if not primary_model:
        primary_model = DEFAULT_PRIMARY_MODEL

    fallback_model = os.environ.get("GEMINI_FALLBACK_MODEL")
    if not fallback_model:
        fallback_model = lookup_secret(["GEMINI_FALLBACK_MODEL", "fallback_model", "fallback_model_id"])
    if not fallback_model:
        fallback_model = DEFAULT_FALLBACK_MODEL

    return {
        "api_key": api_key,
        "primary_model": primary_model,
        "fallback_model": fallback_model,
        "key_configured": bool(api_key),
        "key_source": key_src or "none",
    }


def generate_local_summary(data):
    """Plain-English deterministic fallback summary referencing exact defect_score QC policy thresholds."""
    action_label = data.get("action_label", "Pass Candidate")
    detector = data.get("defect_detector", {})
    p_def = detector.get("defective_probability")
    p_ok = detector.get("ok_probability")
    tau_pass = detector.get("pass_threshold", 0.50)
    tau_hold = detector.get("hold_threshold", 0.76)

    def_str = f"{p_def:.4f}" if p_def is not None else "N/A"
    ok_str = f"{p_ok:.4f}" if p_ok is not None else "N/A"

    if action_label == "Pass Candidate":
        return (
            f"The defect model produced a Defect score of {def_str} (complementary OK score: {ok_str}). "
            f"Because the Defect score is below the {tau_pass:.2f} Pass cutoff (< {tau_pass:.2f}), "
            f"the system assigns Pass Candidate. Pass candidate. Follow your normal release procedure."
        )
    if action_label == "Manual Review":
        return (
            f"The defect model produced a Defect score of {def_str} (complementary OK score: {ok_str}). "
            f"Because the Defect score falls in the Manual Review band "
            f"({tau_pass:.2f} <= defect_score < {tau_hold:.2f}), "
            f"the system assigns Manual Review. Conduct visual inspection at review station"
        )
    if action_label == "Hold":
        return (
            f"The defect model produced a Defect score of {def_str} (complementary OK score: {ok_str}). "
            f"Because the Defect score meets or exceeds the {tau_hold:.2f} Hold cutoff (>= {tau_hold:.2f}), "
            f"the system assigns Hold. Hold for supervisor review."
        )
    return f"Disposition: {action_label}. Next action: {data.get('next_action', '')}"


def build_gemini_prompt(data):
    """Construct a plain-English Gemini explanation prompt grounded strictly in defect_score thresholds."""
    action_label = data.get("action_label", "Unknown")
    next_action = data.get("next_action", "")
    p_supp = data.get("gatekeeper", {}).get("supported_probability", 0.0)
    det = data.get("defect_detector", {})
    p_def = det.get("defective_probability", 0.0)
    p_ok = det.get("ok_probability", 1.0 - p_def)
    tau_pass = det.get("pass_threshold", 0.50)
    tau_hold = det.get("hold_threshold", 0.76)

    return (
        f"You are explaining an automated visual inspection result to a quality reviewer in plain English.\n"
        f"Actual model results:\n"
        f"- Photo eligibility score (Stage 1 Gatekeeper): {p_supp:.4f} (accepted)\n"
        f"- Defect Inspection Verdict: {action_label}\n"
        f"- Prescribed action (What to do next): {next_action}\n"
        f"- Model Defect score (defect_score): {p_def:.4f}\n"
        f"- Complementary OK score (1 - defect_score): {p_ok:.4f}\n"
        f"- QC Policy Routing Rules (evaluated strictly on defect_score):\n"
        f"  * Pass Candidate: defect_score < {tau_pass:.2f}\n"
        f"  * Manual Review: {tau_pass:.2f} <= defect_score < {tau_hold:.2f}\n"
        f"  * Hold: defect_score >= {tau_hold:.2f}\n\n"
        f"Instructions:\n"
        f"1. Write 2 short, complete sentences (under 55 words total) in plain English stating the verdict "
        f"'{action_label}', the Defect score ({p_def:.4f}) relative to the exact routing rule above, and the complementary OK score ({p_ok:.4f}).\n"
        f"2. End with the prescribed action: '{next_action}'.\n"
        f"3. Do NOT claim that both OK and Defect scores independently satisfy acceptance thresholds, do NOT change the decision, "
        f"do NOT invent any specific physical defect details (no mention of cracks, porosity, holes, etc.), "
        f"and do NOT claim that physical defects were confirmed."
    )


def _call_gemini_api(model_name, api_key, prompt, timeout=20, simulate=None):
    """Call Google Gemini generateContent endpoint using x-goog-api-key header (never query param)."""
    if simulate:
        sim = str(simulate).lower()
        if sim in ["404", "model_unavailable", "not_found"]:
            raise ModelUnavailableError(f"Simulated 404 for {model_name}")
        if sim in ["429", "quota", "rate_limit"]:
            raise QuotaLimitError(f"Simulated 429 for {model_name}")
        if sim in ["500", "503", "service_error", "temporary_error", "timeout"]:
            raise TemporaryServiceError(f"Simulated service error for {model_name}")
        if sim in ["success", "mock_success"]:
            return f"Simulated Gemini explanation ({model_name})."

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 350},
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                resp_json = json.loads(resp.read().decode("utf-8"))
                candidates = resp_json.get("candidates", [])
                if candidates and "content" in candidates[0]:
                    parts = candidates[0]["content"].get("parts", [])
                    if parts and "text" in parts[0]:
                        return parts[0]["text"].strip()
                raise ValueError("Empty response payload from Gemini API.")
            raise TemporaryServiceError(f"Unexpected HTTP status {resp.status}")
    except urllib.error.HTTPError as e:
        err_msg = e.read().decode("utf-8", errors="ignore")
        if e.code == 404:
            raise ModelUnavailableError(f"Model unavailable (HTTP 404): {err_msg[:120]}")
        if e.code == 429:
            raise QuotaLimitError(f"Quota exceeded (HTTP 429): {err_msg[:120]}")
        if e.code in [500, 502, 503, 504]:
            raise TemporaryServiceError(f"Temporary service error (HTTP {e.code}): {err_msg[:120]}")
        if e.code == 400 and ("not found" in err_msg.lower() or "not supported" in err_msg.lower()):
            raise ModelUnavailableError(f"Model unavailable (HTTP 400): {err_msg[:120]}")
        raise RuntimeError(f"Gemini API HTTP {e.code}: {err_msg[:120]}")
    except (urllib.error.URLError, TimeoutError, socket.timeout) as e:
        raise TemporaryServiceError(f"Network/timeout error: {e}")


def generate_gemini_qa_summary(data, api_key=None, config_override=None, simulation=None):
    """Explain the inspection decision with Gemini primary -> fallback -> Local summary, HTML-escaped."""
    config = config_override or get_gemini_config()
    key = api_key or config.get("api_key")
    primary_model = config.get("primary_model", DEFAULT_PRIMARY_MODEL)
    fallback_model = config.get("fallback_model", DEFAULT_FALLBACK_MODEL)

    if not key:
        raw_local = generate_local_summary(data)
        return {
            "success": True,
            "source": "local",
            "is_local": True,
            "label": "Local summary",
            "raw_summary": raw_local,
            "summary": escape_html_text(raw_local),
            "model_used": None,
            "fallback_used": False,
            "reason": "GEMINI_API_KEY is not configured in environment or Streamlit Secrets.",
        }

    prompt = build_gemini_prompt(data)
    primary_sim = simulation.get("primary") if isinstance(simulation, dict) else (
        "404" if simulation in ["primary_404", "primary_unavailable"] else (
        "429" if simulation in ["primary_429", "both_fail"] else None))
    fallback_sim = simulation.get("fallback") if isinstance(simulation, dict) else (
        "503" if simulation == "both_fail" else None)

    primary_error = None
    try:
        raw_text = _call_gemini_api(primary_model, key, prompt, simulate=primary_sim)
        return {
            "success": True,
            "source": "gemini",
            "is_local": False,
            "label": f"Gemini ({primary_model})",
            "raw_summary": raw_text,
            "summary": escape_html_text(raw_text),
            "model_used": primary_model,
            "fallback_used": False,
            "reason": None,
        }
    except Exception as e:
        primary_error = str(e)

    try:
        raw_text = _call_gemini_api(fallback_model, key, prompt, simulate=fallback_sim)
        return {
            "success": True,
            "source": "gemini",
            "is_local": False,
            "label": f"Gemini ({fallback_model})",
            "raw_summary": raw_text,
            "summary": escape_html_text(raw_text),
            "model_used": fallback_model,
            "fallback_used": True,
            "reason": f"Fallback used after primary ({primary_model}) error.",
        }
    except Exception as e:
        fallback_error = str(e)

    raw_local = generate_local_summary(data)
    return {
        "success": True,
        "source": "local",
        "is_local": True,
        "label": "Local summary",
        "raw_summary": raw_local,
        "summary": escape_html_text(raw_local),
        "model_used": None,
        "fallback_used": True,
        "reason": f"Gemini unreachable ({primary_error}; {fallback_error}).",
    }

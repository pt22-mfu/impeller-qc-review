"""Dark Industrial Glassmorphism + Teal HMI theme, non-tiling background loader, and CSS injection."""
import base64
from functools import lru_cache
from pathlib import Path

import streamlit as st


@lru_cache(maxsize=4)
def load_blueprint_bg_data_uri(base_dir=".") -> str | None:
    """Load dark industrial background JPEG/PNG from assets/ as a cached base64 data URI."""
    root = Path(base_dir)
    candidates = [
        (root / "assets" / "factory_dark_bg.jpeg", "image/jpeg"),
        (root / "assets" / "factory_dark_bg.jpg", "image/jpeg"),
        (root / "assets" / "factory_dark_bg.png", "image/png"),
        (root / "assets" / "factory_blueprint_bg.jpeg", "image/jpeg"),
        (root / "assets" / "factory_blueprint_bg.jpg", "image/jpeg"),
        (root / "assets" / "factory_blueprint_bg.png", "image/png"),
    ]
    for path, mime in candidates:
        if path.is_file():
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{encoded}"
    return None


def build_smart_factory_css(base_dir=".") -> str:
    """Build Dark Industrial Glassmorphism + Teal stylesheet with non-tiling fixed background."""
    bg_uri = load_blueprint_bg_data_uri(str(base_dir))
    if bg_uri:
        background_before_rule = (
            f'background-color: #0B0E11 !important;\n'
            f'  background-image: linear-gradient(rgba(11, 14, 17, 0.48), rgba(11, 14, 17, 0.56)), '
            f'url("{bg_uri}") !important;'
        )
    else:
        background_before_rule = (
            "background-color: #0B0E11 !important;\n"
            "  background-image: radial-gradient(circle at 18% 15%, rgba(20, 184, 166, 0.14), transparent 45%),\n"
            "    radial-gradient(circle at 82% 80%, rgba(180, 120, 60, 0.10), transparent 45%) !important;"
        )

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {{
  --sf-bg: #0B0E11;
  --sf-glass: rgba(15, 20, 27, 0.86);
  --sf-glass-solid: rgba(18, 23, 30, 0.94);
  --sf-border: rgba(255, 255, 255, 0.11);
  --sf-shadow: 0 10px 30px rgba(0, 0, 0, 0.50), inset 0 1px 0 rgba(255, 255, 255, 0.06);
  --sf-text: #FFFFFF;
  --sf-text-body: #F8FAFC;
  --sf-muted: #CBD5E1;
  --sf-subtle: #E2E8F0;
  --sf-teal: #14B8A6;
  --sf-teal-dark: #0D9488;
  --sf-teal-soft: rgba(20, 184, 166, 0.15);
  --sf-pass-fg: #34D399;
  --sf-pass-bg: rgba(16, 185, 129, 0.14);
  --sf-pass-bd: rgba(52, 211, 153, 0.35);
  --sf-review-fg: #FBBF24;
  --sf-review-bg: rgba(245, 158, 11, 0.14);
  --sf-review-bd: rgba(251, 191, 36, 0.35);
  --sf-hold-fg: #F87171;
  --sf-hold-bg: rgba(239, 68, 68, 0.15);
  --sf-hold-bd: rgba(248, 113, 113, 0.40);
  --sf-unsupp-fg: #CBD5E1;
  --sf-unsupp-bg: rgba(148, 163, 184, 0.14);
  --sf-unsupp-bd: rgba(148, 163, 184, 0.30);
}}

html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
  color: var(--sf-text-body) !important;
  font-family: "Inter", "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif !important;
  font-size: 16px !important;
  line-height: 1.55 !important;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  text-rendering: optimizeLegibility;
  overflow-x: hidden !important;
  max-width: 100vw !important;
}}

.stApp {{
  background-color: #0B0E11 !important;
  background-image: none !important;
  position: relative !important;
}}

.stApp::before {{
  content: "";
  position: fixed;
  inset: 0;
  z-index: 0;
  pointer-events: none;
  background-repeat: no-repeat !important;
  background-size: cover !important;
  background-position: center center !important;
  {background_before_rule}
}}

.stApp > * {{
  position: relative;
  z-index: 1;
}}

[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"] {{
  background: transparent !important;
}}

[data-testid="stHeaderActionElements"] {{
  display: none !important;
}}

.stMarkdown, .stMarkdown p, .stMarkdown li,
label, [data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"],
[data-testid="stExpander"] summary p {{
  font-family: "Inter", "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif !important;
  font-size: 15.5px !important;
  line-height: 1.55 !important;
  font-weight: 500;
  color: var(--sf-text-body) !important;
}}

[data-testid="stCaptionContainer"] p,
.stRadio div[role="radiogroup"] label p,
[data-testid="stSelectbox"] div[data-baseweb="select"] span {{
  font-size: 15.5px !important;
  color: var(--sf-subtle) !important;
}}

[data-testid="stIconMaterial"], .material-symbols-rounded {{
  font-family: "Material Symbols Rounded", "Material Icons", sans-serif !important;
}}

.sf-mono {{
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace !important;
  color: var(--sf-text-body);
}}

@keyframes sfPulse {{
  0%, 100% {{
    box-shadow: 0 0 0 0 rgba(20, 184, 166, 0.70);
    opacity: 1;
  }}
  50% {{
    box-shadow: 0 0 0 6px rgba(20, 184, 166, 0.0);
    opacity: 0.85;
  }}
}}

/* Header & Smart Factory Badges */
.sf-header-bar {{
  background: var(--sf-glass);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--sf-border);
  border-left: 5px solid var(--sf-teal);
  border-radius: 16px;
  box-shadow: var(--sf-shadow);
  padding: 18px 22px;
  margin-bottom: 16px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}}

h1.main-page-title,
.stMarkdown h1.main-page-title,
.stMarkdown h1.main-page-title span {{
  font-family: "Plus Jakarta Sans", "Inter", sans-serif !important;
  font-size: 28px !important;
  font-weight: 700 !important;
  letter-spacing: -0.02em;
  color: #FFFFFF !important;
  margin: 0 !important;
  padding: 0 !important;
  line-height: 1.2 !important;
}}

.sf-header-meta {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}}

.sf-edition-pill {{
  display: inline-flex;
  align-items: center;
  padding: 6px 13px;
  border-radius: 999px;
  background: var(--sf-teal-soft);
  border: 1px solid rgba(20, 184, 166, 0.45);
  color: #5EEAD4 !important;
  font-family: "JetBrains Mono", monospace !important;
  font-size: 13px !important;
  font-weight: 700 !important;
  letter-spacing: 0.04em;
}}

.sf-status-pill {{
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 13px;
  border-radius: 999px;
  background: rgba(16, 185, 129, 0.16);
  border: 1px solid rgba(52, 211, 153, 0.40);
  color: #A7F3D0 !important;
  font-size: 13.5px !important;
  font-weight: 600 !important;
}}

.sf-status-dot {{
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #14B8A6;
  display: inline-block;
  animation: sfPulse 2.2s infinite ease-in-out;
}}

h2.section-heading,
.stMarkdown h2.section-heading {{
  font-family: "Plus Jakarta Sans", "Inter", sans-serif !important;
  font-size: 21px !important;
  font-weight: 700 !important;
  color: #F8FAFC !important;
  margin: 4px 0 12px 0 !important;
  padding: 0 0 6px 0 !important;
  border-bottom: 2px solid var(--sf-teal);
}}

.stMarkdown h2.section-heading span {{
  font-family: "Plus Jakarta Sans", "Inter", sans-serif !important;
  font-size: 21px !important;
  font-weight: 700 !important;
  color: #F8FAFC !important;
  padding: 0 !important;
}}

/* Floating Dark Glass Cards */
.sf-card, .description-box, .panel-box, .sf-result-card, .gemini-box {{
  background: var(--sf-glass);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--sf-border);
  border-radius: 16px;
  box-shadow: var(--sf-shadow);
  padding: 16px 18px;
  margin-bottom: 14px;
  color: var(--sf-text-body) !important;
  transition: transform 0.15s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}}

.sf-card:hover, .sf-kpi-card:hover, .sf-result-card:hover {{
  transform: translateY(-1px);
  border-color: rgba(20, 184, 166, 0.45);
  box-shadow: 0 0 18px rgba(20, 184, 166, 0.14), 0 10px 30px rgba(0, 0, 0, 0.45);
}}

.sf-result-card {{
  border-left: 5px solid var(--sf-teal);
}}

/* 4-Card Real-Time Telemetry Strip */
.sf-kpi-grid {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}}

.sf-kpi-card {{
  background: var(--sf-glass);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--sf-border);
  border-top: 3px solid var(--sf-teal);
  border-radius: 16px;
  box-shadow: var(--sf-shadow);
  padding: 14px 16px;
  transition: transform 0.15s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}}

.sf-kpi-label {{
  font-size: 13px !important;
  font-weight: 600 !important;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--sf-muted) !important;
  margin-bottom: 6px;
}}

.sf-kpi-value {{
  font-family: "JetBrains Mono", monospace !important;
  font-size: 27px !important;
  font-weight: 700 !important;
  color: #FFFFFF !important;
  line-height: 1.25;
}}

.sf-kpi-sub {{
  font-family: "JetBrains Mono", monospace !important;
  font-size: 13.5px !important;
  color: var(--sf-muted) !important;
  margin-top: 6px;
}}

/* 3-Node Automated Pipeline Stepper */
.sf-stepper-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin: 8px 0 14px 0;
}}

.sf-stepper-node {{
  background: var(--sf-glass);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--sf-border);
  border-radius: 14px;
  box-shadow: var(--sf-shadow);
  padding: 11px 13px;
}}

.sf-stepper-node.state-ok {{ border-left: 4px solid var(--sf-pass-fg); }}
.sf-stepper-node.state-warn {{ border-left: 4px solid var(--sf-review-fg); }}
.sf-stepper-node.state-danger {{ border-left: 4px solid var(--sf-hold-fg); }}
.sf-stepper-node.state-blocked {{ border-left: 4px solid var(--sf-unsupp-fg); }}
.sf-stepper-node.state-idle {{ border-left: 4px solid rgba(148, 163, 184, 0.35); }}

.sf-step-title {{
  font-size: 14.5px !important;
  font-weight: 600 !important;
  color: #F8FAFC !important;
}}

.sf-step-status {{
  font-family: "JetBrains Mono", monospace !important;
  font-size: 13.5px !important;
  color: var(--sf-muted) !important;
  margin-top: 4px;
}}

/* High-Contrast Dark Semantic Badges */
.verdict-badge {{
  display: inline-block;
  padding: 7px 16px;
  border-radius: 999px;
  font-family: "Plus Jakarta Sans", "Inter", sans-serif !important;
  font-size: 16px !important;
  font-weight: 700 !important;
  margin-bottom: 12px;
}}

.verdict-pass {{
  background-color: var(--sf-pass-bg);
  color: var(--sf-pass-fg) !important;
  border: 1px solid var(--sf-pass-bd);
}}

.verdict-review {{
  background-color: var(--sf-review-bg);
  color: var(--sf-review-fg) !important;
  border: 1px solid var(--sf-review-bd);
}}

.verdict-hold {{
  background-color: var(--sf-hold-bg);
  color: var(--sf-hold-fg) !important;
  border: 1px solid var(--sf-hold-bd);
}}

.verdict-rejected {{
  background-color: var(--sf-unsupp-bg);
  color: var(--sf-unsupp-fg) !important;
  border: 1px solid var(--sf-unsupp-bd);
}}

.next-action-block {{
  background-color: rgba(11, 14, 17, 0.72);
  border: 1px solid rgba(255, 255, 255, 0.10);
  border-left: 4px solid var(--sf-teal);
  border-radius: 10px;
  padding: 12px 15px;
  margin: 6px 0 14px 0;
  font-size: 16px !important;
  line-height: 1.55 !important;
  color: #F8FAFC !important;
}}

/* Score Tiles */
.scores-row {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin-top: 8px;
}}

.score-tile {{
  background-color: rgba(11, 14, 17, 0.62);
  border: 1px solid rgba(255, 255, 255, 0.09);
  border-radius: 12px;
  padding: 11px 14px;
}}

.score-tile-label {{
  font-size: 13px !important;
  font-weight: 600 !important;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--sf-muted) !important;
  margin-bottom: 4px;
}}

.score-tile-value {{
  font-family: "JetBrains Mono", monospace !important;
  font-size: 29px !important;
  font-weight: 700 !important;
  color: #FFFFFF !important;
}}

/* Luminous Dark Threshold Gauge */
.sf-gauge-wrap {{
  margin-top: 14px;
  padding: 14px 16px;
  border-radius: 12px;
  background: rgba(11, 14, 17, 0.72);
  border: 1px solid rgba(255, 255, 255, 0.10);
}}

.sf-gauge-header {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 13.5px !important;
  font-weight: 700 !important;
  color: var(--sf-subtle) !important;
  margin-bottom: 10px;
}}

.sf-gauge-track {{
  position: relative;
  height: 16px;
  border-radius: 999px;
  overflow: visible;
  display: flex;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(255, 255, 255, 0.12);
}}

.sf-gauge-zone-pass {{
  background: linear-gradient(90deg, rgba(16, 185, 129, 0.25), rgba(52, 211, 153, 0.42));
  border-radius: 999px 0 0 999px;
}}

.sf-gauge-zone-review {{
  background: linear-gradient(90deg, rgba(245, 158, 11, 0.35), rgba(251, 191, 36, 0.45));
}}

.sf-gauge-zone-hold {{
  background: linear-gradient(90deg, rgba(239, 68, 68, 0.35), rgba(248, 113, 113, 0.48));
  border-radius: 0 999px 999px 0;
}}

.sf-gauge-pin {{
  position: absolute;
  top: -4px;
  width: 4px;
  height: 24px;
  border-radius: 2px;
  background: #F8FAFC;
  transform: translateX(-50%);
  box-shadow: 0 0 10px rgba(20, 184, 166, 0.85), 0 0 0 2px rgba(20, 184, 166, 0.55);
}}

.sf-gauge-ticks {{
  position: relative;
  height: 20px;
  margin-top: 7px;
  font-family: "JetBrains Mono", monospace !important;
  font-size: 13px !important;
  font-weight: 600 !important;
  color: var(--sf-subtle) !important;
}}

.sf-gauge-tick {{
  position: absolute;
  transform: translateX(-50%);
  white-space: nowrap;
}}

.sf-gauge-tick.left {{ left: 0%; transform: none; }}
.sf-gauge-tick.right {{ right: 0%; transform: none; }}

/* Gemini Explanation Box */
.gemini-box {{
  border-left: 5px solid var(--sf-teal);
  margin-top: 10px;
}}

.gemini-source-tag {{
  display: inline-block;
  background: var(--sf-teal-soft);
  border: 1px solid rgba(20, 184, 166, 0.45);
  color: #5EEAD4 !important;
  font-family: "JetBrains Mono", monospace !important;
  font-size: 13px !important;
  font-weight: 700 !important;
  padding: 4px 12px;
  border-radius: 999px;
  margin-bottom: 10px;
}}

/* Interactive Buttons & Native Dark Streamlit Widget Polish */
div.stButton > button, div.stDownloadButton > button {{
  font-family: "Inter", sans-serif !important;
  font-size: 15px !important;
  font-weight: 600 !important;
  border-radius: 10px !important;
  min-height: 44px !important;
  transition: transform 0.15s ease, box-shadow 0.2s ease, border-color 0.2s ease, background-color 0.15s ease;
}}

div.stButton > button p, div.stDownloadButton > button p {{
  font-size: 15px !important;
  font-weight: 600 !important;
}}

div.stButton > button:hover, div.stDownloadButton > button:hover {{
  transform: translateY(-1px);
  box-shadow: 0 0 16px rgba(20, 184, 166, 0.22);
}}

div.stButton > button[kind="primary"] {{
  background: linear-gradient(135deg, #0D9488, #14B8A6) !important;
  border: 1px solid rgba(94, 234, 212, 0.45) !important;
  color: #062825 !important;
}}

div.stButton > button[kind="primary"] p,
div.stButton > button[kind="primary"] span:not([data-testid="stIconMaterial"]) {{
  color: #042F2E !important;
  font-weight: 700 !important;
}}

div.stButton > button[kind="secondary"],
div.stDownloadButton > button {{
  background: rgba(18, 23, 30, 0.85) !important;
  border: 1px solid rgba(20, 184, 166, 0.42) !important;
  color: var(--sf-text-body) !important;
}}

div.stButton > button[kind="secondary"]:hover,
div.stDownloadButton > button:hover {{
  border-color: var(--sf-teal) !important;
  background: rgba(20, 184, 166, 0.14) !important;
}}

/* File Uploader, Selectbox, TextInput, Expander & DataFrame Dark Glass */
[data-testid="stFileUploader"] section {{
  background: var(--sf-glass) !important;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 2px dashed rgba(20, 184, 166, 0.50) !important;
  border-radius: 14px !important;
  color: var(--sf-text-body) !important;
}}

[data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section span:not([data-testid="stIconMaterial"]) {{
  color: var(--sf-muted) !important;
  font-size: 14.5px !important;
}}

[data-testid="stFileUploader"] section button {{
  background: rgba(20, 184, 166, 0.18) !important;
  border: 1px solid rgba(20, 184, 166, 0.55) !important;
  color: #99F6E4 !important;
  font-size: 15px !important;
  font-weight: 600 !important;
}}

[data-testid="stSelectbox"] > div > div,
[data-testid="stTextInput"] input {{
  background: rgba(15, 20, 27, 0.90) !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important;
  color: var(--sf-text-body) !important;
  font-size: 15.5px !important;
  border-radius: 10px !important;
}}

[data-testid="stSelectbox"] > div > div:focus-within,
[data-testid="stTextInput"] input:focus {{
  border-color: var(--sf-teal) !important;
  box-shadow: 0 0 0 2px rgba(20, 184, 166, 0.25) !important;
}}

[data-testid="stExpander"] {{
  background: var(--sf-glass) !important;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--sf-border) !important;
  border-radius: 16px !important;
  box-shadow: var(--sf-shadow);
}}

[data-testid="stDataFrame"] {{
  background: var(--sf-glass) !important;
  border: 1px solid var(--sf-border) !important;
  border-radius: 12px !important;
  overflow: hidden;
}}

/* Preview Frame Dark Bezel */
[data-testid="stImage"] img {{
  width: 100% !important;
  height: auto !important;
  max-height: 360px !important;
  object-fit: contain !important;
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 12px;
  background-color: #0B0E11;
}}

.details-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 14.5px !important;
  line-height: 1.5 !important;
  background: rgba(11, 14, 17, 0.82);
  border-radius: 10px;
  overflow: hidden;
}}

.details-table th, .details-table td {{
  padding: 10px 12px;
  text-align: left;
  border: 1px solid rgba(255, 255, 255, 0.11);
  color: var(--sf-text-body) !important;
}}

.details-table th {{
  background-color: rgba(20, 184, 166, 0.16);
  color: #99F6E4 !important;
  font-weight: 700;
}}

/* Optical Feed Standby & Inline Quick Test Presets */
.sf-standby-viewfinder {{
  background: var(--sf-glass);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px dashed rgba(20, 184, 166, 0.40);
  border-radius: 16px;
  box-shadow: var(--sf-shadow);
  padding: 28px 18px;
  text-align: center;
  margin: 10px 0 14px 0;
}}

.sf-standby-badge {{
  display: inline-block;
  font-family: "JetBrains Mono", monospace !important;
  font-size: 13px !important;
  font-weight: 700 !important;
  letter-spacing: 0.05em;
  color: #5EEAD4 !important;
  background: var(--sf-teal-soft);
  border: 1px solid rgba(20, 184, 166, 0.40);
  border-radius: 999px;
  padding: 5px 13px;
  margin-bottom: 10px;
}}

.sf-standby-title {{
  font-family: "Plus Jakarta Sans", "Inter", sans-serif !important;
  font-size: 17px !important;
  font-weight: 700 !important;
  color: var(--sf-text) !important;
  margin-bottom: 5px;
}}

.sf-standby-sub {{
  font-size: 14.5px !important;
  color: var(--sf-muted) !important;
}}

.sf-presets-label {{
  font-family: "JetBrains Mono", monospace !important;
  font-size: 13px !important;
  font-weight: 600 !important;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--sf-muted) !important;
  margin: 6px 0 6px 0;
}}

/* Benchmark KPI Grid & Dark Tabs */
.sf-bench-kpi-grid {{
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}}

[data-testid="stTabs"] [role="tablist"] {{
  gap: 8px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.22);
}}

[data-testid="stTabs"] button[role="tab"] {{
  color: var(--sf-muted) !important;
  font-size: 15px !important;
  font-weight: 600 !important;
}}

[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
  color: #5EEAD4 !important;
  border-bottom-color: #14B8A6 !important;
}}

/* Minimal Flat Website Footer */
.sf-footer {{
  background: transparent !important;
  backdrop-filter: none !important;
  -webkit-backdrop-filter: none !important;
  border: none !important;
  border-top: 1px solid rgba(148, 163, 184, 0.18) !important;
  border-radius: 0 !important;
  box-shadow: none !important;
  margin-top: 44px;
  padding: 18px 2px 8px 2px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
}}

.sf-footer-brand {{
  font-family: "Inter", sans-serif !important;
  font-size: 14px !important;
  font-weight: 400 !important;
  color: #94A3B8 !important;
}}

.sf-footer-accent {{
  color: #E2E8F0 !important;
  font-weight: 600 !important;
}}

.sf-footer-links {{
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 20px;
  max-width: 100%;
}}

.sf-footer-link {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 0;
  border: none;
  background: transparent;
  color: #94A3B8 !important;
  text-decoration: none !important;
  font-family: "Inter", sans-serif !important;
  font-size: 14px !important;
  font-weight: 400 !important;
  max-width: 100%;
  overflow-wrap: anywhere;
  transition: color 0.15s ease;
}}

.sf-footer-link:hover {{
  color: #14B8A6 !important;
  text-decoration: underline !important;
}}

@media (max-width: 1024px) {{
  .sf-kpi-grid, .sf-bench-kpi-grid {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}
}}

@media (max-width: 768px) {{
  .block-container {{
    padding-left: 12px !important;
    padding-right: 12px !important;
    padding-top: 10px !important;
  }}
  h1.main-page-title,
  .stMarkdown h1.main-page-title,
  .stMarkdown h1.main-page-title span {{
    font-size: 22px !important;
  }}
  .sf-kpi-grid, .sf-bench-kpi-grid {{
    grid-template-columns: 1fr;
  }}
  .sf-stepper-grid {{
    grid-template-columns: 1fr;
  }}
  .scores-row {{
    grid-template-columns: 1fr;
  }}
  .sf-gauge-ticks {{
    font-size: 11px !important;
  }}
  .sf-footer {{
    padding: 16px 2px 6px 2px;
  }}
  .sf-footer-links {{
    gap: 14px;
  }}
  .sf-footer-link {{
    font-size: 13.5px !important;
  }}
  .details-table {{
    display: block;
    overflow-x: auto;
  }}
}}
</style>
"""


def inject_smart_factory_theme(base_dir="."):
    """Inject the Dark Industrial Glassmorphism + Teal CSS and non-tiling background canvas."""
    st.markdown(build_smart_factory_css(base_dir=base_dir), unsafe_allow_html=True)

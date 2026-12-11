# Defect Detection System for Pump Impellers — Smart Factory Portfolio Edition

An automated two-stage visual quality control (QC) inspection system for cast pump impellers, built with TensorFlow/Keras (`MobileNetV2`), Streamlit, Grad-CAM explainability, on-demand Gemini explanations, Human-in-the-Loop (HITL) operator disposition, and outbound n8n factory automation.

- **Live App:** [https://impeller-qc-review.streamlit.app/](https://impeller-qc-review.streamlit.app/)
- **Deployment Target:** Streamlit Community Cloud (`app.py`, `runtime.txt` = `python-3.11.9`)

---

## System Architecture

```mermaid
flowchart TD
    A["Optical Acquisition: Upload / Live Camera / Blind Held-Out Catalog / Conveyor Batch"] --> B["Stage 1: MobileNetV2 Input Checker (tau = 0.0049)"]
    B -->|"p_supp < 0.0049"| C["BLOCKED: Unsupported Image (Stage 2 Skipped)"]
    B -->|"p_supp >= 0.0049"| D["Stage 2: MobileNetV2 Defect Classifier (Compiled @tf.function)"]
    D -->|"p_def < 0.50"| E["Pass Candidate"]
    D -->|"0.50 <= p_def < 0.76"| F["Manual Review"]
    D -->|"p_def >= 0.76"| G["Hold"]
    E & F & G --> H["Grad-CAM Heatmap (out_relu) + HITL Disposition + 1-Page HTML QC Ticket"]
    E & F & G --> I["On-Demand Gemini Explainer (3.5-flash-lite -> 3.1-flash-lite -> Local Summary)"]
    C & E & F & G --> J["n8n Outbound Webhook + Session Audit Log (.csv)"]
```

### Core Safeguards
- **Strict Stage 1 Isolation:** Stage 2 defect scoring never loads or runs when Stage 1 rejects an unsupported or off-angle image.
- **LLM Non-Override Guardrail:** Gemini receives only structured scores, locked thresholds, and the prescribed QC route (never raw image pixels) and cannot alter deterministic routing.
- **Blind Held-Out Integrity:** Held-out catalog selections (`1,041` casting + `17` unsupported) keep ground-truth labels and raw filenames hidden—including inside the Session Inspection Audit Log and n8n payloads—until explicitly revealed.

---

## Locked Held-Out Test Benchmarks

Evaluated on strictly held-out test cohorts (`outputs/test_benchmark.json` and `outputs/input_checker/test_metrics.json`):

### Defect Classifier Comparison (`1,041` Test Parts @ `0.50` Cutoff)
| Model | Accuracy | Precision | Recall | F1-Score | Confusion Matrix (`TN / FP / FN / TP`) |
|---|---:|---:|---:|---:|---|
| Logistic Regression Baseline (32×32 grayscale) | 83.77% | 83.57% | 89.53% | 86.45% | `333 / 106 / 63 / 539` |
| **MobileNetV2 Transfer Learning (160×160 RGB)** | **99.14%** | **99.33%** | **99.17%** | **99.25%** | **`435 / 4 / 5 / 597`** |

### Locked 3-Way QC Routing Policy (`pass_threshold = 0.50`, `hold_threshold = 0.76`)
- **Pass Candidate** (`p_def < 0.50`): `440` parts (`435` OK, `5` Defective; **`0.83%`** defect escape rate, target `<= 5%`)
- **Manual Review** (`0.50 <= p_def < 0.76`): `20` parts (`3` OK, `17` Defective)
- **Hold** (`p_def >= 0.76`): `581` parts (`580` Defective, `1` OK; **`99.83%`** hold precision, target `>= 98%`)
- **Modeled Operator Workload Reduction:** **`42.27%`** (`601` manual/hold checks vs. `1,041` total parts)

### Stage 1 Input Checker (`tau = 0.0049`, `1,058` Test Images)
- **Supported Impellers Accepted:** **`1,041 / 1,041 (100.00%)`** (`0` false blocks across OK and Defective impellers)
- **Unsupported Objects Rejected:** **`15 / 17 (88.24%)`** (`2` false accepts: 1 bearing and 1 side-view compressor impeller)
- **CPU Inference Latency (`@tf.function` + one-time lazy warmup):** ~`60–85 ms` total two-stage inference per image (`~30–50 ms` Stage 1, `~33 ms` Stage 2).

---

## Smart Factory Features
1. **Single Inspection + Live Camera:** Drag-and-drop `JPG`/`PNG` upload, inline quick test presets (`Pass` | `Review` | `Hold` | `Unsupported`), `Live Camera` snapshot capture (`st.camera_input`), and blind held-out selector with `Load Random Part`.
2. **Conveyor Batch Simulation:** Stream uploaded multi-file batches or `N = 5` / `10` held-out conveyor samples sequentially with live progress, updating KPI telemetry and the audit log in real time.
3. **Grad-CAM Defect Heatmap (`src/gradcam.py`):** On-demand spatial gradient overlay from `mobilenetv2_1.00_160/out_relu` cached per inspected photo.
4. **Human-in-the-Loop (HITL) Disposition:** Record `Confirmed Pass`, `Confirmed Hold`, `Override to Pass`, or `Scrap / Reject` plus operator notes directly onto the active audit log row, CSV export, and n8n event payload.
5. **1-Page Printable QC Inspection Ticket (`src/report_export.py`):** Export a standalone HTML5 inspection report (`@media print` ready) embedding scores, thresholds, original photo, Grad-CAM overlay, Gemini explanation, and HITL disposition.
6. **Model & System Benchmark Mode (`src/benchmark.py`):** Disk-backed dashboard displaying model comparisons, confusion matrices, QC routing SLAs, Stage 1 OOD metrics, and dataset audit details.
7. **n8n Smart Factory Automation (`src/n8n_client.py`, `integrations/n8n/impeller_qc_workflow.json`):** SSRF-validated outbound webhook connector (`Hold Only`, `Hold + Manual Review`, `All Inspections`), `Simulated Dispatch (Dry-Run)` JSON preview, and 1-click importable n8n workflow blueprint.

---

## Repository Structure

```text
impeller-qc-review/
├── app.py                         # Streamlit Smart Factory HMI entrypoint
├── requirements.txt               # Pinned Streamlit Cloud CPU dependencies
├── runtime.txt                    # Python 3.11.9 runtime pin
├── .streamlit/config.toml         # Dark Industrial Glassmorphism + Teal base theme
├── assets/                        # Fixed dark CAD background canvas
├── src/
│   ├── pipeline.py                # Two-stage @tf.function inference engine & latency telemetry
│   ├── catalog.py                 # Blind held-out test catalog & byte-exact ZIP/manifest loaders
│   ├── benchmark.py               # Disk-backed benchmark & audit JSON loader
│   ├── gradcam.py                 # Lightweight MobileNetV2 out_relu Grad-CAM overlay generator
│   ├── gemini_client.py           # Header-authenticated Gemini explainer + HTML escaping + fallback
│   ├── n8n_client.py              # SSRF-safe n8n webhook dispatcher & event payload builder
│   ├── report_export.py           # Self-contained printable HTML QC Inspection Ticket builder
│   ├── theme.py                   # Dark Industrial Glassmorphism CSS & viewport canvas
│   └── ui_components.py           # Telemetry strip, stepper, gauge, benchmark, audit log, footer
├── integrations/n8n/
│   └── impeller_qc_workflow.json  # Ready-to-import n8n Switch router blueprint
├── tests/
│   ├── test_phase1_backend.py     # Unit suite (telemetry, parity, Grad-CAM, Gemini, n8n, ticket, benchmark)
│   ├── test_streamlit_app.py      # App integration & held-out bundle verification
│   └── test_redesign_pipeline.py  # Full desktop (1280x860) & mobile (390x844) Playwright E2E suite
├── notebooks/                     # Google Colab training & test evaluation notebooks
├── scripts/                       # Offline data audit, baseline, policy selection & packaging scripts
├── docs/                          # Engineering handoff documentation
├── outputs/                       # Frozen .keras models, policy JSONs, split manifests & benchmark JSONs
├── data/held_out_test/            # Byte-exact held-out test ZIP bundles (1,041 casting + 17 unsupported)
└── sample_assets/                 # 4 preset quick-test images + ATTRIBUTION.md
```

---

## Local Setup & Running

Windows PowerShell (Python 3.11+):

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run app.py
```

Open **`http://localhost:8501`** in your browser.

### Streamlit Community Cloud Secrets
Configure under **App Settings → Secrets** (never commit `.streamlit/secrets.toml`):

```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODEL = "gemini-3.1-flash-lite"
# Optional:
# N8N_WEBHOOK_URL = "https://your-n8n-host/webhook/impeller-qc"
# N8N_WEBHOOK_SECRET = "your-shared-secret"
```

### Verification Commands

```powershell
.\.venv\Scripts\python.exe tests\test_phase1_backend.py
.\.venv\Scripts\python.exe tests\test_streamlit_app.py
.\.venv\Scripts\python.exe tests\test_redesign_pipeline.py
```

---

## Known Limitations
- **Single Acquisition Domain:** The casting training/validation/test images originate from a single Kaggle fixture setup; unseen shop-floor lighting, backgrounds, or camera distances should be validated before production deployment.
- **Unverified Physical Part IDs:** The source casting archive does not provide physical part IDs; leakage across splits is mitigated via exact pixel deduplication (`64` duplicates removed) and perceptual-hash clustering (`pHash` Hamming distance `<= 2`, `5,292` groups).
- **Small Unsupported Test Cohort:** Stage 1 negative evaluation uses `17` strictly held-out Wikimedia Commons images (`15/17` rejected; `2` false accepts on a bearing and a misoriented impeller).

---

## Dataset Attribution
- **Casting Product Dataset:** *Real-Life Industrial Dataset of Casting Product* by **Ravirajsinh Dabhi** ([Kaggle](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)), licensed under **CC BY-NC-ND 4.0**.
- **Unsupported Negative Dataset:** Curated from **Wikimedia Commons** contributors under individual Creative Commons / Public Domain licenses (per-image credits included in `data/held_out_test/unsupported_held_out_test.zip` and [sample_assets/ATTRIBUTION.md](sample_assets/ATTRIBUTION.md)).

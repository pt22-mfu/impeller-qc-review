# Developer Handoff — Defect Detection System for Pump Impellers (`impeller-qc-review`)

> **Purpose:** This document gives an engineering/AI agent complete context on the current architecture, codebase, datasets, locked ML models/thresholds, verification suite, known tech debt, and upgrade tracks for `impeller-qc-review`.

---

## 1. Project Overview & Current Status

- **Project Name:** Defect Detection System for Pump Impellers (`impeller-qc-review`)
- **Repository:** `https://github.com/pt22-mfu/impeller-qc-review.git` (branch `main`, current `HEAD`: `9c8ebef`)
- **Summary:** An interactive Streamlit web application implementing a **two-stage visual quality control (QC) pipeline** for top-view cast pump impellers, paired with an **on-demand Gemini plain-English explanation layer** and a **blind held-out test explorer** covering all `1,041` casting test images and `17` unsupported test images.
- **Deployment Target:** **Streamlit Community Cloud** (`app.py` entrypoint, `runtime.txt` = `python-3.11.9`).
  - `requirements.txt`: `streamlit>=1.35.0`, `tensorflow-cpu>=2.17.0,<=2.21.0`, `numpy>=1.26.0,<3.0.0`, `Pillow>=10.0.0`, `scikit-learn>=1.4.0`, `scipy>=1.11.0`.
  - Local `.venv` observed in this workspace: Python `3.13.2` with `tensorflow 2.21.0`, `keras 3.15.1`, `streamlit 1.67.0`, `playwright 1.64.1`, `scikit-learn 1.8.0`, `numpy 2.3.5`, `pillow 13.0.0`, `scipy 1.17.0`.
- **Recent Git Evolution:**
  1. `9e9de25` — Initial two-stage pipeline, Gemini fallback, and Render HTTP server readiness.
  2. `28b615d` — Migrated deployment target from Render HTTP server to Streamlit Community Cloud (`app.py`).
  3. `1f836cf` — Compact UI polish and downloadable demo test pack.
  4. `9c8ebef` *(current HEAD)* — 1:2 layout redesign, strict 3-step gated workflow, and blind held-out testing (`1,041` casting + `17` unsupported).

---

## 2. System Architecture & Strict 3-Step Workflow

The UI and pipeline enforce **strict stage separation**: selecting or uploading an image runs **only Stage 1**; Stage 2 runs **only** when the user clicks **"Check for defects"**; Stage 3 runs **only** when the user clicks **"Explain this result with Gemini"**.

```mermaid
flowchart TD
    A["Photo Input: Upload / Blind Held-Out Catalog / Quick Examples"] --> B["set_active_photo() — resets Step 2, Step 3, label_revealed"]
    B --> C["Step 1: pipeline.check_eligibility() (input_checker_mobilenetv2.keras)"]
    C -->|"p_supp < 0.0049"| D["BLOCKED: Unsupported Image\n('Please upload a clear top-view photo of a pump impeller.')"]
    C -->|"p_supp >= 0.0049"| E["ACCEPTED: 'This photo can be checked for defects.'"]
    E --> F["User clicks 'Check for defects'"]
    F --> G["Step 2: pipeline.check_defects() (defect_mobilenetv2.keras)"]
    G -->|"p_def < 0.50"| H["Pass Candidate"]
    G -->|"0.50 <= p_def < 0.76"| I["Manual Review"]
    G -->|"p_def >= 0.76"| J["Hold"]
    H & I & J --> K["User clicks 'Explain this result with Gemini'"]
    K --> L["Step 3: generate_gemini_qa_summary()"]
    L --> M["Primary: gemini-3.5-flash-lite -> Fallback: gemini-3.1-flash-lite -> Local summary"]
```

### Runtime Invariants
1. **Lazy Stage-2 Loading:** `ImpellerQCPipeline` keeps `_defect_model = None` until `check_defects()` is explicitly invoked. `check_eligibility()` never loads or executes the defect classifier.
2. **Widget & State Isolation:** `set_active_photo()` clears `defect_result`, `gemini_result`, and `label_revealed`, and increments competing widget keys (`uploader_key`, `casting_select_key`, `unsupp_select_key`) so stale Streamlit widgets cannot re-trigger on rerun. Unrelated reruns preserve Step 2 and Step 3 results for the active photo.
3. **Blind Held-Out Testing:** Held-out selector labels use deterministic SHA-256 order (`Casting Test #0001 [id:<8-char-sha>]`, `Unsupported Test #01 [id:<8-char-sha>]`) and hide ground truth until `testing_complete` is true and the user clicks **"Reveal actual ground-truth label"**.
4. **LLM Non-Override Guardrail:** Gemini receives only structured numeric scores, thresholds, and the prescribed verdict/action (`build_gemini_prompt()`). It never sees image pixels and cannot alter the routing decision or invent physical defect claims.

---

## 3. Repository File Map

### Production Runtime & Configuration
| Path | Role | Notes |
|---|---|---|
| `app.py` | Streamlit web application (1,323 lines) | 1:2 desktop UI, blind held-out catalog, 3-step gated workflow, Gemini + local fallback |
| `pipeline.py` | Two-stage inference engine (265 lines) | `ImpellerQCPipeline`: `check_eligibility()`, `check_defects()`, `inspect()` |
| `.streamlit/config.toml` | Streamlit theme & server config | `#ffffff` bg, `#f1f5f9` secondary bg, `#0d9488` primary, `#000000` text, XSRF enabled |
| `.streamlit/secrets.toml` | Local Gemini secrets (git-ignored) | Holds `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL` |
| `requirements.txt` | Python dependencies | Pinned for Streamlit Community Cloud (`tensorflow-cpu`, `streamlit`, `numpy`, `Pillow`, `scikit-learn`, `scipy`) |
| `runtime.txt` | Python runtime pin | `python-3.11.9` |

### Tracked Model, Policy & Data Artifacts (~33 MB in Git)
| Path | Size | Purpose |
|---|---|---|
| `outputs/input_checker/input_checker_mobilenetv2.keras` | 9.2 MB | Stage 1 gatekeeper model (frozen MobileNetV2 + embedded preprocessing) |
| `outputs/input_checker/input_checker_policy.json` | 2.2 KB | Locked gatekeeper threshold (`tau = 0.0049`) & validation confusion matrix |
| `outputs/mobilenetv2/defect_mobilenetv2.keras` | 9.2 MB | Stage 2 defect classifier (frozen MobileNetV2 + embedded preprocessing) |
| `outputs/mobilenetv2/qc_policy.json` | 4.1 KB | Locked 3-way QC routing policy (`pass_threshold = 0.50`, `hold_threshold = 0.76`) |
| `outputs/baseline/model.joblib` | 34 KB | Stage 2 baseline `Pipeline(StandardScaler, LogisticRegression)` |
| `outputs/test_benchmark.json` | 2.2 KB | Held-out test benchmark comparing baseline vs. MobileNetV2 + locked QC routing |
| `outputs/data/split_manifest.csv` | 1.75 MB | Full 7,284-row casting dataset manifest (hashes, pHash, `group_id`, `split`) |
| `outputs/data/unsupported_manifest.csv` | 35.7 KB | Full 90-row unsupported dataset manifest with Wikimedia licenses & `group_id` |
| `outputs/data/audit.json` | 0.6 KB | Dataset deduplication & split counts summary |
| `data/held_out_test/casting_held_out_test.zip` | 9.88 MB | Byte-exact 1,041 casting test images + `casting_test_ground_truth.csv` + `ATTRIBUTION.md` |
| `data/held_out_test/unsupported_held_out_test.zip` | 3.29 MB | Byte-exact 17 unsupported test images + `unsupported_test_ground_truth.csv` + `ATTRIBUTION.md` |
| `sample_assets/` | ~363 KB | 4 preset quick-example images (`sample_pass.jpeg`, `sample_review.jpeg`, `sample_hold.jpeg`, `sample_unsupported.jpg`) + `ATTRIBUTION.md` |

### Local-Only Git-Ignored Raw Archives
- `casting_data.zip` (69.4 MB) — Full Kaggle casting product archive (excluded via `.gitignore`).
- `unsupported_data.zip` (18.1 MB) & `unsupported_data/` — Full curated Wikimedia Commons negative class files (excluded via `.gitignore`).

### Data Prep, Training & Evaluation Scripts / Notebooks
- **Stage 1–5 (Casting):** `prepare_data.py`, `train_baseline.py`, `run_baseline_test.py`, `build_colab_notebook.py` / `train_mobilenetv2.ipynb`, `select_qc_policy.py`, `build_colab_test_notebook.py` / `evaluate_mobilenetv2_test.ipynb`, `compare_test_models.py`.
- **Stage 6A–6C (Input Checker):** `curate_wikimedia_dataset.py`, `prepare_unsupported_manifest.py`, `rebuild_manifest.py`, `build_colab_input_checker_notebook.py` / `train_input_checker.ipynb`, `select_input_checker_threshold.py`, `verify_stage6b_integrity.py`, `build_colab_test_checker_notebook.py` / `evaluate_input_checker_test.ipynb`, `run_input_checker_test.py`.
- **Held-Out Packaging:** `prepare_held_out_bundles.py`.

### Test & Verification Scripts (Active vs. Legacy/Stale)
| File | Status | Scope |
|---|---|---|
| `test_streamlit_app.py` | **Active** | Unit tests for Gemini config, 4 quick examples via staged pipeline, live/mocked Gemini fallback, held-out ZIP & SHA-256 integrity |
| `test_redesign_pipeline.py` | **Active** | Unit checks for strict stage separation + live Playwright E2E browser checks (desktop `1280x800` & mobile `390x844`) |
| `test_demo_client.py` | **Legacy / Stale** | Targets defunct pre-Streamlit HTTP server on port `8085` (`/api/health`) |
| `verify_polished_demo.py` | **Legacy / Stale** | Targets defunct pre-Streamlit HTTP server on port `8086` and old UI labels |
| `smoke_test_demo.py` | **Legacy / Local-Only** | Reads directly from git-ignored `casting_data.zip` and `unsupported_data/` on disk |
| `test_gemini_config_and_fallback.py` | **Legacy / Stale** | Passes flat dict keys (`defective_probability` at root) rather than `pipeline.py`'s nested `defect_detector` schema |

---

## 4. Datasets, ML Models, Policies & Locked Benchmarks

### Datasets
1. **Casting Impellers (`casting_data.zip`, `outputs/data/split_manifest.csv`):**
   - Source: Kaggle *Real-Life Industrial Dataset of Casting Product* (Raviraj Joshi, **CC BY-NC-ND 4.0**).
   - Audit (`outputs/data/audit.json`, seed `1501418`): `7,348` readable images → `64` exact pixel duplicates removed → `7,284` retained across `5,292` perceptual-hash groups (max Hamming distance `2`; largest group `44`).
   - Splits:
     - **Train:** `5,199` (`3,006` `def_front`, `2,193` `ok_front`)
     - **Validation:** `1,044` (`603` `def_front`, `441` `ok_front`)
     - **Test (held out):** `1,041` (`602` `def_front`, `439` `ok_front`)
   - *Limitation:* Physical-part independence is unverified because the source archive provides no physical part IDs.

2. **Unsupported Negative Class (`unsupported_data/`, `outputs/data/unsupported_manifest.csv`):**
   - Source: Wikimedia Commons (`90` images across `79` `group_id` clusters, 0 cross-split leakage).
   - Categories: `bearing` (20), `pump_housing` (16), `round_metal_component` (20), `misoriented_impeller` (10), `unrelated_industrial` (12), `unrelated_general` (12).
   - Splits: **Train** `60` (`66.7%`), **Validation** `13` (`14.4%`), **Test** `17` (`18.9%`).

### Model Architectures
Both `.keras` models share the same Keras graph pattern (`build_colab_notebook.py`, `build_colab_input_checker_notebook.py`):
- **Embedded Preprocessing:** `layers.Resizing(160, 160, interpolation="bilinear")` → `layers.Rescaling(scale=1.0/127.5, offset=-1.0)`
- **Backbone:** ImageNet-pretrained `keras.applications.MobileNetV2` (`trainable=False`)
- **Head:** `GlobalAveragePooling2D` → `Dropout(0.2, seed=1501418)` → `Dense(1, activation="sigmoid")`
- **Training:** `Adam(learning_rate=1e-3)`, `BinaryCrossentropy()`, up to `8` epochs with `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`.
- **Input Checker Specifics:** Trained on `5,199` supported + `60` unsupported images (`5,259` total) with balanced class weights ($w_0 = 43.825$, $w_1 = 0.506$).

### Locked Benchmarks & Policies
- **Stage 2 / 3 / 5 Classification @ `0.50` cutoff (`outputs/test_benchmark.json`, `1,041` held-out casting test images):**
  - Baseline (`StandardScaler` + `LogisticRegression` on 32×32 grayscale): Accuracy `83.77%`, Precision `83.57%`, Recall `89.53%`, F1 `86.45%` (`TN=333, FP=106, FN=63, TP=539`).
  - MobileNetV2 Transfer Learning: Accuracy `99.14%`, Precision `99.33%`, Recall `99.17%`, F1 `99.25%` (`TN=435, FP=4, FN=5, TP=597`).
- **Stage 4 / 5 Locked 3-Way QC Policy (`outputs/mobilenetv2/qc_policy.json`, `pass_threshold = 0.50`, `hold_threshold = 0.76`):**
  - **Pass Candidate** (`p_def < 0.50`): `440` test parts (`435` OK, `5` Defective; `0.83%` defect escape rate vs. `<= 5%` constraint).
  - **Manual Review** (`0.50 <= p_def < 0.76`): `20` test parts (`3` OK, `17` Defective).
  - **Hold** (`p_def >= 0.76`): `581` test parts (`580` Defective, `1` OK; `99.83%` hold precision vs. `>= 98%` constraint).
  - **Operator Workload:** `601` inspections (`20` reviews + `581` hold confirmations) vs. `1,041` total (`42.27%` workload reduction).
- **Stage 6B / 6C Input Checker (`outputs/input_checker/input_checker_policy.json` & `test_metrics.json`, `tau = 0.0049`):**
  - Validation (`1,057` images): `100%` supported acceptance (`1,044/1,044`), `100%` unsupported rejection (`13/13`).
  - Held-Out Test (`1,058` images): Accuracy `99.81%` (`1,056/1,058`), `0/1,041` supported wrongly blocked (`0.00%`), `15/17` unsupported rejected (`88.24%`).
  - **Known Test False Accepts (`2/17`):**
    1. `bearing_011_spinbal_jpg.jpg` ($p = 0.1583$)
    2. `misoriented_impeller_001_24_blade_compressor_impeller_nara.jpg` ($p = 0.0051$)

---

## 5. Key Code Interfaces & Configuration (`pipeline.py` & `app.py`)

### `pipeline.py` (`ImpellerQCPipeline`)
- **Threshold Loading:** Reads `threshold` (`0.0049`) from `outputs/input_checker/input_checker_policy.json` and `pass_threshold` (`0.50`), `hold_threshold` (`0.76`) from `outputs/mobilenetv2/qc_policy.json`.
- **Methods:**
  - `check_eligibility(image_data, filename=None)` → returns `{"accepted": bool, "status": "ACCEPTED"|"BLOCKED", "supported_probability": float, "unsupported_probability": float, "threshold": float, "decision": str, "message": str, ...}` and increments `checker_call_count`.
  - `check_defects(image_data, filename=None, gatekeeper_result=None)` → runs `defect_mobilenetv2.keras`, returns `{"status": "ACCEPTED", "gatekeeper": ..., "defect_detector": {"ran": True, "defective_probability": float, "ok_probability": float, "pass_threshold": float, "hold_threshold": float, "action": str, "decision": str}, "final_action": "PASS"|"MANUAL_REVIEW"|"HOLD", "action_label": str, "next_action": str, "ui_color": str, "message": str}`, and increments `defect_call_count`.
  - `inspect(image_data, filename=None)` → convenience wrapper running Stage 1 and conditionally Stage 2.

### `app.py` Key Functions & Session State
- **Catalog & Assets:** `load_pipeline()`, `load_test_catalog()`, `read_test_image_bytes(entry)`, `get_ground_truth_csv_bytes(kind)`.
- **State Management:** `STATE_DEFAULTS` (`active_photo_id`, `active_bytes`, `active_caption`, `active_internal_name`, `active_source_kind`, `active_dataset_entry`, `eligibility_result`, `defect_result`, `gemini_result`, `label_revealed`, `uploader_key`, `casting_select_key`, `unsupp_select_key`, `gemini_call_count`), `set_active_photo(...)`, `clear_active_photo()`.
- **Gemini Configuration & Error Handling:**
  - `get_gemini_config()` checks `os.environ` (`GEMINI_API_KEY`, `GEMINI_MODEL` / `GEMINI_PRIMARY_MODEL`, `GEMINI_FALLBACK_MODEL`) first, then `st.secrets`, then `.streamlit/secrets.toml` via `tomllib` (supports top-level keys or `[gemini]` table).
  - Defaults: `primary_model = "gemini-3.5-flash-lite"`, `fallback_model = "gemini-3.1-flash-lite"`.
  - `_call_gemini_api()` uses `urllib.request` against `https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}` (`temperature=0.2`, `maxOutputTokens=350`, `timeout=20`), raising `ModelUnavailableError` (`404` or `400 not found/not supported`), `QuotaLimitError` (`429`), or `TemporaryServiceError` (`500/502/503/504`, `URLError`, `TimeoutError`).
  - `generate_gemini_qa_summary()` executes `primary_model` → `fallback_model` → deterministic `generate_local_summary()` (`label = "Local summary"`).

### UI Theme & Layout Specification
- Desktop `1:2` column ratio (`st.columns([1, 2], gap="large")`); stacks on mobile (`@media (max-width: 768px)`).
- Strict visual palette (`CUSTOM_CSS` + `.streamlit/config.toml`): `#ffffff` page background, `#f1f5f9` light-grey panels, `#0d9488` teal accents, `#b2f5ea` / `#e6fffa` button fills, `#000000` pure black text, `Arial` font (`34px` H1 title, `22px` H2 section headings, `16px` body/buttons).

---

## 6. Local Setup, Running & Verification Commands

All commands below assume Windows PowerShell from the repository root (`c:\Users\VivoBook\Desktop\impeller-qc-review`).

```powershell
# 1. Create virtual environment and install dependencies (Python 3.11+ recommended)
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Launch the Streamlit application (opens on http://localhost:8501)
.\.venv\Scripts\streamlit.exe run app.py

# 3. Run unit tests (pipeline staging, Gemini fallback, held-out ZIPs/manifests)
.\.venv\Scripts\python.exe test_streamlit_app.py

# 4. Run full unit + Playwright desktop/mobile E2E browser suite (requires playwright + Chromium)
.\.venv\Scripts\python.exe test_redesign_pipeline.py

# 5. Rebuild held-out ZIP bundles (only if manifests change and raw archives are present)
.\.venv\Scripts\python.exe prepare_held_out_bundles.py
```

### Streamlit Community Cloud Deployment Settings
- **Repository:** `pt22-mfu/impeller-qc-review`, **Branch:** `main`, **Main file path:** `app.py`, **Python:** `3.11` or `3.12`.
- **Secrets template** (App Settings → Secrets; never commit real keys):
  ```toml
  GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
  GEMINI_MODEL = "gemini-3.5-flash-lite"
  GEMINI_FALLBACK_MODEL = "gemini-3.1-flash-lite"
  ```

---

## 7. Known Quirks, Tech Debt & Pitfalls (Read Before Upgrading)

1. **Precomputed CSV Fallback Keyed by Basename (`pipeline.py`):** `_load_known_scores()` indexes `validation_scores.csv`, `mobilenetv2_test_scores.csv`, `input_checker_val_scores.csv`, and `input_checker_test_scores.csv` by `Path(image_path).name`. It is only used if TensorFlow cannot be imported; unindexed uploads raise `RuntimeError` without TensorFlow.
2. **Duplicate Resize Step (`pipeline.py` vs. `.keras`):** `check_eligibility()` and `check_defects()` resize input images in PIL to `(160, 160)` `uint8` before calling `model.predict()`, even though both `.keras` models embed `layers.Resizing(160, 160)`. If you upgrade model resolution (e.g., `224x224`), you must update both the model graph and `pipeline.py`.
3. **Strict Test Assertions on UI Copy & DOM:** `test_streamlit_app.py` and `test_redesign_pipeline.py` assert exact copy strings (`"This photo can be checked for defects."`, `"Please upload a clear top-view photo of a pump impeller."`, `"Pass candidate. Follow your normal release procedure."`), Arial/black styling, `1:2` layout, and lazy model loading. Update tests intentionally whenever modifying UX copy or layout.
4. **Legacy / Broken Test Scripts:** `test_demo_client.py`, `verify_polished_demo.py`, `smoke_test_demo.py`, and `test_gemini_config_and_fallback.py` belong to earlier iterations and will fail against the current `app.py`/`pipeline.py` interfaces or require git-ignored raw archives.
5. **Gemini Client Hardening Gaps (`app.py`):**
   - The API key is passed as a URL query parameter (`?key={api_key}`) instead of an `x-goog-api-key` HTTP header.
   - `g_res['summary']` is interpolated into `st.markdown(..., unsafe_allow_html=True)` without `html.escape()`.
   - Verify whether `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite` are valid/active model IDs for your target Gemini API tier before deploying upgrades.
6. **Minor Responsive CSS Mismatch (`app.py`):** `.scores-row` uses `display: grid`, while `@media (max-width: 768px)` sets `flex-direction: column;` (which has no effect on a CSS grid; `grid-template-columns: 1fr` should be used if single-column stacking is desired).
7. **ML Generalization & Imbalance Risks:**
   - Stage 1 was trained on only `60` unsupported images (`5,199:60` class ratio), yielding an extreme threshold (`tau = 0.0049`) and `2/17` test false accepts on visually similar bearings and non-top-view impellers.
   - Stage 2 uses a completely frozen `MobileNetV2` backbone at `160x160` on single-fixture Kaggle lighting/background; real shop-floor or smartphone photos face high domain-shift risk.
8. **Licensing & Binary Git Tracking:**
   - Kaggle casting images carry **CC BY-NC-ND 4.0** (non-commercial, no derivatives) — flag this before commercializing or redistributing modified image derivatives.
   - ~33 MB of `.keras` and `.zip` binaries are tracked directly in Git (not Git LFS).

---

## 8. Suggested Upgrade Tracks (Discussion Starter)

- **Track A — Model Accuracy & Robustness:**
  - Expand the Stage 1 unsupported dataset with harder shop-floor negatives (bearings, side-angle impellers, blurry/occluded photos) or replace/augment the binary classifier with frozen visual embeddings (e.g., DINOv2/CLIP) + out-of-distribution (OOD) distance scoring.
  - Fine-tune top layers of `MobileNetV2` (or upgrade to `ConvNeXt-Tiny` / `EfficientNetV2`) at `224x224` or `300x300` with photometric/geometric augmentation and probability calibration (temperature scaling) before re-tuning `pass_threshold` / `hold_threshold` on validation data.
- **Track B — Visual Explainability (XAI):**
  - Generate **Grad-CAM** defect localization heatmaps overlayed on the inspected impeller in Step 2 (especially helpful for `Manual Review` and `Hold` operators) while keeping numeric routing unchanged.
- **Track C — Inference Performance & Cloud Footprint:**
  - Export `.keras` models to **ONNX Runtime** or **LiteRT / TFLite** to dramatically reduce Streamlit Community Cloud RAM usage and cold-start load time, dropping the heavy `tensorflow-cpu` dependency.
- **Track D — Codebase Refactor & Engineering Hygiene:**
  - Split `app.py` (1,323 lines) into clean modules (e.g., `src/pipeline.py`, `src/gemini_client.py`, `src/catalog.py`, `src/ui/`).
  - Harden Gemini calls (`x-goog-api-key` header, `html.escape()` on rendered summaries), standardize on `pytest`, archive or fix the 4 legacy test scripts, and add GitHub Actions CI.
- **Track E — Product & Workflow Capabilities:**
  - Batch photo upload with downloadable CSV/PDF inspection reports.
  - Persistent inspection audit trail (SQLite/Postgres) + human-in-the-loop label feedback capture for `Manual Review` / `Hold` parts.
  - Optional FastAPI inference endpoint alongside the Streamlit UI for MES/factory camera integration.

---

## 9. Non-Negotiable Guardrails for Any Upgrade

1. **Strict Held-Out Test Isolation:** Never train, fine-tune, or select thresholds using `split == "test"` rows in `outputs/data/split_manifest.csv` (`1,041` rows) or `outputs/data/unsupported_manifest.csv` (`17` rows). Always preserve `group_id` isolation across splits.
2. **Stage Separation & Non-Override:** Keep Stage 1 eligibility gating isolated from Stage 2 defect scoring, and never allow LLM/VLM explanations to alter or override calibrated numeric QC routing decisions.
3. **Secrets & Data Hygiene:** Never commit `.streamlit/secrets.toml`, API keys, or raw `casting_data.zip` / `unsupported_data.zip` archives to Git.
4. **License Attribution:** Preserve dataset attribution (`CC BY-NC-ND 4.0` for Kaggle casting images; per-image Creative Commons / Public Domain attributions for Wikimedia Commons unsupported images).

# Backend — Steganographic Prompt Injection Detection Gateway

FastAPI service implementing the pipeline described in [`PRD.md`](../PRD.md):
upload an image, run five detectors in parallel, get back one risk score and
an allow/flag/block decision.

## Setup

```bash
cd backend
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Optional, to enable the OCR/prompt-injection detector (Module 2a): install
[Tesseract OCR](https://github.com/tesseract-ocr/tesseract) and make sure
`tesseract` is on PATH. Without it, that detector reports itself as
`skipped` and the rest of the pipeline still runs.

## Run

```bash
./.venv/Scripts/python.exe -m uvicorn app.main:app --reload --port 8000
```

- `POST /api/v1/analyses` — upload a PNG/JPEG (`multipart/form-data`, field `file`). Returns `202` with a job id.
- `GET /api/v1/analyses/{id}` — poll job status; once `completed`, `result.risk` has the score/decision and `result.modules` has each detector's findings.
- `GET /api/v1/analyses/{id}/report.json` — download the full report.
- `GET /health` — liveness check.

## Tests

```bash
./.venv/Scripts/python.exe -m pytest -v
```

## Training the CNN detector (Module 4)

The CNN detector (`app/detectors/cnn_stego.py`) reports itself as `skipped`
until a checkpoint exists at `models/stego_cnn.pt`. To train one:

```bash
# 1. Generate a clean/LSB/DCT-stego dataset from a folder of clean images
./.venv/Scripts/python.exe scripts/generate_dataset.py --clean-dir path/to/clean/images --out dataset/

# 2. Train
./.venv/Scripts/python.exe scripts/train_cnn.py --manifest dataset/manifest.json --out models/stego_cnn.pt
```

Once `models/stego_cnn.pt` exists, restart the server and the detector picks
it up automatically.

## Efficiency & robustness features

- **Parallel detector execution** (`app/orchestrator.py`): all detectors run
  concurrently in a thread pool instead of one after another.
- **Per-detector timeout**: each detector gets its own time budget
  (`APP_DETECTOR_TIMEOUT_SECONDS`, default 20s). A hung detector (e.g. a
  tesseract subprocess that never returns) fails just that module instead of
  stalling the whole job.
- **Result cache by content hash**: a byte-identical re-upload (same
  SHA-256) reuses the prior completed result instead of re-running every
  detector. Disable with `APP_ENABLE_RESULT_CACHE=0`.
- **Oversized-image rejection, not downscaling**: images over
  `APP_MAX_IMAGE_PIXELS` (default 64MP) are rejected outright. This was a
  deliberate choice over silently downscaling: LSB and DCT steganalysis need
  exact pixel values, and resizing destroys that signal -- a "successful"
  scan of a resized copy would be scoring a different image than the one a
  VLM would actually see.
- **Structured logging** (`app/logging_config.py`): job start/finish,
  timeouts, and cache hits are logged; set `APP_LOG_LEVEL=DEBUG` for more.

## Architecture

```
app/
  main.py            FastAPI app: upload -> job -> poll -> report
  orchestrator.py     runs all detectors for one job, builds AnalysisResult
  risk_engine.py       Module 5: weighted score -> SAFE/SUSPICIOUS/MALICIOUS
  patterns.py          shared prompt-injection regex library
  detectors/
    ocr_injection.py    Module 2a: OCR + injection-phrase matching
    metadata_detector.py Module 2b: EXIF/PNG-text-chunk scanning
    statistical_stego.py Module 3a: chi-square + RS analysis (LSB)
    dct_analysis.py       Module 3b: frequency-domain anomaly detection
    cnn_stego.py           Module 4: trained CNN classifier (optional)
scripts/
  generate_dataset.py   builds our own labeled dataset (PRD section 5)
  train_cnn.py          trains the Module 4 CNN on that dataset
```

Every detector implements the `Detector` protocol (`app/detectors/__init__.py`):
takes an `AnalysisContext`, returns a `ModuleResult` with a `score` in
`[0, 1]`. A detector that can't run (missing Tesseract, no trained CNN
checkpoint) returns `status="skipped"` instead of failing the job — the risk
engine renormalises its weight across whichever detectors did run.

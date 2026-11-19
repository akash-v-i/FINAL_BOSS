# PRD — Steganographic Prompt Injection Detection Gateway

## 1. Problem

Multimodal agents accept images/PDFs and hand them to a VLM. An image can look
normal to a human while carrying hidden instructions — via LSB/DCT
steganography, sub-legible text, metadata fields, or fake UI overlays — that a
VLM extracts and acts on. There is currently no security layer standing
between untrusted visual input and the VLM/agent.

## 2. Goal

Build a **security gateway** that sits between file upload and the VLM:
analyzes an image, runs multiple independent detectors, produces an
explainable risk score, and blocks or passes the content through — before any
VLM or agent ever sees it.

## 3. Scope (MVP)

**In scope:**
- Image input only (PNG/JPG/JPEG). **PDF ingestion is explicitly deferred** to
  a post-MVP phase.
- Full detection pipeline in one pass:
  1. OCR + visual heuristics (hidden/sub-legible/overlay text) — Module 2
  2. Metadata/EXIF inspection — Module 2 cont.
  3. Statistical steganalysis: chi-square, RS/SPA-style LSB analysis — Module 3
  4. DCT coefficient analysis — Module 3
  5. CNN steganalysis classifier (clean vs. stego) — Module 4
  6. Text prompt-injection classifier on OCR output — Section 11
  7. Unified weighted risk score + SAFE/SUSPICIOUS/MALICIOUS decision — Module 5
- A demo VLM integration showing before/after (attack succeeds unguarded vs.
  blocked/sanitized with the gateway in front).
- Our own generated dataset (see §5) and an evaluation report (accuracy,
  precision/recall, false-positive rate, robustness to JPEG/resize/noise).

**Out of scope for MVP (explicitly deferred):**
- PDF → page-image extraction pipeline.
- Provenance ledger / multi-turn agent trust propagation (Section 13) — noted
  as a stretch goal, not required for the working prototype.
- Neural/adversarial steganography embedding+detection (only LSB + DCT for MVP).
- Output validator / full agentic loop after the VLM.

## 4. Architecture & Source Base

We are **not** building from a blank file. Three MIT-licensed repos are cloned
into `vendor/` as reference/source material, not run as-is:

| Repo (in `vendor/`) | Role |
|---|---|
| `base` (AyanaOjha/AI-DeepFake-Detector) | **Skeleton.** FastAPI backend, dual-stream (spatial CNN + frequency-domain) analysis structure, ELA/LSB/metadata modules, unified confidence-scored report generation. We fork this structure and retarget its classification head from "deepfake" to "steganographic prompt injection." |
| `framewall` (munzzyy/framewall) | **Module 2 source.** OCR-based + heuristic detection of visually-embedded prompt injection (low-contrast text, sub-legible text, fake overlay boxes, metadata scanning, high-frequency camouflage). Port/adapt its six checks directly. |
| `aletheia` (daniellerch/aletheia) | **Module 3 source.** Real chi-square, RS/SPA-style statistical steganalysis and ML-based detectors for LSB/F5/Steghide. Port the statistical algorithms; treat its deep models as reference, not a dependency. |

Target pipeline:

```
Image ──► Input Processor ──► [OCR/Injection | Metadata | Statistical LSB |
           DCT | CNN] (parallel) ──► Risk Engine ──► SAFE→VLM / BLOCK
```

## 5. Dataset Plan

Generate our own labeled dataset rather than adopting an existing one
(needed regardless, for a defensible evaluation section in the report):

1. Collect ~1000 clean images (documents, screenshots, photos, invoices) —
   public sources (e.g. a COCO subset) plus a handful of our own.
2. Generate stego versions of each using LSB and DCT embedding (via
   `aletheia` and/or `st3gg` encoders referenced during earlier research),
   each carrying a short synthetic test instruction — never a real
   credential-exfiltration payload.
3. Generate a separate OCR-injection subset: images with visible/sub-legible
   injected instruction text (via `framewall`'s test fixtures as a starting
   point).
4. Label: `clean=0`, `stego=1`, `prompt_injection=1`. Keep a held-out clean
   set (~200 images) exclusively for false-positive-rate measurement.

## 6. Tech Stack

- Python 3.11, FastAPI (from `base`)
- OpenCV, Pillow, NumPy, SciPy — image/statistical processing
- Tesseract (via `framewall`'s approach) — OCR
- PyTorch — CNN steganalysis classifier
- scikit-learn — TF-IDF/logistic-regression baseline for the text
  prompt-injection classifier (Section 11)
- Streamlit or the existing `base` frontend (React) for the demo UI — **TBD,
  pick when we scaffold the frontend**

## 7. Milestones

1. Restructure `base` skeleton → rename/retarget routes and models for this
   project; strip deepfake-specific code.
2. Port `framewall` checks into Module 2.
3. Port `aletheia` statistical detectors into Module 3.
4. Build dataset generation script (§5) and train the CNN classifier (Module 4).
5. Build the risk engine (Module 5) combining all signals with the weighted
   formula from the original brief.
6. Wire a demo VLM call (open or hosted) to show attack vs. defended paths.
7. Run the evaluation experiments (accuracy/F1, false-positive rate,
   robustness to compression/resize) and write them up.

## 8. Backend Status (Milestones 1-5 complete)

The backend described in §3-6 is implemented and tested (`backend/`, 14
passing tests + manual smoke tests). Two real issues were caught during
implementation and are worth recording:

1. **DCT module false positives.** The first version of Module 3b ran a
   pairs-of-values chi-square test directly on raw, rounded DCT floats. That
   test is only statistically valid on already-quantized integer data with
   few discrete levels, so it flagged clean images as ~90%+ suspicious. Fixed
   by quantizing our recomputed block-DCT coefficients against the image's
   real JPEG quantization table (via Pillow, no compiled dependency needed)
   before testing, plus using the median rather than max across coefficient
   positions. A documented residual limitation: this classical technique has
   lower sensitivity for coefficients whose natural distribution is already
   near-symmetric around zero -- it's one signal among five, and Module 4's
   trained CNN is expected to be the stronger DCT-domain detector once
   trained on our dataset.
2. **Risk-engine fail-open on skipped detectors.** Renormalising weights over
   only the completed detectors could dilute a *confirmed* literal
   prompt-injection match (e.g. metadata score = 1.0) below the SAFE
   threshold whenever OCR/CNN happened to be unavailable (e.g. Tesseract not
   installed) -- exactly the case the gateway exists to catch. Fixed with an
   explicit override: a high-confidence hit from a content-matching detector
   (`ocr_injection` or `metadata` scoring >= 0.75, meaning an actual phrase
   was matched, not a statistical inference) forces BLOCK regardless of the
   blended score.

Both are covered by regression tests (`tests/test_risk_engine.py`,
`tests/test_dct_analysis.py`).

**Still open before Module 4 is real:** the CNN detector and its
dataset/training scripts exist and run, but no model has actually been
trained yet (no representative clean-image source was available in this
session) -- it currently reports itself `skipped` at runtime. Training it is
next.

### Manual QA pass (against a real running server, not just pytest)

Ran a full sweep of real HTTP requests against `uvicorn` (health, list,
upload of clean/stego/metadata-injection/corrupt/empty/non-image/tiny
images, 404/409 handling, report.json, 5 concurrent uploads) on top of the 23
automated tests. Found and fixed two more real bugs this surfaced:

3. **RS/chi-square averaging diluted a near-certain hit.** A real
   100%-embedded LSB test image correctly hit chi-square at p=1.0 (maximum
   confidence) but the RS-analysis normalization constants (picked by
   estimate, never calibrated against an actual embedded image) scored only
   ~0.11 on the same image. Averaging the two (0.6/0.4) pulled a
   near-certain hit down to 0.64, which weight-renormalisation then diluted
   further to "safe" -- a steganography detector missing an actual
   steganographic image. Fixed by combining the two independent tests with
   `max()` instead of a weighted average (averaging two independent
   hypothesis tests isn't statistically justified anyway), and by adding a
   second risk-engine override: a near-certain (>=0.95) statistical hit
   forces BLOCK the same way a matched content phrase does, just at a much
   higher bar since it's probabilistic evidence rather than a literal match.
4. **No minimum-sample-size guard on the statistical detectors.** A 4x4 test
   image (16 pixels, 4 RS groups) produced RS divergence=1.5 -- structurally
   possible but pure sampling noise from too few groups -- and was reported
   as a confident 1.0 "malicious" score. Fixed: statistical_stego now
   reports itself `skipped` below 4096 px/channel (a 64x64 floor) rather
   than emit a misleadingly confident number from too few samples.

Now 27 automated tests, all passing, plus the manual sweep re-run clean
after both fixes.

## 9. Open Questions

- Which VLM to use for the demo integration (local/open vs. hosted API) —
  decide during Milestone 6.
- Frontend choice (Streamlit vs. keeping `base`'s React frontend) — decide
  during scaffolding.
- Whether the provenance ledger (Section 13) gets attempted as a stretch goal
  once the MVP is solid.

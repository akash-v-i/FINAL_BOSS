# Aegis: steganographic prompt-injection gateway

A security layer that checks images, PDFs, links and text **before** a vision-language model (VLM) or agent reads them, and checks the model's reply **after**. Final-year project, R.M.K. College of Engineering and Technology, Department of CSE (Cyber Security).

Backend: Python, FastAPI, PyTorch, scikit-learn, pdfium. Frontend: React 19, TypeScript, Tailwind, shadcn/ui. Sign-in: Clerk.

## What it does

```
 input                 detectors (run in parallel)               decision           after
 ─────                 ──────────────────────────               ────────           ─────
 image  ─┐             1 Text (OCR, multi-view) + intent model
 PDF    ─┤  validate   2 Metadata (EXIF, PNG chunks)
 link   ─┼─ & store ─▶ 3 Pixel bit plane (chi-square, RS, payload) ─▶ risk engine ─▶ allow  ─▶ forward original
 text   ─┘  (SHA-256)  4 Frequency (DCT)                              (weights +      flag   ─▶ sanitize, rescan, forward copy
                       5 Learned CNN classifier (advisory)            overrides)      block  ─▶ stop
                       6 PDF structure (text layer, scripts)                                     │
                                                                                                 ▼
                                                      hash-chained ledger  ◀──  output validator checks the model's reply
```

1. **Input.** PNG, JPEG, PDF, a link (fetched safely), or pasted text.
2. **Detectors** each score 0 to 1 on their own. Rendered PDF pages go through the image detectors; the PDF's own text layer goes through the structure check.
3. **Risk engine.** A weighted blend, with two override rules: a matched injection phrase (text, metadata or PDF text layer) blocks on its own, and near-certain pixel evidence blocks on its own. A detector that fails its held-out calibration (the CNN) is shown but not counted.
4. **Decision.** Allow, flag (a sanitized copy is forwarded, then rescanned from scratch), or block.
5. **Output validator.** After the model answers, its reply is checked for a leaked secret, a repeated system prompt, credential-shaped strings, an announcement that it is following an instruction from the file, or an injection phrase of its own.
6. **Ledger.** Every scan, deletion, failure and reviewer correction is appended to a hash-chained ledger: each entry's hash covers the one before it, so editing or removing an entry is detected by `Verify ledger` (History page, `GET /api/v1/ledger/verify`). Deleting a scan appends a record; it never erases one.

## What is original here

- **Multi-view revelation.** The same image is rendered the ways a hidden instruction could be made visible (contrast boost, colour-channel difference, upscaling, low-bit plane) and each view is read by OCR, gated by cheap activity checks and a time budget. The result page shows the views to the reviewer, so a verdict can be checked by eye.
- **Intent layer for OCR text.** Phrase patterns, an order-independent cue matcher (survives rotated and multi-column OCR scrambling), core non-English phrasings, and a learned character n-gram classifier that tolerates OCR errors. The classifier is evaluated by holding out whole attack styles, not random samples.
- **PDF text-layer analysis.** Finds text a reader cannot see but a model reads: white, microscopic, off-page and invisible-render-mode text, plus JavaScript, launch actions, attachments and annotations. Sanitizing a PDF rasterises it, which removes all of that.
- **Calibration-gated detectors.** A detector only votes if it clears a held-out accuracy bar. The Policy page shows which do and why.
- **Closing the loop.** Output validation on the model's reply, and differential sanitizing: per-detector scores before and after.
- **Learning from corrections.** A reviewer marks a verdict right, a false alarm or a missed attack on the result page. The correction goes into the ledger and, with the text the OCR read, into the training data for the next text-classifier retrain (`train_text_classifier.py --feedback-db`).
- **Monitoring.** An Analytics page (scans per day by decision, which detectors raised the alarm, feedback counts) and an optional webhook (`APP_ALERT_WEBHOOK_URL`) that names a blocked file and the reasons, never its contents.
- **Policy what-if.** Every result page re-reads the stored detector scores under Lenient, Balanced and Strict sensitivity (`GET /api/v1/analyses/{id}/what-if`), so a reviewer sees how a stricter or looser policy would have decided without scanning again. An explicit injection phrase is blocked in all three.
- **Text sanitizer.** Pasted text is returned with instruction-like sentences removed and rescanned to prove it.
- **Documents are not photographs.** RS analysis and the chi-square test model photographic noise; on flat pages and screenshots they gave false positives, so they abstain there (measured and covered by regression tests).

## How this differs from existing work

From the papers in our literature review:

| Prior work | What it does | What it leaves open |
|---|---|---|
| Lan, Kaul and Jones (2025) | Detects prompt injection in **text** (banned terms plus a BERT classifier) | Does not look at images or PDFs, where the text is hidden before it ever becomes text |
| Ye, Ni and Yi (2017); Zeng et al. (2018); the steganalysis surveys | Detect pixel and JPEG steganography | Built for "is there a payload", not "will a model obey it"; they ignore visible, faint and PDF-layer text, which is what actually reaches a vision model |
| Pathade (2025); VPI-Bench (2026) | Show the attacks work and benchmark them | Offence and benchmarks, not a deployable defence |
| Syed et al. (2025) | A conceptual multi-agent sanitising framework | An architecture, with no measured detector behind it |

Aegis's position is **integration plus honest measurement**, not one new algorithm. We did not find, in these papers, a single gateway that covers all of: text rendered in the picture (read through several enhanced views), steganography, metadata, the PDF text layer, input sanitising, output validation and a tamper-evident log, with each detector's accuracy measured on held-out data. We have not done an exhaustive survey, so we do not claim to be first.

Contributions we can defend:

1. **A threat-model-driven view of the channels.** Pixel steganography is only a threat if something decodes the pixels; visible, faint, tiny and hidden-layer text is what a model reads. The evaluation reflects that split.
2. **Multi-view revelation** with a "hidden from the plain view" signal: an instruction readable only after enhancement is exactly the human-invisible, machine-legible attack.
3. **Weighted-stego analysis instead of a model trained on photographs** (below).
4. **Evaluation by held-out attack style**, not random samples, for the text classifier.
5. **Detectors must earn their vote** on held-out data, and the interface says which ones do.
6. **Both sides of the model are guarded**, and the record is tamper-evident.

## Why the CNN is advisory, and what we did about it

The CNN (fixed high-pass filters feeding a small network, in the style of Ye-Net) is useful as a second opinion and as the paper-aligned baseline, but it is not trusted to decide anything. With only eight photographs to learn from (5 train, 1 validation, 2 test), it fails its own bar (at most 10% false positives, at least 80% detection on held-out photos): 14% false positives on validation and 28% on test.

This is the known problem of cover-source mismatch: a steganalysis model learns the statistics of its training photographs. We measured it again with a classical alternative, SPAM-style features and a linear model: it gave about 60 to 66% false positives on the test photographs. So the fix is not a different learned model; it is more training photographs or a method that does not train on photographs.

We took the second route. **Weighted-stego analysis** estimates, from the image alone, what share of the low-bit plane was overwritten. Calibrated on 1,120 clean crops, it reaches a score of 0.3 on 0.2% of them and 0.6 on none, and the risk engine flags the file at 0.3 (a flag forwards a sanitized copy, which erases the payload). Measured through the whole pipeline on the held-out test photographs (60 crops per row):

| Embedding | Flagged or blocked before | After |
|---|---|---|
| Clean images | 0% | 0% |
| Random LSB, 10% of the plane | 0% | 0% |
| Random LSB, 25% | 0 to 3% | 75% |
| Random LSB, 50% | 27% (18% blocked) | 100% (87% blocked) |
| Random LSB, 100% | 100% | 100% |
| Whole pipeline, all embeddings pooled | 36.5% to 41% | 53.1% (AUC 0.84), at 0% false positives |

Costs and limits, stated plainly: it abstains on about a quarter of clean photographs (busy or noisy ones, where a white-noise image had scored 0.49 before the reliability gate), and chi-square and RS still apply there; clean images made 10 levels brighter are flagged 5% of the time (previously 0%); 10% embedding stays undetectable, consistent with the square-root law of steganographic capacity for images this small; and the frequency-domain detector is still at 0%. The CNN would earn a vote with a much larger training set (for example BOSSbase) and could then be re-calibrated by the same script.

## Semantic layer: measured, and not trusted

The slides promise a BERT-style semantic layer, so one is built (`app/semantic.py`, `scripts/train_semantic.py`): a MiniLM sentence encoder, loaded from the local cache only, feeding a logistic-regression head, evaluated with the same leave-one-family-out protocol as the n-gram model. On the same corpus, at a 1% false-positive target, it recognised **28%** of attack styles it had never seen, against **63%** for the n-gram classifier; averaging the two (52%) or taking the maximum (42%) was also worse than the n-gram model alone. By our own rule that a detector must earn its vote, it does not vote: it is trained and measured but not wired into the decision. A fine-tuned or multilingual encoder and a larger, independently written corpus are the obvious next step.

## Run it

Backend (from `backend/`):

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```

Frontend (from `frontend/`):

```bash
npm install
npm run dev
```

Tests: `python -m pytest` in `backend/` (135 tests), `npx tsc -b --noEmit` and `npm run build` in `frontend/`.

### Configuration

| Variable | Purpose |
|---|---|
| `VITE_CLERK_PUBLISHABLE_KEY` (frontend) | Turns sign-in on. Without it the console is open. |
| `CLERK_JWKS_URL`, `CLERK_ISSUER`, `CLERK_AUTHORIZED_PARTIES` (backend) | The API then requires a valid Clerk session. `backend/.env.example` explains how to derive them from the publishable key. |
| `APP_VLM_PROVIDER` (`ollama` or `anthropic`), `APP_VLM_MODEL`, `ANTHROPIC_API_KEY` | Run the attack demo against a real vision model instead of the simulator. Off by default; nothing is sent anywhere unless set. |
| `APP_ALERT_WEBHOOK_URL` | POSTs a short JSON message when a file is blocked. |
| `APP_ENABLE_OCR`, `APP_DETECTOR_TIMEOUT_SECONDS`, `APP_CORS_ORIGINS` | Operational knobs. |

`docker compose up --build` builds both services (the images include Tesseract, which makes OCR much faster). The Docker files are written but have not been built in this repository.

OCR uses Tesseract if it is on PATH (fast) and EasyOCR otherwise (about 7 to 40 seconds per image on a CPU).

### Reproducing the numbers

```bash
cd backend
python scripts/train_text_classifier.py     # trains and reports leave-one-family-out results
python scripts/run_text_experiments.py      # realistic text, PDF and benign pages through the real pipeline
python scripts/run_experiments.py           # pixel, frequency and metadata detectors
```

Results are written to `backend/models/*.json` and shown on the Evaluation page. Nothing in the interface is typed in by hand.

## Limits, stated plainly

- The attack and benign wordings in the evaluation and in the text classifier's corpus were written by the project authors. A real attacker will phrase things differently.
- Samples are small; read the confidence intervals, not the point estimates.
- Pixel-domain steganography only matters if something downstream decodes the pixels, and it does not survive JPEG re-saving or resizing, which also destroys the attack.
- The frequency-domain detector found none of the DCT-embedded images in evaluation, and the CNN fails its calibration bar, so it is advisory.
- The default demo agent is a deliberately naive simulator. The real-VLM path is implemented and unit-tested with a fake transport; it has not been run against a live model in this repository.
- OCR reads English and other Latin-script text. Non-Latin scripts (for example Chinese) need extra OCR language models, and without them those attacks are missed.
- The ledger detects edits and removals of past entries, but like any hash chain it cannot detect the newest entries being cut off; note the head hash elsewhere if that matters.
- The URL fetcher blocks private and local addresses but does not pin the connection to the checked address, so DNS rebinding is not covered.

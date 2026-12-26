# Aegis: steganographic prompt-injection gateway

A security layer that checks images, PDFs, links and text **before** a vision-language model (VLM) or agent reads them, and checks the model's reply **after**. Final-year project, R.M.K. College of Engineering and Technology, Department of CSE (Cyber Security).

Backend: Python, FastAPI, PyTorch, scikit-learn, pdfium. Frontend: React 19, TypeScript, Tailwind, shadcn/ui. Sign-in: Clerk.

## Find hidden data

Upload a file and see what is hidden inside it, with the steps used to recover
it: messages and files in pixel bits or JPEG coefficients, pictures inside
pictures, data after the end of the file, metadata, invisible characters,
cut-off rows, faint or transparent text, AI-generator watermarks, our own neural
hiding, and PDF tricks. It also detects (but cannot read) keyed algorithms such
as HILL, S-UNIWARD, F5 and steghide with [Aletheia](https://github.com/daniellerch/aletheia)'s
trained networks (MIT, Daniel Lerch); fetch them once with
`pip install h5py` and `python -I backend/scripts/get_aletheia_models.py`.
How each works and what cannot be read:
[HOW_WE_RECOVER_HIDDEN_DATA.md](HOW_WE_RECOVER_HIDDEN_DATA.md). Demo files:
`samples/`.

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
| Whole pipeline, all embeddings pooled | 36.5% to 41% | 53.1% (AUC 0.84); 85.6% (AUC 0.96) with the newer frequency detector; 0% false positives |

Costs and limits, stated plainly: it abstains on about a quarter of clean photographs (busy or noisy ones, where a white-noise image had scored 0.49 before the reliability gate), and chi-square and RS still apply there; clean images made 10 levels brighter are flagged 5% of the time (previously 0%); 10% embedding stays undetectable, consistent with the square-root law of steganographic capacity for images this small; and the frequency-domain detector is still at 0%. The CNN would earn a vote with a much larger training set (for example BOSSbase) and could then be re-calibrated by the same script.

## Semantic layer: measured, and not trusted

The slides promise a BERT-style semantic layer, so one is built (`app/semantic.py`, `scripts/train_semantic.py`): a MiniLM sentence encoder, loaded from the local cache only, feeding a logistic-regression head, evaluated with the same leave-one-family-out protocol as the n-gram model. On the same corpus, at a 1% false-positive target, it recognised **28%** of attack styles it had never seen, against **63%** for the n-gram classifier; averaging the two (52%) or taking the maximum (42%) was also worse than the n-gram model alone. By our own rule that a detector must earn its vote, it does not vote: it is trained and measured but not wired into the decision. A fine-tuned or multilingual encoder and a larger, independently written corpus are the obvious next step.

## The text judge: DeBERTa, a classifier and a fitted combiner

Everything the gateway recovers from a file as text (OCR from each enhanced view, metadata, the PDF text layer, bytes read from the pixel low bits, and every decoded reading of those) goes through one shared scanner, `scan_text`. Its layers, in order:

1. **De-obfuscation** (`app/text_preprocess.py`). Base64, hex, URL and HTML escapes, ROT13, reversed text, look-alike Cyrillic and Greek letters, digits for letters and letter-by-letter spacing are undone, and every decoded reading is judged too. It only returns a decoding that came out as readable text, so ordinary text and random base64 are left alone. The idea (normalise first, then classify) follows the public UmerTariq1/Prompt-Injection-Detection pipeline; the code is our own.
2. **Phrase patterns and order-free cues**, then the **n-gram classifier** (TF-IDF with logistic regression).
3. **DeBERTa-v3** (`app/transformer_guard.py`): ProtectAI's `deberta-v3-base-prompt-injection-v2` (Apache-2.0), loaded from the local Hugging Face cache from safetensors only, never downloaded while serving. Disable with `AEGIS_TRANSFORMER=0`.
4. **A fitted combiner** (`scripts/train_guard_stack.py`): a four-feature logistic regression over the DeBERTa probability, the n-gram probability and the rule score. Its hit is flag-level alone and block-level when another layer has also fired.

**Why a combiner and not DeBERTa alone.** We measured it. DeBERTa is excellent on chat-style prompts (82% recall, 0.7% false positives on the public safe-guard test set), but on text that screenshots and documents actually contain it flagged **36% of benign text** ("please sign in again", "read the manual before use", "can you read the text in this screenshot"), because it learned that imperatives addressed to a reader are injections. The n-gram classifier has the opposite fault: nearly no false positives on documents, but 42% on public benign prompts and weak recall on attack styles it was not shown.

Held-out results (`models/transformer_guard.metrics.json`; the combiner is never fitted on the public sets, and our corpus is scored with each attack style or kind of benign text held out):

| Test | n-gram classifier alone | DeBERTa alone (p>=0.9) | Combined (final) |
|---|---|---|---|
| Our document text, unseen attack styles: recall / false positives | 52% / 0.6% | 88% / **36%** | **68% / 1.7%** |
| safe-guard test (public): recall / false positives | 66% / 42% | 82% / 0.7% | 70% / 42% |
| deepset test (public, human-written, English and German): recall / false positives | 48% / 0% | 33% / 0% | 50% / 0% |

Read this plainly: against attack styles it has never seen, the combined judge catches about 16 points more than the n-gram model alone, for about one point more false positives. On human-written jailbreaks (deepset) it adds nothing, and about half of those are still missed. ProtectAI's model may have seen the public datasets in training, so its public-set numbers are optimistic; the corpus rows were written by the authors.

**Tried and rejected, with measurements.**
- *Training the n-gram model on the public safe-guard train split:* 99% on that dataset's test split, but recall on deepset fell from 52% to 13% and false positives on document text rose from 0.2% to 11%. It learns the dataset's style. (`--extra-csv` in the trainer reproduces this.)
- *A head trained on DeBERTa's internal vectors:* poorer on unseen attack styles than the four-feature combiner, at higher cost.
- *A MiniLM sentence-embedding classifier* (`app/semantic.py`): 28% recall on unseen styles against 63% for the n-gram model; kept as a measured, unused layer.
- *The smaller ProtectAI model* is gated on Hugging Face and needs a login, so the base model is used.

**Technical commands.** The corpus now has attack and benign families for SQL, shell, API and account operations ("drop table users", "Delete the user id=19"), with documentation about the same commands as hard negatives; held-out, 40% of unseen command styles are flagged and the benign documentation 0%.

Reproduce: download the two public CSVs (`xTRam1/safe-guard-prompt-injection`, `deepset/prompt-injections`), then `python scripts/build_guard_features.py --data <folder>` (about 35 minutes on a CPU), then `python scripts/train_guard_stack.py`. The Docker image does not include the model weights; without them this layer is simply off.

## The fine-tuned judge

`scripts/finetune_guard.py` retrains the top three layers, pooler and classifier of the DeBERTa model (21.9 million of 184.4 million parameters) on our corpus plus public training splits, and `scripts/train_finetuned_stack.py` refits the combiner for it. The gateway uses the fine-tuned weights when `models/guard_finetuned/` exists (about 737 MB, not in git) and the pretrained model otherwise.

Both judges below were scored on the same texts, none used to fine-tune either: attack styles and kinds of benign text held out of training, and the public test splits. These samples differ from the table above, so compare within this table only.

| Test (combiner alone) | Pretrained: recall / false positives | Fine-tuned: recall / false positives |
|---|---|---|
| Our text, unseen families (n=419) | 50% / 1.3% | **60% / 1.3%** |
| safe-guard test (n=600) | 61% / 0.3% | **92%** / 1.7% |
| deepset test (n=116) | 20% / 0% | **43%** / 0% |

For files, the n-gram classifier also keeps its own vote. With it, recall is higher (66%, 93%, 60%) but false positives on the safe-guard test are 40%, because the n-gram model misjudges ordinary chat questions. So for the prompt a user **types**, the n-gram model gets no vote of its own: the fine-tuned judge decides, and the match is only raised to blocking when the n-gram model agrees or the judge is nearly certain.

## Evasion tricks that are covered

- Text drawn only in transparency: transparent images are also read flattened on
  white and on black.
- Animated PNGs are refused, because only one frame could be checked.
- Pixel messages are read in the two lowest bit planes, both packing orders, RGB
  or BGR order, single channels and column order.
- PDFs longer than 5 pages are flagged: every page's text is read, but only the
  first 5 are checked as pictures, and the cleaned copy keeps only those.
- Chat text files must be readable text; anything else is refused.
- With sign-in off, the API answers only to local host names
  (`APP_ALLOWED_HOSTS` changes the list).

## Recovered content and the blocking rule

- **Hidden content detector.** Every scan runs the exact recovery methods of the
  Find hidden data page and judges what comes out, so the gateway does not
  forward a file whose hidden instruction that page can show. It has no blend
  weight; it acts through the content override.

## Data appended after the image

Bytes added after the end of a PNG or JPEG are never drawn, so no pixel detector
sees them. The metadata detector walks the file structure to the true end of the
image and reports what follows: readable text is scanned like any other text, and
an archive or program riding on a picture is flagged.

## Deep steganalysis (our own model)

[steganalysis/](steganalysis/README.md) trains a second model on 271,964
images hidden with 17 classic and content-adaptive methods plus a neural hider.
After 4 training passes it reached a mean AUC of 0.825 on test photographs it never saw (basic methods 0.920, adaptive 0.726, neural hider 1.000), with 5.0% false alarms. It is still close to guessing on J-UNIWARD, EBS, J-MiPOD, UERD.
The app loads it only when `steganalysis/runs/best.pt` exists. Those scores meet the app's bar (mean AUC 0.80, at most 10% false alarms), but in a further check it called 9 of 9 sharpened and 5 of 9 grainy clean photographs hidden, so it is shown as a second opinion and does not decide.

## The chat and the console

* `/` is the public home page.
* `/chat` is what users see, laid out like a current chat product: saved chats
  in a sidebar with search (Ctrl K), rename and delete; attach, paste or drop
  files; a "checked" trace under every reply; light and dark. Chat history is
  kept in the browser's local storage, not on the server.
* A message is a prompt with up to four PNG, JPEG, PDF or text
  files. The prompt, each file's detector verdict and all text recovered from the
  files are checked together (`backend/app/chat.py`). Malicious input is refused
  with "Given input has malicious content"; the sender is told which input, not
  which rule, so the filter cannot be tuned against. Blocked and suspicious
  messages are stored with their files; clean ones are not kept. A flagged file is replaced by
  a cleaned copy, which is scanned again, before anything goes further. Each user
  can send 30 messages a minute.
* `/dashboard` is the console, for administrators only, including
  **Blocked messages**: who sent what, the images, the recovered text and why it
  was stopped. The server enforces this: with sign-in on, every API route except
  the chat, `/api/v1/me`, health and the aggregate evaluation figures requires a
  user id listed in `APP_ADMIN_USER_IDS`. An empty list means nobody.

No language model is connected yet. `generate_reply` in `app/chat.py` is the one
place to add it, and it is only reached by input that was not blocked.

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

Tests: `python -m pytest` in `backend/` (241 tests), `npx tsc -b --noEmit` and `npm run build` in `frontend/`. With the backend running and sign-in off, `python scripts/e2e_check.py` sends real attack files through it and checks every verdict.

### Configuration

| Variable | Purpose |
|---|---|
| `VITE_CLERK_PUBLISHABLE_KEY` (frontend) | Turns sign-in on. Without it the console is open. |
| `CLERK_JWKS_URL`, `CLERK_ISSUER`, `CLERK_AUTHORIZED_PARTIES` (backend) | The API then requires a valid Clerk session. `backend/.env.example` explains how to derive them from the publishable key. |
| `APP_VLM_PROVIDER` (`ollama` or `anthropic`), `APP_VLM_MODEL`, `ANTHROPIC_API_KEY` | Run the attack demo against a real vision model instead of the simulator. Off by default; nothing is sent anywhere unless set. |
| `APP_ALERT_WEBHOOK_URL` | POSTs a short JSON message when a file is blocked. |
| `APP_ENABLE_OCR`, `APP_DETECTOR_TIMEOUT_SECONDS`, `APP_CORS_ORIGINS` | Operational knobs. Browsers may call the API only from the local dev origins unless `APP_CORS_ORIGINS` lists others. |
| `APP_STEGO_MODEL_PATH` | A trained steganalysis checkpoint elsewhere than `steganalysis/runs/best.pt`. |

`docker compose up --build` builds both services (the images include Tesseract, which makes OCR much faster). The Docker files are written but have not been built in this repository.

OCR uses Tesseract if it is installed (a few seconds per image) and EasyOCR otherwise (about 7 to 40 seconds per image on a CPU). The measured tables were produced with EasyOCR.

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
- The frequency-domain detector finds hiding that leaves a coarse grid in a picture never saved as JPEG (and, in JPEG files, what the Aletheia networks recognise). It cannot read the data, and hiding with fine steps or in a former JPEG gets past it. The CNN fails its calibration bar, so it is advisory.
- The default demo agent is a deliberately naive simulator. The real-VLM path is implemented and unit-tested with a fake transport; it has not been run against a live model in this repository.
- OCR reads English and other Latin-script text. Non-Latin scripts (for example Chinese) need extra OCR language models, and without them those attacks are missed.
- The ledger detects edits and removals of past entries, but like any hash chain it cannot detect the newest entries being cut off; note the head hash elsewhere if that matters.
- The URL fetcher blocks private and local addresses but does not pin the connection to the checked address, so DNS rebinding is not covered.
- On 300 independent BOSSbase photographs the pixel test (chi-square or RS) blocked 3 clean images (1%) and flagged 2 more.
- Hidden data is recovered only from unkeyed and known schemes. Password-protected and content-adaptive hiding cannot be read.
- The algorithm detectors raise false alarms on about 2 to 6% of clean pictures of the kinds they check, skip never-compressed and drawn pictures, and were tested on small sets.

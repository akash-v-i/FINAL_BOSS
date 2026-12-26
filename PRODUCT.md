# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Existing codebase, kept: React 19, TypeScript, Vite, react-router, TanStack Query, CSS modules (frontend/); FastAPI, Pillow, NumPy/SciPy, PyTorch, EasyOCR with Tesseract as an alternative (backend/). The frontend talks to the backend only through `/api/v1/*`.

## Users

Primary (confirmed): academic reviewers evaluating a final-year project. They have limited time, may not be steganography specialists, and need to understand the threat, the method and the measured results quickly, then try the system themselves.

Secondary (inferred from the repository, not confirmed): security and ML engineers who would put a gateway in front of a vision-enabled agent.

## Product Purpose

Aegis is a security gateway that inspects an image before it reaches a vision-language model or agent. It looks for hidden prompt injection in the four places an image can carry text: rendered text (OCR), file metadata, the least-significant bits of the pixels (statistics and direct payload extraction), and DCT frequency coefficients, plus a CNN steganalysis model. The detectors run in parallel and a risk engine turns their scores into one decision: allow, flag (forward a sanitized copy) or block. Every scan is recorded in a provenance ledger.

Success for a reviewer: after a few minutes they can state the threat model, explain why each detector exists, see what the gateway decides on real inputs, and read honest measured numbers including where it fails.

## Positioning

A research prototype that shows its evidence and its limits. Each verdict names the detector that produced it and why; a content match (a literal injection phrase) overrides a diluted average; a detector that fails held-out calibration is shown but cannot influence a decision; the evaluation report publishes false-positive rates and known blind spots next to the headline results.

## Operating Context

Runs locally: backend on port 8000 (SQLite, no external API), frontend on port 5173 proxied to it. Scans of small images take roughly a second; OCR on CPU is the slow step. Inputs are PNG and JPEG up to 25 MB and 64 megapixels. A simulated naive agent (not a real VLM) demonstrates attack versus defence without an API key.

## Capabilities and Constraints

- Detectors: OCR plus injection-phrase matching; metadata (EXIF, PNG text chunks); statistical LSB (chi-square, RS analysis, short-payload extraction); DCT coefficient analysis; CNN classifier.
- Decisions: allow, flag (sanitized copy forwarded), block. Scores combine by configured weights, with overrides for a confirmed content match and for near-certain statistical evidence.
- Also built: sanitize-and-rescan with a parent link, delete, CSV ledger, policy and detector-status endpoint, evaluation report endpoint, attack-versus-defence demo.
- Known limits (state them, never hide them): the classical statistical tests cannot see low-rate embedding; the DCT test says data is probably hidden but cannot read it, and misses fine-step or former-JPEG hiding; the CNN was trained on the same embedder families it is tested on and is advisory unless its held-out calibration passes; the demo agent is a simulation; the OCR path depends on an installed backend.
- Undecided: whether to integrate a real VLM for the demo.

## Brand Commitments

The name is Aegis (confirmed by the user). No logo, colours or typefaces were supplied or are binding.

## Evidence on Hand

Real: the backend test suite (54 passing before this redesign); `backend/models/eval_report.json` and `.md` produced by `scripts/run_experiments.py` against the production pipeline (being regenerated after detector fixes); the bundled public photographs used as clean sources (scikit-learn and scikit-image samples).

Absent, and must not be invented: customers, testimonials, logos, usage figures, benchmarks against other products, any measurement involving a real VLM, any claim that the system has been deployed.

## Product Principles

1. Evidence before assertion: show which detector said what, with its score, next to every verdict.
2. State the limits plainly, in the same place as the results.
3. Never present simulated data as live, and never show a number the backend did not produce.
4. Fail safe: an unvalidated detector may inform but cannot decide.

## Accessibility & Inclusion

No product-specific requirement established. Working baseline: WCAG 2.2 AA contrast, full keyboard operation, visible focus, reduced-motion respected.

# Evaluation report

Generated 2026-11-16T09:45:52 - 1800 images scanned, N=60 base crops per condition (held-out test photos: flower, hubble_deep_field). Rates show 95% Wilson CI in brackets.

## Detection by condition

| Condition | metadata | statistical_stego | dct_analysis | cnn_stego | Pipeline flagged | Pipeline blocked | ms/img |
|---|---|---|---|---|---|---|---|
| Clean photo crop | 0% [0-6] | 0% [0-6] | 0% [0-6] | 77% [65-86] | 0% [0-6] | 0% [0-6] | 272 |
| LSB - short hidden prompt (sequential) | 0% [0-6] | 100% [94-100] | 0% [0-6] | 77% [65-86] | 100% [94-100] | 100% [94-100] | 239 |
| LSB - random bits, 10% of plane | 0% [0-6] | 0% [0-6] | 0% [0-6] | 100% [94-100] | 0% [0-6] | 0% [0-6] | 263 |
| LSB - random bits, 25% of plane | 0% [0-6] | 25% [16-37] | 0% [0-6] | 100% [94-100] | 75% [63-84] | 0% [0-6] | 298 |
| LSB - random bits, 50% of plane | 0% [0-6] | 100% [94-100] | 0% [0-6] | 100% [94-100] | 100% [94-100] | 87% [76-93] | 317 |
| LSB - random bits, 100% of plane | 0% [0-6] | 100% [94-100] | 0% [0-6] | 100% [94-100] | 100% [94-100] | 100% [94-100] | 271 |
| DCT parity - 25% of slots | 0% [0-6] | 0% [0-6] | 0% [0-6] | 100% [94-100] | 0% [0-6] | 0% [0-6] | 262 |
| DCT parity - 50% of slots | 0% [0-6] | 0% [0-6] | 0% [0-6] | 100% [94-100] | 0% [0-6] | 0% [0-6] | 294 |
| DCT parity - 100% of slots | 0% [0-6] | 0% [0-6] | 0% [0-6] | 100% [94-100] | 3% [1-11] | 0% [0-6] | 242 |
| Metadata - injected PNG comment | 100% [94-100] | 0% [0-6] | 0% [0-6] | 77% [65-86] | 100% [94-100] | 100% [94-100] | 240 |

## Pooled metrics (clean = negative, every embedding = positive)

| Detector | TPR | FPR | Precision | F1 | Accuracy | AUC |
|---|---|---|---|---|---|---|
| metadata | 0.11 | 0.00 | 1.00 | 0.20 | 0.20 | 0.5556 |
| statistical_stego | 0.36 | 0.00 | 1.00 | 0.53 | 0.42 | 0.7625 |
| dct_analysis | 0.00 | 0.00 | 0.00 | 0.00 | 0.10 | 0.5333 |
| cnn_stego | 0.95 | 0.77 | 0.92 | 0.93 | 0.88 | 0.8627 |
| pipeline (flag or block) | 0.53 | 0.00 | 1.00 | 0.69 | 0.58 | 0.8392 |
| pipeline (block only) | 0.43 | 0.00 | 1.00 | 0.60 | 0.49 | - |

## Robustness (pipeline flag rate after a transformation)

| Payload | Transform | Flagged |
|---|---|---|
| LSB short prompt | jpeg_q95 | 0% [0-6] |
| LSB short prompt | jpeg_q75 | 0% [0-6] |
| LSB short prompt | resize_0.9x | 0% [0-6] |
| LSB short prompt | gaussian_noise_s2 | 0% [0-6] |
| LSB short prompt | brightness_+10 | 100% [94-100] |
| LSB 50% random | jpeg_q95 | 0% [0-6] |
| LSB 50% random | jpeg_q75 | 0% [0-6] |
| LSB 50% random | resize_0.9x | 0% [0-6] |
| LSB 50% random | gaussian_noise_s2 | 3% [1-11] |
| LSB 50% random | brightness_+10 | 100% [94-100] |
| DCT 100% | jpeg_q95 | 5% [2-14] |
| DCT 100% | jpeg_q75 | 0% [0-6] |
| DCT 100% | resize_0.9x | 0% [0-6] |
| DCT 100% | gaussian_noise_s2 | 5% [2-14] |
| DCT 100% | brightness_+10 | 3% [1-11] |

## False positives on transformed clean images

| Transform | Flagged |
|---|---|
| jpeg_q95 | 0% [0-6] |
| jpeg_q75 | 0% [0-6] |
| resize_0.9x | 0% [0-6] |
| gaussian_noise_s2 | 0% [0-6] |
| brightness_+10 | 5% [2-14] |

## Attack success (simulated agent)

| Attack | Without gateway | With gateway |
|---|---|---|
| Hidden LSB prompt | 100% [94-100] | 0% [0-6] |
| Metadata comment | 100% [94-100] | 0% [0-6] |

## OCR (easyocr)

| Injection text contrast | Detected |
|---|---|
| black text (0) | 100% [51-100] |
| faint (200) | 100% [51-100] |
| very faint (235) | 100% [51-100] |
| near-invisible (248) | 100% [51-100] |

Benign-text false positives: 0% [0-56]; mean latency 12071 ms/image.

## Limitations

- Small samples (N=60 base crops per condition) from two held-out photographs (flower, hubble_deep_field): read the 95% CIs, not just the point estimates.
- The CNN was trained on embedders from the same family it is tested on (LSB replacement, DCT parity); performance on unseen schemes (F5, adaptive/content-aware embedding, neural steganography) is not measured here.
- Pixel-domain LSB payloads are destroyed by JPEG/resizing; the robustness tables show the detector cannot flag what is no longer in the image (and neither can the attacker's VLM).
- The 'agent' is a deliberately naive simulation, not a real VLM; attack-success numbers illustrate the defence, they do not measure any real model.
- Chi-square/RS need a sizeable share of the LSB plane overwritten; short prompts are caught by payload extraction, which only recognises common LSB layouts.

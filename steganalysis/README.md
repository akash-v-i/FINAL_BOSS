# Image steganalysis

Detects data hidden in images by modern embedding algorithms. It sits beside
the Aegis app and does not change it.

## What it can and cannot tell you

| Question | Answer |
|---|---|
| Is data hidden? | Yes/no with a score per 256x256 region. Reliable for large payloads; very small adaptive payloads are close to guesswork for any detector |
| Which method? | Best guess among advanced (HUGO, WOW, S-UNIWARD, HILL, MiPOD, UERD, J-UNIWARD, J-MiPOD, EBS, neural) or basic (LSB replacement, LSB matching, sequential LSB, PVD, JSteg, F5, nsF5, and the DWT-DCT invisible watermark used by Stable Diffusion and FLUX) |
| How much? | Estimated embedding rate |
| What does it say? | Only for unkeyed, unencrypted LSB text and for messages written by our own neural hider. Keyed adaptive methods cannot be read without the key |

Accuracy numbers come from `runs/test_report.json` after training. There are
none until then.

## Train on Kaggle

Kaggle needs a phone-verified account before a notebook can use the internet.

1. `python kaggle/make_notebooks.py` (already run; re-run after code changes).
2. Upload `kaggle/1_generate_1of4.ipynb` ... `1_generate_4of4.ipynb`,
   Accelerator **None**, Internet **On**, then **Save & Run All**. Each stops
   after 7 hours and keeps what it has built, well inside Kaggle's 12-hour
   limit, so the Kaggle copy can be smaller than the full set.
3. Upload `kaggle/2_train.ipynb`. Accelerator **GPU**, Internet **On**. Add the
   outputs of the four generate notebooks as inputs, then **Save & Run All**.
4. Training fits its schedule into 10 hours after the first epoch and stops by
   itself. If a session is cut off, run it again with its own earlier output
   added as an input.
5. Download `runs/best.pt`, `runs/hider.pt` and `runs/test_report.json` into
   `steganalysis/runs/`.

## In the Aegis app

With `runs/best.pt` (and `hider.pt`) present, restart the backend: a "Deep
steganalysis" result appears on every image scan. It only affects decisions when
`runs/test_report.json` shows mean AUC of at least 0.80 with at most 10% false
alarms. A recovered injection phrase blocks regardless, because it is read text,
not an estimate.

## Analyse an image

Run with the backend's environment (it has PyTorch):

```powershell
..\backend\.venv\Scripts\python.exe analyse.py picture.png
```

## Build and test locally

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\pip install conseal==2026.11 jpeglib==1.0.2 pillow
```

```powershell
.venv\Scripts\python test_methods.py
```

```powershell
.venv\Scripts\python generate.py --limit-sources 40
```

## Data

| Source | Contents | Terms |
|---|---|---|
| [BOSSbase 1.01](https://dde.binghamton.edu/download/) | 10,000 grayscale 512x512 photographs | research use |
| [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) | 900 high-resolution colour photographs | academic research only |

Tiles are cut without resizing. Each tile gives one clean image, two images
hidden with different advanced methods and one with a basic method (on colour
tiles that can be the invisible watermark), from the same pixels; the train/val/test split is by source photograph. In all that is
about 270,000 images (68,000 tiles x 4, about 10 GB) from 10,900 photographs.
Embedding uses [conseal](https://github.com/uibk-uncover/conseal).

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

After 4 training passes it reached a mean AUC of 0.825 on test photographs it never saw (basic methods 0.920, adaptive 0.726, neural hider 1.000), with 5.0% false alarms. Those scores meet the app's bar (mean AUC 0.80, at most 10% false alarms), but in a further check it called 9 of 9 sharpened and 5 of 9 grainy clean photographs hidden, so it is shown as a second opinion and does not decide.
The full figures are written to `runs/test_report.json`; averaged over the embedding rates tested:

| Hiding method | Kind | AUC | Caught at the pass mark |
|---|---|---|---|
| our neural hider | neural | 1.00 | 100% |
| DWT-DCT watermark | basic | 1.00 | 100% |
| PVD | basic | 1.00 | 100% |
| JSteg | basic | 1.00 | 99% |
| sequential LSB | basic | 0.99 | 94% |
| LSB matching | basic | 0.96 | 84% |
| LSB replacement | basic | 0.95 | 83% |
| WOW | adaptive | 0.85 | 45% |
| HILL | adaptive | 0.81 | 41% |
| HUGO | adaptive | 0.81 | 40% |
| S-UNIWARD | adaptive | 0.79 | 36% |
| MiPOD | adaptive | 0.78 | 35% |
| F5 | basic | 0.68 | 22% |
| nsF5 | basic | 0.65 | 18% |
| UERD | adaptive | 0.64 | 19% |
| J-MiPOD | adaptive | 0.59 | 17% |
| EBS | adaptive | 0.55 | 9% |
| J-UNIWARD | adaptive | 0.52 | 7% |

## Train on Kaggle

Kaggle needs a phone-verified account before a notebook can use the internet.

1. `python kaggle/make_notebooks.py` (already run; re-run after code changes).
2. Upload `kaggle/1_generate_1of4.ipynb` ... `1_generate_4of4.ipynb`,
   Accelerator **None**, Internet **On**, then **Save & Run All**. Each stops
   after 7 hours and keeps what it has built, well inside Kaggle's 12-hour
   limit, so the Kaggle copy can be smaller than the full set.
3. Upload `kaggle/2_train.ipynb`. Accelerator **GPU**, Internet **On**. Add the
   outputs of the four generate notebooks as inputs, then **Save & Run All**.
4. The notebook first copies the data to the machine's own disk (read straight
   from the inputs it ran at 19 images a second, from local disk at about 130).
   It trains four passes, about 33 minutes each on two T4 GPUs. Free memory runs
   low in the third pass of one process, so each attempt is stopped after 100
   minutes and the next one carries on from the last finished pass. To continue
   an earlier run, add its output as an input.
5. Download `runs/best.pt`, `runs/hider.pt` and `runs/test_report.json` into
   `steganalysis/runs/`.

## How the model is trained

* EfficientNet-B0 starting from ImageNet weights, with the first layer's stride
  set to 1 so the faint changes that hiding makes are not thrown away at the
  start. One output names the method, another estimates the amount.
* Each batch holds single images drawn from the whole set, not a tile together
  with its hidden copies. With the copies side by side, batch normalisation
  learned to compare them: in our first run the score on unseen photographs fell
  from 0.67 to 0.57 while the training loss kept falling. This failure is
  described by Wu, Zhong and Liu (arXiv:1711.07306).
* After every epoch the batch-normalisation statistics are recomputed from 8,000
  training images before the model is scored.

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
271,964 images (about 68,000 tiles x 4, 10.8 GB) from 10,900 photographs.
Embedding uses [conseal](https://github.com/uibk-uncover/conseal).

"""Write the two Kaggle notebooks, with the project's source files inside them.

    python kaggle/make_notebooks.py

Re-run after changing any source file.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "1_generate": ["methods.py", "generate.py"],
    "2_train": ["methods.py", "model.py", "hider.py", "train.py"],
}
EFFICIENTNET = "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth"

GENERATE = [
    """# Settings: Accelerator = None (CPU), Internet = On.
# One of four notebooks; together they build the whole dataset.
PART = "1/4\"""",
    "!pip install -q conseal==2026.11 jpeglib==1.0.2",
    """!mkdir -p /kaggle/tmp/raw
!wget -q -P /kaggle/tmp/raw https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip
!wget -q -P /kaggle/tmp/raw http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip
!wget -q -P /kaggle/tmp/raw http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip
!ls -l /kaggle/tmp/raw""",
    # a Kaggle run is lost if it passes 12 hours, so stop early and keep what is built
    "!python generate.py --raw /kaggle/tmp/raw --out /kaggle/working/dataset --workers 4 --part {PART} --max-hours 7",
]

TRAIN = [
    """# Settings: Accelerator = GPU, Internet = On.
# Add Input -> the outputs of all four "generate" notebooks.
# To continue an earlier run, also add that run's output as an input.""",
    f"!mkdir -p weights runs && wget -q -O weights/b0.pth {EFFICIENTNET}",
    """import glob, shutil
for name in ("last.pt", "best.pt", "hider.pt"):
    found = glob.glob(f"/kaggle/input/**/runs/{name}", recursive=True)
    if found:
        shutil.copy(found[0], f"runs/{name}")
        print("resuming from", found[0])""",
    """import os
if not os.path.exists("runs/hider.pt"):
    !python hider.py --data /kaggle/input --out runs/hider.pt --steps 6000 --batch 32""",
    """!python train.py --data /kaggle/input --weights weights/b0.pth --hider runs/hider.pt \\
    --out runs --epochs 30 --groups 9 --max-hours 10 --resume""",
]


def cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(keepends=True)}


def main() -> None:
    # one ready-made copy per quarter of the data, so nothing is edited on Kaggle
    quarters = [(f"1_generate_{i}of4", [GENERATE[0].replace('PART = "1/4"', f'PART = "{i}/4"'), *GENERATE[1:]])
                for i in range(1, 5)]
    SOURCES.update({name: SOURCES["1_generate"] for name, _ in quarters})
    for name, steps in (*quarters, ("2_train", TRAIN)):
        files = [f"%%writefile {f}\n" + (ROOT / f).read_text(encoding="utf-8") for f in SOURCES[name]]
        cells = [cell(steps[0]), *map(cell, files), *map(cell, steps[1:])]
        notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}
        target = ROOT / "kaggle" / f"{name}.ipynb"
        target.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
        print("wrote", target)


if __name__ == "__main__":
    main()

"""Clean photographic sources shared by dataset generation, training and the
evaluation harness.

Everything here is bundled with scikit-learn / scikit-image (public sample
images), so the project needs no downloads of its own and the experiments are
reproducible. The split is by *whole photograph*: a detector is only ever
scored on pictures it never saw during training or model selection. That is
the property the first version of the CNN lacked (it trained on crops of one
photo, scored 99% on other crops of that photo, and flagged every crop of any
other photo).

    TRAIN  china, astronaut, chelsea, rocket, retina   -> fit the CNN
    VAL    coffee                                       -> pick the checkpoint
    TEST   flower, hubble_deep_field                    -> report numbers
"""

from __future__ import annotations

import warnings

from PIL import Image

TRAIN = ("china", "astronaut", "chelsea", "rocket", "retina")
VAL = ("coffee",)
TEST = ("flower", "hubble_deep_field")
MIN_SIDE = 256


def load_photo(name: str) -> Image.Image:
    warnings.filterwarnings("ignore")
    if name in ("china", "flower"):
        from sklearn.datasets import load_sample_images

        data = load_sample_images()
        for filename, array in zip(data.filenames, data.images):
            if filename.endswith(f"{name}.jpg"):
                return Image.fromarray(array).convert("RGB")
        raise KeyError(name)
    from skimage import data

    return Image.fromarray(getattr(data, name)()).convert("RGB")


def load_split(names: tuple[str, ...]) -> list[tuple[str, Image.Image]]:
    photos = [(n, load_photo(n)) for n in names]
    for name, photo in photos:
        if min(photo.size) < MIN_SIDE:
            raise ValueError(f"{name} is smaller than {MIN_SIDE}px")
    return photos

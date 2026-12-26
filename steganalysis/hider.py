"""A neural hiding network and its matching decoder.

The hider writes a 64x64 grid of bits into a 256x256 image as a faint residual;
the decoder reads them back. Because we train both, this is the one "advanced"
method whose content the tool can actually recover. The trained hider also
supplies the "neural" class that the detector learns to recognise.

    python hider.py --data data/dataset --steps 4000
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

GRID = 64
BITS = GRID * GRID
# Messages are protected by a rate-1/3, constraint-length-7 convolutional code.
GENERATORS = (0o133, 0o171, 0o165)
TAIL = 6
STEPS = BITS // len(GENERATORS)
FRAME_BYTES = (STEPS - TAIL) // 8
MAX_BYTES = FRAME_BYTES - 6  # 2-byte length + 4-byte CRC


def block(inputs: int, outputs: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1), nn.BatchNorm2d(outputs), nn.SiLU())


class Hider(nn.Module):
    def __init__(self, width: int = 48, strength: float = 6.0):
        super().__init__()
        self.strength = strength
        self.net = nn.Sequential(
            block(4, width), block(width, width), block(width, width), block(width, width),
            nn.Conv2d(width, 3, 1),
        )

    def forward(self, cover: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
        """cover (N,3,256,256) in 0..255, bits (N,4096) in {0,1} -> stego in 0..255."""
        grid = bits.view(-1, 1, GRID, GRID) * 2 - 1
        grid = F.interpolate(grid, size=cover.shape[-2:], mode="nearest")
        residual = torch.tanh(self.net(torch.cat([cover / 127.5 - 1, grid], 1))) * self.strength
        # A grey photograph must stay grey, or coloured noise would give it away.
        grey = (cover == cover[:, :1]).flatten(1).all(1)[:, None, None, None]
        residual = torch.where(grey, residual.mean(1, keepdim=True).expand_as(residual), residual)
        stego = (cover + residual).clamp(0, 255)
        # Saved images are integers: round in the forward pass, keep gradients.
        return stego + (stego.round() - stego).detach()


class Revealer(nn.Module):
    def __init__(self, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            block(3, width), block(width, width, 2), block(width, width), block(width, width, 2),
            block(width, width), nn.Conv2d(width, 1, 1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image / 127.5 - 1).flatten(1)


def _trellis() -> np.ndarray:
    """Output symbols (+1/-1) for every (state, input bit) pair."""
    registers = np.arange(128)  # input bit in the top position, 6 state bits below
    return np.array([[2 * (bin(r & g).count("1") & 1) - 1 for g in GENERATORS] for r in registers],
                    dtype=np.float32)


def _encode(bits: np.ndarray) -> np.ndarray:
    symbols, state, out = _trellis(), 0, []
    for bit in np.concatenate([bits, np.zeros(TAIL, np.uint8)]):
        register = (int(bit) << 6) | state
        out.append(symbols[register] > 0)
        state = register >> 1
    return np.concatenate(out).astype(np.uint8)


def _decode(soft: np.ndarray) -> np.ndarray:
    """Soft-decision Viterbi: the message whose codeword best matches the logits."""
    symbols = _trellis()
    states = np.arange(64)
    bit = states >> 5  # the newest input bit is the top bit of the new state
    previous = ((states & 31) << 1)[:, None] | np.arange(2)  # the two predecessors
    register = (bit[:, None] << 6) | previous
    score = np.full(64, -np.inf)
    score[0] = 0
    history = np.zeros((len(soft) // len(GENERATORS), 64), dtype=np.int64)
    for step, chunk in enumerate(soft.reshape(-1, len(GENERATORS))):
        candidates = score[previous] + symbols[register] @ chunk
        choice = candidates.argmax(1)
        history[step] = previous[states, choice]
        score = candidates[states, choice]
    state, bits = 0, []
    for step in range(len(history) - 1, -1, -1):
        bits.append(state >> 5)
        state = history[step, state]
    return np.array(bits[::-1][:-TAIL], dtype=np.uint8)


def _pad_and_order() -> tuple[np.ndarray, np.ndarray]:
    """Fixed whitening pad and interleaver: bits look random, errors get spread out."""
    rng = np.random.default_rng(20261224)
    return rng.integers(0, 2, BITS, dtype=np.uint8), rng.permutation(BITS)


def text_to_bits(text: str) -> np.ndarray:
    data = text.encode("utf-8")
    if len(data) > MAX_BYTES:
        raise ValueError(f"message is {len(data)} bytes; the limit is {MAX_BYTES}")
    framed = len(data).to_bytes(2, "big") + zlib.crc32(data).to_bytes(4, "big") + data
    info = np.zeros(STEPS - TAIL, np.uint8)
    framed_bits = np.unpackbits(np.frombuffer(framed.ljust(FRAME_BYTES, b"\0"), np.uint8))
    info[: framed_bits.size] = framed_bits
    coded = np.zeros(BITS, np.uint8)
    coded[: STEPS * len(GENERATORS)] = _encode(info)
    pad, order = _pad_and_order()
    bits = np.zeros(BITS, np.uint8)
    bits[order] = coded
    return (bits ^ pad).astype(np.float32)


def bits_to_text(logits: np.ndarray) -> str | None:
    """Decode the revealer's output; None unless the checksum matches."""
    pad, order = _pad_and_order()
    soft = (logits * (1 - 2 * pad.astype(np.float32)))[order]
    info = _decode(soft[: STEPS * len(GENERATORS)])
    framed = np.packbits(info[: FRAME_BYTES * 8]).tobytes()
    length = int.from_bytes(framed[:2], "big")
    data = framed[6 : 6 + length]
    if not 0 < length <= MAX_BYTES or zlib.crc32(data) != int.from_bytes(framed[2:6], "big"):
        return None
    return data.decode("utf-8", errors="replace")


def main() -> None:
    from torch.utils.data import DataLoader

    from train import Groups

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dataset"))
    parser.add_argument("--out", type=Path, default=Path("runs/hider.pt"))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    covers = Groups(args.data, "train", covers_only=True)
    loader = DataLoader(covers, args.batch, shuffle=True, num_workers=2, drop_last=True)
    hider, revealer = Hider().to(device), Revealer().to(device)
    optimiser = torch.optim.AdamW([*hider.parameters(), *revealer.parameters()], 1e-3)

    step = 0
    while step < args.steps:
        for images, _, _ in loader:
            cover = images[:, 0].to(device).float()
            bits = torch.randint(0, 2, (len(cover), BITS), device=device).float()
            stego = hider(cover, bits)
            logits = revealer(stego)
            # Learn to read first, then push the changes to be fainter.
            weight = 0.02 * min(1.0, step / (args.steps / 2))
            distortion = F.mse_loss(stego, cover)
            loss = F.binary_cross_entropy_with_logits(logits, bits) + weight * distortion
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(hider.parameters(), 1.0)
            optimiser.step()
            step += 1
            if step % 100 == 0 or step == args.steps:
                accuracy = ((logits > 0).float() == bits).float().mean().item()
                psnr = 10 * np.log10(255**2 / max(distortion.item(), 1e-9))
                print(f"step {step}: bit accuracy {accuracy:.4f}  PSNR {psnr:.1f} dB", flush=True)
            if step >= args.steps:
                break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hider": hider.state_dict(), "revealer": revealer.state_dict()}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

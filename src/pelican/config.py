"""RoboDojo post-training schedule, parameterized by consumed examples."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    batch_per_rank: int
    workers: int
    updates: int
    save_every: int
    seed: int
    peak_lr: float
    betas: list[float]
    weight_decay: float
    max_grad_norm: float

    @classmethod
    def read(cls, path):
        with Path(path).open("rb") as f:
            return cls(**tomllib.load(f))

    def validate(self, world):
        if min(self.batch_per_rank, self.updates, self.save_every, world) <= 0 or self.workers < 0:
            raise ValueError("Invalid batch, world size or update counts")
        if self.seed != 42:
            raise ValueError("The released sampler uses seed 42")
        if world * self.batch_per_rank * self.updates > 28_800_000:
            raise ValueError("Run exceeds the reference draw stream")

    def lr(self, completed, world):
        # Preserve interpolation of the original 1,152-example schedule.
        def at(n):
            if n < 125:
                return self.peak_lr * (n + 1) / 125
            if n <= 20000:
                fraction = (n - 125) / 19875
                return 3e-7 + (self.peak_lr - 3e-7) * 0.5 * (1 + math.cos(math.pi * fraction))
            fraction = (n - 20000) / 5000
            return 1e-7 + (3e-7 - 1e-7) * 0.5 * (1 + math.cos(math.pi * fraction))

        pos = completed * self.batch_per_rank * world / 1152
        n = math.floor(pos)
        fraction = pos - n
        lr = at(n) if not fraction else at(n) * (1 - fraction) + at(n + 1) * fraction
        # Preserve the rounding of the original LambdaLR multiplier.
        return self.peak_lr * (lr / self.peak_lr) if self.peak_lr else lr

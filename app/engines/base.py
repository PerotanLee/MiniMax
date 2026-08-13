from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PIL import Image

ProgressFn = Callable[[float, str], None]


@dataclass
class GenerateRequest:
    mode: str  # t2v, i2v, fl2v, ref2v, t2i
    prompt: str
    negative_prompt: str = ""
    duration: float = 5.0
    aspect_ratio: str = "16:9"
    seed: int | None = None
    steps: int | None = None
    image: Image.Image | None = None
    last_image: Image.Image | None = None
    references: list[Path] = field(default_factory=list)


@dataclass
class GenerateResult:
    engine: str
    kind: str  # image | video
    output_path: Path
    preview_path: Path | None = None
    width: int = 0
    height: int = 0
    duration: float | None = None
    seed: int | None = None
    note: str = ""
    extras: dict = field(default_factory=dict)


class Engine(ABC):
    name: str

    @abstractmethod
    def generate(self, req: GenerateRequest, progress: ProgressFn) -> GenerateResult:
        raise NotImplementedError

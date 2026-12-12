"""Shared immutable observations. No tracker state or file access here."""
from __future__ import annotations
from dataclasses import dataclass

BBox = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class Box:
    x: float
    y: float
    z: float
    yaw: float
    l: float
    w: float
    h: float


@dataclass(frozen=True, slots=True)
class Detection:
    frame: int
    row: int
    box: Box
    score: float
    bbox: BBox = (0., 0., 0., 0.)
    alpha: float = 0.


@dataclass(frozen=True, slots=True)
class GT:
    frame: int
    tid: int
    kind: str
    trunc: float
    occ: int
    bbox: BBox
    box: Box | None
    alpha: float = 0.


@dataclass(frozen=True, slots=True)
class View:
    id: int
    box: Box
    row: int | None
    state: str
    missed: int
    hits: int
    predicted: Box | None = None

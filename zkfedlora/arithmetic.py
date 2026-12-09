"""Exact signed fixed-point operations for the CPU reference."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True, slots=True)
class Matrix:
    rows: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        rows = tuple(tuple(row) for row in self.rows)
        if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("expected a nonempty rectangular matrix")
        if any(type(value) is not int for row in rows for value in row):
            raise TypeError("matrix entries must be integers")
        object.__setattr__(self, "rows", rows)

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.rows), len(self.rows[0])

    def map(self, function: Callable[[int], int]) -> "Matrix":
        return Matrix(tuple(tuple(map(function, row)) for row in self.rows))

    def transpose(self) -> "Matrix":
        return Matrix(tuple(zip(*self.rows, strict=True)))

    def matmul(self, other: "Matrix") -> "Matrix":
        if self.shape[1] != other.shape[0]:
            raise ValueError("incompatible matrix dimensions")
        columns = other.transpose().rows
        return Matrix(tuple(
            tuple(sum(a * b for a, b in zip(row, column, strict=True)) for column in columns)
            for row in self.rows
        ))

    def add(self, other: "Matrix") -> "Matrix":
        if self.shape != other.shape:
            raise ValueError("cannot add matrices of different shapes")
        return Matrix(tuple(
            tuple(a + b for a, b in zip(left, right, strict=True))
            for left, right in zip(self.rows, other.rows, strict=True)
        ))

    def checked(self, bits: int) -> "Matrix":
        limit = 1 << (bits - 1)
        if any(not -limit <= value < limit for row in self.rows for value in row):
            raise OverflowError(f"matrix entry outside signed {bits}-bit range")
        return self


def centered_divmod(value: int, scale: int) -> tuple[int, int]:
    """Return q, r with value = scale*q + r; ties round toward positive infinity."""
    if scale <= 0:
        raise ValueError("scale must be positive")
    half = scale // 2
    quotient, remainder = divmod(value + half, scale)
    return quotient, remainder - half


@dataclass(frozen=True, slots=True)
class StepConfig:
    fraction_bits: int = 16
    learning_rate_q: int = 1024
    value_bits: int = 32
    accumulator_bits: int = 120

    def __post_init__(self) -> None:
        fields = (self.fraction_bits, self.learning_rate_q, self.value_bits, self.accumulator_bits)
        if any(type(value) is not int for value in fields):
            raise TypeError("configuration values must be integers")
        if not 1 <= self.fraction_bits <= 30:
            raise ValueError("fraction_bits must be in [1, 30]")
        if not self.fraction_bits + 2 <= self.value_bits <= 63:
            raise ValueError("value_bits cannot represent the configured fixed-point scale")
        if not max(self.value_bits, 2 * self.fraction_bits + 2) <= self.accumulator_bits <= 120:
            raise ValueError("accumulator_bits incompatible with the configured scale")
        if not 0 < self.learning_rate_q <= self.scale:
            raise ValueError("learning_rate_q must be in (0, scale]")

    @property
    def scale(self) -> int:
        return 1 << self.fraction_bits

    def rescale(self, matrix: Matrix, divisor: int) -> Matrix:
        matrix.checked(self.accumulator_bits)
        return matrix.map(lambda value: centered_divmod(value, divisor)[0]).checked(self.value_bits)


"""Versioned step encoding and cleartext replay for reference tests."""

import hashlib
import struct
from dataclasses import dataclass

from .arithmetic import Matrix, StepConfig
from .layer import Adapter, low_rank_step


def _hash(domain: bytes, *parts: bytes) -> bytes:
    hasher = hashlib.sha256(b"zkfedlora/" + domain + b"/v1\0")
    for part in parts:
        hasher.update(struct.pack("<Q", len(part)))
        hasher.update(part)
    return hasher.digest()


def _digest(value: bytes) -> bytes:
    if type(value) is not bytes or len(value) != 32:
        raise ValueError("expected 32 bytes")
    return value


def _identifier(value: int) -> int:
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError("expected an unsigned 64-bit identifier")
    return value


def _matrix(matrix: Matrix) -> bytes:
    shape = struct.pack("<QQ", *matrix.shape)
    values = (value for row in matrix.rows for value in row)
    return shape + b"".join(struct.pack("<q", value) for value in values)


def adapter_digest(adapter: Adapter) -> bytes:
    return _hash(b"adapter", _matrix(adapter.a), _matrix(adapter.b))


@dataclass(frozen=True, slots=True)
class StepContext:
    run_id: bytes
    round_id: int
    client_id: int
    step_index: int
    parent_state: bytes

    def __post_init__(self) -> None:
        _digest(self.run_id)
        _digest(self.parent_state)
        for value in (self.round_id, self.client_id, self.step_index):
            _identifier(value)

    def encode(self) -> bytes:
        identifiers = struct.pack("<QQQ", self.round_id, self.client_id, self.step_index)
        return self.run_id + identifiers + self.parent_state


@dataclass(frozen=True, slots=True)
class StepStatement:
    context: StepContext
    config_digest: bytes
    base_digest: bytes
    start_adapter_digest: bytes
    input_commitment: bytes
    final_adapter_digest: bytes

    def __post_init__(self) -> None:
        for value in (
            self.config_digest, self.base_digest, self.start_adapter_digest,
            self.input_commitment, self.final_adapter_digest,
        ):
            _digest(value)

    def to_bytes(self) -> bytes:
        return b"zkfedlora/projection-sgd/v1\0" + self.context.encode() + b"".join((
            self.config_digest, self.base_digest, self.start_adapter_digest,
            self.input_commitment, self.final_adapter_digest,
        ))

    def digest(self) -> bytes:
        return _hash(b"step-statement", self.to_bytes())


def describe_step(
    context: StepContext,
    config: StepConfig,
    base: Matrix,
    initial: Adapter,
    x: Matrix,
    g: Matrix,
    salt: bytes,
    submitted: Adapter,
) -> StepStatement:
    encoded_config = struct.pack(
        "<BBBQ", config.fraction_bits, config.value_bits, config.accumulator_bits,
        config.learning_rate_q,
    )
    return StepStatement(
        context,
        _hash(b"unit-scale-centered-sgd", encoded_config),
        _hash(b"base-projection", _matrix(base)),
        adapter_digest(initial),
        _hash(b"projection-inputs", _digest(salt), _matrix(x), _matrix(g)),
        adapter_digest(submitted),
    )


def replay_step(
    expected: StepStatement,
    active_context: StepContext,
    config: StepConfig,
    base: Matrix,
    initial: Adapter,
    x: Matrix,
    g: Matrix,
    salt: bytes,
    submitted: Adapter,
) -> bool:
    """Check an authorized context and recompute using the cleartext witness."""
    if expected.context != active_context:
        return False
    try:
        actual = describe_step(active_context, config, base, initial, x, g, salt, submitted)
        if expected != actual:
            return False
        return low_rank_step(config, base, initial, x, g).result.updated == submitted
    except (OverflowError, ValueError, TypeError, struct.error):
        return False


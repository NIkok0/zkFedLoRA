"""One LoRA projection with a supplied loss adjoint and a deterministic SGD step."""

from dataclasses import dataclass

from .arithmetic import Matrix, StepConfig


@dataclass(frozen=True, slots=True)
class Adapter:
    a: Matrix  # rank × output width
    b: Matrix  # input width × rank


@dataclass(frozen=True, slots=True)
class LayerValues:
    forward: Matrix
    grad_a: Matrix
    grad_b: Matrix
    grad_x: Matrix


@dataclass(frozen=True, slots=True)
class StepResult:
    values: LayerValues
    updated: Adapter


@dataclass(frozen=True, slots=True)
class LowRankTrace:
    u_raw: Matrix
    v_raw: Matrix
    raw: LayerValues
    result: StepResult


def _validate(config: StepConfig, base: Matrix, adapter: Adapter, x: Matrix, g: Matrix) -> None:
    input_width, output_width = base.shape
    rows = x.shape[0]
    rank = adapter.a.shape[0]
    if (
        x.shape != (rows, input_width)
        or g.shape != (rows, output_width)
        or adapter.a.shape != (rank, output_width)
        or adapter.b.shape != (input_width, rank)
    ):
        raise ValueError("incompatible LoRA projection shapes")
    for matrix in (base, adapter.a, adapter.b, x, g):
        matrix.checked(config.value_bits)

    def magnitude(matrix: Matrix) -> int:
        return max(abs(value) for row in matrix.rows for value in row)

    base_bound, a_bound, b_bound, x_bound, g_bound = map(
        magnitude, (base, adapter.a, adapter.b, x, g)
    )
    weight_bound = config.scale * base_bound + rank * b_bound * a_bound
    grad_weight_bound = rows * x_bound * g_bound
    # One conservative domain for both schedules, including partial dot products.
    bound = max(
        weight_bound,
        grad_weight_bound,
        input_width * x_bound * b_bound,
        output_width * g_bound * a_bound,
        input_width * x_bound * weight_bound,
        output_width * g_bound * weight_bound,
        input_width * b_bound * grad_weight_bound,
        output_width * a_bound * grad_weight_bound,
    )
    if bound >= 1 << (config.accumulator_bits - 1):
        raise OverflowError("projection exceeds the common accumulator bound")


def _finish(config: StepConfig, adapter: Adapter, raw: LayerValues) -> StepResult:
    divisor = config.scale ** 2
    values = LayerValues(
        config.rescale(raw.forward, divisor),
        config.rescale(raw.grad_a, divisor),
        config.rescale(raw.grad_b, divisor),
        config.rescale(raw.grad_x, divisor),
    )

    def update(weight: Matrix, gradient: Matrix) -> Matrix:
        product = gradient.map(lambda value: value * config.learning_rate_q)
        delta = config.rescale(product, config.scale)
        return weight.add(delta.map(lambda value: -value)).checked(config.value_bits)

    updated = Adapter(update(adapter.a, values.grad_a), update(adapter.b, values.grad_b))
    return StepResult(values, updated)


def dense_step(config: StepConfig, base: Matrix, adapter: Adapter, x: Matrix, g: Matrix) -> StepResult:
    """Dense control, materializing both BA and the gradient with respect to W."""
    _validate(config, base, adapter, x, g)
    bits = config.accumulator_bits
    base_raw = base.map(lambda value: value * config.scale).checked(bits)
    delta_raw = adapter.b.matmul(adapter.a).checked(bits)
    weight_raw = base_raw.add(delta_raw).checked(bits)
    grad_weight_raw = x.transpose().matmul(g).checked(bits)
    raw = LayerValues(
        x.matmul(weight_raw),
        adapter.b.transpose().matmul(grad_weight_raw),
        grad_weight_raw.matmul(adapter.a.transpose()),
        g.matmul(weight_raw.transpose()),
    )
    return _finish(config, adapter, raw)


def low_rank_step(
    config: StepConfig, base: Matrix, adapter: Adapter, x: Matrix, g: Matrix
) -> LowRankTrace:
    """Generate the shared low-rank intermediates at scale S²."""
    _validate(config, base, adapter, x, g)
    bits = config.accumulator_bits
    u_raw = x.matmul(adapter.b).checked(bits)
    v_raw = g.matmul(adapter.a.transpose()).checked(bits)
    base_forward = x.matmul(base).map(lambda value: value * config.scale).checked(bits)
    base_grad_x = g.matmul(base.transpose()).map(lambda value: value * config.scale).checked(bits)
    lora_forward = u_raw.matmul(adapter.a).checked(bits)
    lora_grad_x = v_raw.matmul(adapter.b.transpose()).checked(bits)
    raw = LayerValues(
        base_forward.add(lora_forward).checked(bits),
        u_raw.transpose().matmul(g).checked(bits),
        x.transpose().matmul(v_raw).checked(bits),
        base_grad_x.add(lora_grad_x).checked(bits),
    )
    return LowRankTrace(u_raw, v_raw, raw, _finish(config, adapter, raw))


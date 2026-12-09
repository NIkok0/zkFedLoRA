"""Run a deterministic synthetic projection, with no external dependencies."""

from .arithmetic import Matrix, StepConfig
from .layer import Adapter, dense_step, low_rank_step
from .statement import StepContext, describe_step, replay_step


def synthetic_inputs() -> tuple[StepConfig, Matrix, Adapter, Matrix, Matrix, StepContext, bytes]:
    config = StepConfig()
    x = Matrix(((24_000, 8_000, -18_000), (16_000, -55_000, 30_000)))
    g = Matrix(((40_000, -35_000, 18_000, 15_000), (12_000, 61_000, 20_000, -34_000)))
    base = Matrix((
        (44_000, -5_000, 90_000, 1_200),
        (12_000, 1_500, -39_000, 8_000),
        (65_000, 2_000, 4_000, -10_000),
    ))
    adapter = Adapter(
        Matrix(((27_000, 20_000, -19_000, 8_000),)),
        Matrix(((16_000,), (-21_000,), (47_000,))),
    )
    context = StepContext(bytes(range(32)), 1, 7, 0, b"p" * 32)
    # Deterministic salt for a public fixture; private inputs require a fresh random salt.
    salt = b"f" * 32
    return config, base, adapter, x, g, context, salt


def main() -> None:
    config, base, adapter, x, g, context, salt = synthetic_inputs()
    trace = low_rank_step(config, base, adapter, x, g)
    if trace.result != dense_step(config, base, adapter, x, g):
        raise RuntimeError("reference paths diverged")
    final = trace.result.updated
    statement = describe_step(context, config, base, adapter, x, g, salt, final)
    if not replay_step(statement, context, config, base, adapter, x, g, salt, final):
        raise RuntimeError("reference replay failed")
    print("Dense and low-rank Q16 results match (forward, three gradients, SGD).")
    print(f"Shared raw shapes: U={trace.u_raw.shape}, V={trace.v_raw.shape}")
    print(f"Step digest: {statement.digest().hex()}")
    print("Cleartext reference replay passed.")


if __name__ == "__main__":
    main()


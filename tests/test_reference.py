from dataclasses import replace
from random import Random
from unittest import TestCase

from zkfedlora.arithmetic import Matrix, StepConfig, centered_divmod
from zkfedlora.layer import Adapter, dense_step, low_rank_step
from zkfedlora.statement import StepContext, adapter_digest, describe_step, replay_step


def scalar(value: int) -> Matrix:
    return Matrix(((value,),))


class ProjectionTests(TestCase):
    def test_hand_computed_step_and_rounding_boundary(self):
        config = StepConfig(fraction_bits=4, learning_rate_q=16)
        initial = Adapter(scalar(32), scalar(16))
        base, x, g = scalar(-16), scalar(8), scalar(1)
        trace = low_rank_step(config, base, initial, x, g)
        result = trace.result
        self.assertEqual(trace.u_raw, scalar(128))
        self.assertEqual(trace.v_raw, scalar(32))
        self.assertEqual(result.values.forward, scalar(8))
        self.assertEqual(result.values.grad_a, scalar(1))
        self.assertEqual(result.values.grad_b, scalar(1))
        self.assertEqual(result.values.grad_x, scalar(1))
        self.assertEqual(result.updated, Adapter(scalar(31), scalar(15)))
        self.assertEqual(dense_step(config, base, initial, x, g), result)

        # Quantizing XᵀG first yields 1, then multiplying by A gives 2.
        early_round = centered_divmod(8 * 1, 16)[0]
        self.assertEqual(centered_divmod(early_round * 32, 16)[0], 2)

    def test_signed_rounding_witness(self):
        for divisor in (16, 256):
            half = divisor // 2
            self.assertEqual(centered_divmod(-half, divisor), (0, -half))
            self.assertEqual(centered_divmod(half, divisor), (1, -half))
            for value in range(-2 * divisor, 2 * divisor):
                quotient, remainder = centered_divmod(value, divisor)
                self.assertEqual(value, divisor * quotient + remainder)
                self.assertTrue(-half <= remainder < half)

    def test_dense_and_low_rank_match_with_rectangular_inputs(self):
        rng = Random(7)
        config = StepConfig()

        def matrix(rows, cols):
            return Matrix(tuple(
                tuple(rng.randrange(-2 * config.scale, 2 * config.scale) for _ in range(cols))
                for _ in range(rows)
            ))

        for trial in range(48):
            rows, input_width, output_width, rank = (rng.randint(1, 7) for _ in range(4))
            with self.subTest(trial=trial, shape=(rows, input_width, output_width, rank)):
                base = matrix(input_width, output_width)
                initial = Adapter(matrix(rank, output_width), matrix(input_width, rank))
                x = matrix(rows, input_width)
                g = matrix(rows, output_width)
                trace = low_rank_step(config, base, initial, x, g)
                self.assertEqual(trace.u_raw.shape, (rows, rank))
                self.assertEqual(trace.v_raw.shape, (rows, rank))
                self.assertEqual(trace.result, dense_step(config, base, initial, x, g))

    def test_rejects_bad_shapes_and_common_overflow(self):
        config = StepConfig(fraction_bits=2, learning_rate_q=1, value_bits=5, accumulator_bits=6)
        adapter = Adapter(scalar(2), scalar(2))
        for step in (low_rank_step, dense_step):
            with self.assertRaises(ValueError):
                step(config, scalar(0), adapter, Matrix(((1, 1),)), scalar(0))
            with self.assertRaisesRegex(OverflowError, "common accumulator bound"):
                step(config, scalar(0), adapter, scalar(15), scalar(0))
            with self.assertRaisesRegex(OverflowError, "signed 5-bit"):
                step(config, scalar(0), adapter, scalar(16), scalar(0))


class StatementTests(TestCase):
    def setUp(self):
        self.config = StepConfig(fraction_bits=4, learning_rate_q=16)
        self.base, self.x, self.g = scalar(-16), scalar(8), scalar(1)
        self.initial = Adapter(scalar(32), scalar(16))
        self.final = low_rank_step(self.config, self.base, self.initial, self.x, self.g).result.updated
        self.context = StepContext(b"r" * 32, 3, 5, 0, b"p" * 32)
        self.inputs = {
            "active_context": self.context,
            "config": self.config,
            "base": self.base,
            "initial": self.initial,
            "x": self.x,
            "g": self.g,
            "salt": b"s" * 32,
            "submitted": self.final,
        }
        self.statement = self.describe(self.inputs)

    def describe(self, values):
        values = dict(values)
        return describe_step(context=values.pop("active_context"), **values)

    def test_canonical_shape_and_factor_binding(self):
        row, column = Matrix(((1, 2),)), Matrix(((1,), (2,)))
        self.assertNotEqual(adapter_digest(Adapter(row, row)), adapter_digest(Adapter(column, row)))
        self.assertNotEqual(adapter_digest(Adapter(row, column)), adapter_digest(Adapter(column, row)))
        self.assertEqual(self.statement.to_bytes(), self.describe(self.inputs).to_bytes())
        self.assertTrue(replay_step(self.statement, **self.inputs))

    def test_rejects_context_and_witness_tampering(self):
        changes = (
            ("active_context", replace(self.context, round_id=4)),
            ("active_context", replace(self.context, client_id=6)),
            ("active_context", replace(self.context, parent_state=b"q" * 32)),
            ("config", replace(self.config, learning_rate_q=15)),
            ("base", scalar(-17)),
            ("initial", Adapter(scalar(30), scalar(16))),
            ("x", scalar(9)),
            ("g", scalar(2)),
            ("salt", b"t" * 32),
            ("submitted", self.initial),
        )
        for field, replacement in changes:
            with self.subTest(field=field, replacement=replacement):
                self.assertFalse(replay_step(
                    self.statement, **{**self.inputs, field: replacement}
                ))

    def test_matching_digest_does_not_accept_invalid_sgd_result(self):
        forged = {**self.inputs, "submitted": self.initial}
        self.assertFalse(replay_step(self.describe(forged), **forged))


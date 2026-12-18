"""Check the public/private boundary without a model or a Go toolchain."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from zkfedlora.arithmetic import Matrix, StepConfig
from zkfedlora.layer import Adapter, low_rank_step
from zkfedlora.statement import StepContext
from zkfedlora.tinystories_joint_projection_audit import proof_observer


class ProjectionStagingTests(TestCase):
    def test_step_binding_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            layer, run, parent = "v_proj", "ab" * 32, "cd" * 32
            value = Matrix(((23,),))
            start = Adapter(value, value)
            result = low_rank_step(StepConfig(), value, start, value, value).result
            tasks, calls = [], []
            observe = proof_observer(root, {layer: root / "round"}, {layer: {"parent_state": parent}},
                                     {layer: value}, run, 3, 27602, lambda *args: calls.append(args), tasks)
            step = (layer, 7, 1, 1.5, start, value, value, result)
            observe(*step)
            statement, witness, bundle, row = tasks[0]
            ctx = witness.with_name("context.bin")
            self.assertEqual(ctx.read_bytes(), StepContext(bytes.fromhex(run), 3, 7, 1, bytes.fromhex(parent)).encode())
            self.assertEqual(calls, [(layer, "projection-statement", ctx, witness, statement)])
            self.assertTrue(witness.is_file() and witness.is_relative_to(root / "private"))
            self.assertEqual(statement.parent, root / "round/submissions/client-7/step-1")
            self.assertEqual(bundle.parent, statement.parent)
            self.assertEqual(row["layer"], layer)
            with self.assertRaises(FileExistsError):
                observe(*step)
            self.assertEqual(len(tasks), 1)

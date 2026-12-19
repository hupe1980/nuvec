"""Offline checks for the Chronos-2 embedding fixture."""

import tempfile
import unittest
from pathlib import Path

import chronos_patch as patch
import numpy as np


class PatchTests(unittest.TestCase):
    def test_patch_channels(self):
        rows = patch.patches()
        self.assertEqual(rows.shape, (208, 48))
        self.assertEqual(rows.dtype, np.float32)
        self.assertTrue(np.isfinite(rows).all())
        groups = rows.reshape(2, 2, 52, 48)
        for target, weather in groups:
            np.testing.assert_array_equal(
                target[:, :16].flatten(), np.arange(-672, 160) / 8192
            )
            observed = target[:, 32:].flatten()
            self.assertEqual(observed.sum(), 666)
            np.testing.assert_array_equal(observed[130:136], 0)
            np.testing.assert_array_equal(target[42:, 16:], 0)
            np.testing.assert_array_equal(weather[42:, 32:].flatten()[:152], 1)
            np.testing.assert_array_equal(weather[-1, -8:], 0)
        np.testing.assert_array_equal(groups[0, 1], groups[1, 1])
        self.assertFalse(np.array_equal(groups[0, 0], groups[1, 0]))

    def test_split_preserves_series_and_time(self):
        batch = patch.patches()
        (joint,) = patch.batches(batch, False)
        self.assertIs(joint, batch)
        history, future = patch.batches(batch, True)
        self.assertEqual(history.shape, (168, 48))
        self.assertEqual(future.shape, (40, 48))
        self.assertTrue(np.all(history[:, :16] < 0))
        self.assertTrue(np.all(future[:, :16] >= 0))
        # Tag every result with its original row index so group swaps cannot hide.
        rows = np.broadcast_to(np.arange(208).reshape(4, 52, 1), (4, 52, 768))
        outputs = [part.reshape(-1, 768) for part in (rows[:, :42], rows[:, 42:])]
        np.testing.assert_array_equal(patch.restore(outputs), rows.reshape(208, 768))
        self.assertIs(patch.restore([joint]), joint)

    def test_register_and_projection_order(self):
        rows = np.zeros((208, 768))
        rows[:, 0] = np.arange(208)
        rows[:, 1] = 100
        token = np.zeros(768)
        token[0] = -1
        scale = np.ones(768)
        scale[0] = 2
        q = np.eye(768, 1)
        result = patch.reference_qkv(rows, [token, scale, q, 2 * q, 3 * q])
        self.assertEqual(result.shape, (3, 4, 53, 1))
        tags = np.arange(208).reshape(4, 52)
        normalized = 2 * tags / np.sqrt((tags**2 + 10000) / 768 + 1e-6)
        expected = np.insert(normalized, 42, -2 / np.sqrt(1 / 768 + 1e-6), axis=1)
        for i, projection in enumerate(result, start=1):
            np.testing.assert_allclose(projection[..., 0], i * expected)

    def test_time_attention_is_bidirectional_and_series_local(self):
        # Zero scores give the mean over every time step, including the register.
        rows = np.zeros((4, 52, 768))
        rows[:, -1, 0] = [1.0, -2.0, 3.0, -4.0]
        token = np.zeros(768)
        token[64] = 2.0
        identity = np.eye(768)
        zero = np.zeros_like(identity)
        weights = [token, np.ones(768), zero, zero, identity, identity]
        actual = patch.reference_qkv(rows, weights, attention=True)
        expected = np.insert(rows, 42, token, axis=1)
        normalized = expected / np.sqrt(
            np.mean(expected**2, axis=-1, keepdims=True) + 1e-6
        )
        np.testing.assert_allclose(
            actual, expected + normalized.mean(axis=1, keepdims=True), atol=1e-12
        )

    def test_group_attention_never_crosses_groups_or_time(self):
        rows = np.zeros((4, 53, 768))
        rows[1, 50, 0] = 3
        rows[3, 10, 64] = -4
        eye = np.eye(768)
        zero = np.zeros_like(eye)
        scale = np.ones(768)
        result = patch.reference_block(
            rows, [scale, zero, zero, eye, eye, scale, zero, eye]
        )
        normalized = rows / np.sqrt(np.mean(rows**2, axis=-1, keepdims=True) + 1e-6)
        np.testing.assert_allclose(
            result, rows + (normalized + normalized[[1, 0, 3, 2]]) / 2
        )
        with self.assertRaisesRegex(ValueError, "target"):
            patch.isolation(result, result)
        with self.assertRaisesRegex(ValueError, "group"):
            patch.isolation(result, result + 1)

    def test_weather_changes_only_first_covariate(self):
        original = patch.patches().reshape(4, 52, 48)
        changed = patch.patches("weather").reshape(4, 52, 48)
        np.testing.assert_array_equal(original[[0, 2, 3]], changed[[0, 2, 3]])
        np.testing.assert_array_equal(original[1, :42], changed[1, :42])
        self.assertFalse(np.array_equal(original[1, 42:], changed[1, 42:]))

    def test_block_weight_order(self):
        class Model:
            def get_tensor(self, name):
                return np.array([name])

        for index in range(12):
            prefix = f"encoder.block.{index}.layer."
            names = [x.item() for x in patch.block_weights(Model(), index)]
            self.assertEqual(len(names), 13)
            for i in range(2):
                start = prefix + str(i)
                self.assertEqual(names[5 * i], start + ".layer_norm.weight")
                self.assertEqual(
                    names[5 * i + 1 : 5 * i + 5],
                    [f"{start}.self_attention.{key}.weight" for key in "qkvo"],
                )
            self.assertEqual(
                names[10:],
                [
                    prefix + "2." + key + ".weight"
                    for key in ("layer_norm", "mlp.wi", "mlp.wo")
                ],
            )

    def test_reject_checkpoint_before_loading(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "model.safetensors"
            path.write_bytes(b"wrong revision")
            with self.assertRaisesRegex(ValueError, patch.REVISION):
                patch.weights(path, "block")

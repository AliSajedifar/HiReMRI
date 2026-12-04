"""Component contracts exercised with synthetic inputs from the extracted release."""

from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bimamba_codec.codec.cdf import Tables
from bimamba_codec.codec.limits import Budget
from bimamba_codec.codec.policy import reference
from bimamba_codec.codec.rans import encode
from bimamba_codec.codec.rans_decoder import decode


class ReleaseComponents(unittest.TestCase):
    def test_scalar_codec(self):
        symbols = (0, 1, 1, 0, 2, -1)
        indexes = (0,) * len(symbols)
        tables = Tables.checked([[0, 32768, 49152, 65536]], [0], [4], Budget())
        frame = encode(symbols, indexes, tables)
        result = decode(frame.payload, frame.tails, indexes, tables)
        self.assertEqual(result.symbols, symbols)
        self.assertEqual((result.payload_consumed, result.tails_consumed, frame.escapes), (5, 8, 2))

    def test_packaged_reference(self):
        self.assertEqual(reference()["abi"], "bimamba-phase3b-exact-reference-v1")

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_preprocessing(self):
        import numpy as np
        from bimamba_codec.data.normalization import inverse_normalization_cdhw, normalize_modalities_xyz
        from bimamba_codec.data.spatial import cdhw_to_modalities_xyz, modalities_xyz_to_cdhw, pad_cdhw, unpad_cdhw

        pattern = np.zeros((2, 3, 4), dtype=np.float32)
        pattern[1, 0, 2], pattern[0, 2, 3] = 1, -1
        scales = (1, 2, 4, 8)
        inputs = tuple(pattern * np.float32(scale) for scale in scales)
        norm = normalize_modalities_xyz(inputs)
        self.assertEqual(norm.metadata.scales, scales)
        mapped, axes = modalities_xyz_to_cdhw(norm.modalities_xyz)
        self.assertEqual(mapped.shape, (4, 4, 3, 2))
        np.testing.assert_array_equal(mapped[:, 2, 0, 1], np.ones(4))
        padded = pad_cdhw(mapped, 32)
        self.assertEqual(padded.tensor_cdhw.shape, (4, 32, 32, 32))
        self.assertEqual(np.count_nonzero(padded.tensor_cdhw), 8)
        cropped = unpad_cdhw(padded.tensor_cdhw, padded.metadata)
        restored = cdhw_to_modalities_xyz(inverse_normalization_cdhw(cropped, norm.metadata), axes)
        for actual, expected in zip(restored, inputs, strict=True):
            np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(find_spec("torch"), "requires PyTorch")
    def test_residual_interfaces(self):
        import torch
        from clarity1.model import shuffle3d, unshuffle3d
        from side2_detail200.core import Side2Core, Side2Decoder
        from side4_pilot.core import Side4Core, Side4Decoder

        phases = torch.arange(8, device="cpu").reshape(1, 8, 1, 1, 1)
        block = shuffle3d(phases)
        self.assertEqual(block.tolist(), [[[[[0, 1], [2, 3]], [[4, 5], [6, 7]]]]])
        self.assertTrue(torch.equal(unshuffle3d(block), phases))
        # Meta tensors propagate shapes without allocating learned parameter values.
        with torch.device("meta"):
            residual = torch.empty(1, 4, 8, 12, 16, dtype=torch.float32)
            side2 = Side2Core().encode_residual(residual)
            side4 = Side4Core().encode_residual(residual)
            self.assertEqual(tuple(side2.shape), (1, 16, 4, 6, 8))
            self.assertEqual(tuple(side4.shape), (1, 16, 2, 3, 4))
            self.assertEqual(Side2Decoder()(side2).shape, residual.shape)
            self.assertEqual(Side4Decoder().decode_correction(side4).shape, residual.shape)


if __name__ == "__main__":
    unittest.main(verbosity=2)

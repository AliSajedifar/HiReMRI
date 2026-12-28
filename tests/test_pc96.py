"""CPU contract tests for the installed PC96 package. No source volumes required."""

import hashlib
import unittest

import numpy as np


class WireTests(unittest.TestCase):
    def test_entropy_tails_and_consumption(self):
        from hiremri.native import Tables

        table = Tables.frequencies(np.full((1, 256), 256))
        x = np.array([-130, -128, -127, 0, 127, 128, 131], np.int32)
        rows = np.zeros_like(x)
        payload, tails = table.encode(x, rows)
        self.assertEqual(list(np.frombuffer(tails, "<u4")), [5, 1, 0, 6])
        self.assertTrue(np.array_equal(table.decode(payload, tails, rows), x))
        for p, t in [
            (payload[:-1], tails),
            (payload + b"\0", tails),
            (payload, tails[:-4]),
            (payload, tails + bytes(4)),
        ]:
            with self.assertRaises(ValueError):
                table.decode(p, t, rows)

    def test_support(self):
        from hiremri.native import mask_encode, mask_decode
        from hiremri.context import required_latents

        support = np.zeros((8, 12, 16), bool)
        support[1, 3, 7] = support[7, 11, 14] = True
        data = mask_encode(support)
        self.assertTrue(np.array_equal(mask_decode(data, support.shape), support))
        for candidate in (data[:-1], data + b"x", data[:8] + bytes(16) + data[24:]):
            with self.assertRaises(ValueError):
                mask_decode(candidate, support.shape)
        self.assertEqual(required_latents(support).shape, (2, 3, 4))

    def test_grouping_and_bins(self):
        from hiremri.profiles import Quantizer, select

        raw = b"S2Q1" + np.zeros(16, "<f4").tobytes() + np.ones(16, "<f4").tobytes()
        profile = Quantizer(raw, 33)
        y = np.array([-50, -49, -17, -16.5, 16.5, 17, 49, 50], np.float32)
        q = profile.hard(np.broadcast_to(y, (1, 16, 1, 1, len(y))))
        self.assertEqual(q[0, 0, 0, 0].tolist(), [-2, -1, -1, 0, 0, 1, 1, 2])
        self.assertTrue(
            np.array_equal(profile.decode(q), np.float32(33) * q.astype(np.float32))
        )
        u = np.array([-1.5, -0.49, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.25], np.float32)
        m, j, b = select(u, np.zeros_like(u))
        self.assertEqual(m.tolist(), [-2, 0, 0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(j.tolist(), [32] * len(j))
        self.assertEqual(b.tolist(), [3, 0, 1, 2, 3, 3, 1, 2, 3])

    def test_fractional_streams(self):
        from hiremri.native import Tables
        from hiremri.side2 import read_groups, decode_bins
        from hiremri.side2_encode import encode_pair

        class Book:
            fractional = [Tables.frequencies(np.full((1, 256), 256)) for _ in range(4)]

        x = np.array([4, 7, 10, -128, 130, 0, 0, -127, 127], np.int32)
        rows = np.zeros_like(x)
        classes = np.array([0, 2, 0, 1, 1, 0, 0, 0, 0], np.uint8)
        payload = encode_pair(0, 0, x, rows, classes, Book)
        counts = [len(x)] + [0] * 31
        streams = read_groups(payload, counts)[0][-1]
        self.assertEqual([s[0] for s in streams], [0, 1, 1, 2])
        self.assertTrue(
            np.array_equal(decode_bins(streams, rows, classes, Book.fractional), x)
        )
        with self.assertRaises(ValueError):
            read_groups(payload[:-1], counts)

    def test_bounded_envelopes(self):
        from hiremri.transport import GRAMMARS, WRAPPER, carrier, wrap

        for name, (plain, _, tag) in GRAMMARS.items():
            raw = plain + bytes(4096)
            packed = wrap(tag, raw)
            self.assertEqual(carrier(raw), (name, False, raw))
            self.assertEqual(carrier(packed), (name, True, raw))
            short = WRAPPER.pack(
                tag, 8, len(packed) - WRAPPER.size, hashlib.sha256(raw).digest()
            )
            for wrong in (packed[:-1], packed + b"x", short + packed[WRAPPER.size :]):
                with self.assertRaises(ValueError):
                    carrier(wrong)

    def test_aggregate(self):
        from hiremri.common import ROLES, SCALARS
        from hiremri.evaluation import aggregate

        def row(mse, ssim, size):
            metrics = {
                "full": {"mse": mse, "ssim": ssim},
                "support": {"mse": mse, "ssim": ssim},
            }
            return {
                "complete_bytes": size,
                "channels": {r: metrics for r in ROLES},
                **metrics,
            }

        summary = aggregate(
            [
                ("p", row(0.01, 0.9, 123)),
                ("p", row(0.19, 0.7, 234)),
                ("q", row(0.01, 0.5, 345)),
            ]
        )
        self.assertEqual(summary["full"]["mean_patient_psnr_db"], 15.0)
        self.assertEqual(summary["support"]["mean_patient_ssim"], 0.65)
        self.assertEqual(
            summary["bits_per_scalar"], 8 * (123 + 234 + 345) / (3 * SCALARS)
        )


if __name__ == "__main__":
    unittest.main()

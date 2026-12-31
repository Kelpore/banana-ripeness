"""Tes cepat: bobot termuat, bentuk keluaran benar, probabilitas valid."""
import os
import sys
import unittest

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import CLASSES, EVAL_TF, IMG_SIZE, load_model, predict_pil  # noqa: E402


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def test_classes(self):
        self.assertEqual(CLASSES, ['overripe', 'ripe', 'rotten', 'unripe'])

    def test_parameter_count_matches_report(self):
        # Jumlah parameter Exp 6B pada laporan: 2.228.996
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 2228996)

    def test_output_shape(self):
        x = torch.zeros(2, 3, IMG_SIZE, IMG_SIZE)
        with torch.no_grad():
            self.assertEqual(tuple(self.model(x).shape), (2, len(CLASSES)))

    def test_preprocessing_is_rgb_224(self):
        gray = Image.new('L', (416, 416), 128)
        t = EVAL_TF(gray)
        self.assertEqual(tuple(t.shape), (3, IMG_SIZE, IMG_SIZE))

    def test_probabilities_are_valid(self):
        label, probs = predict_pil(self.model, Image.new('RGB', (416, 416), (200, 180, 40)))
        self.assertIn(label, CLASSES)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=4)
        self.assertEqual(max(probs, key=probs.get), label)


if __name__ == '__main__':
    unittest.main()

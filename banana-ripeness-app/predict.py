#!/usr/bin/env python3
"""Prediksi kematangan pisang dari satu atau lebih file citra (CLI).

Contoh:
    python3 predict.py samples/unripe_1.jpg samples/ripe_1.jpg
"""
import argparse
import time

from model import LABEL_TEXT, load_model, predict_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('images', nargs='+', help='path file citra (jpg/png)')
    args = ap.parse_args()

    model = load_model()
    for path in args.images:
        t0 = time.perf_counter()
        label, probs = predict_path(model, path)
        ms = (time.perf_counter() - t0) * 1000
        print(f'{path}: {LABEL_TEXT[label]} ({label}) — {probs[label] * 100:.1f}% — {ms:.0f} ms')
        for cls, p in sorted(probs.items(), key=lambda kv: -kv[1]):
            print(f'    {cls:<9} {p * 100:6.2f}%')


if __name__ == '__main__':
    main()

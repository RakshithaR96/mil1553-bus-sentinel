"""Export the window model to ONNX, check parity with scikit-learn, and time inference.

    python -m bus_sentinel.bench [--out models/window_model.onnx]
"""

from __future__ import annotations

import argparse
import os
import platform
import time

import numpy as np

from .demo import build_attack_traffic
from .detect import WindowAnomalyDetector
from .edge import OnnxWindowScorer, export_window_model
from .traffic import TrafficGenerator


def _latency_us(fn, rows: np.ndarray, repeats: int) -> tuple[float, float]:
    timings = []
    for i in range(repeats):
        row = rows[i % len(rows)][np.newaxis, :]
        start = time.perf_counter_ns()
        fn(row)
        timings.append((time.perf_counter_ns() - start) / 1e3)
    return float(np.percentile(timings, 50)), float(np.percentile(timings, 99))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="models/window_model.onnx")
    parser.add_argument("--repeats", type=int, default=3000)
    args = parser.parse_args()

    detector = WindowAnomalyDetector().fit(TrafficGenerator(seed=1).generate(120.0))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    size = export_window_model(detector, args.out)
    scorer = OnnxWindowScorer(args.out)

    features, _ = detector.features(build_attack_traffic())
    ref_scores, _ = detector.score(build_attack_traffic())
    onnx_scores, onnx_flags = scorer(features)
    ref_flags = ref_scores > detector.threshold

    sk_p50, sk_p99 = _latency_us(
        lambda r: detector.index.kneighbors((r - detector.mean) / detector.std, n_neighbors=detector.k),
        features,
        args.repeats,
    )
    ort_p50, ort_p99 = _latency_us(scorer, features, args.repeats)

    print(f"Host: {platform.machine()}, {platform.processor() or platform.platform()}, 1 inference thread")
    print(f"Model: {args.out}, {size / 1024:.1f} KiB, {len(detector.train_scaled)} reference windows\n")
    print("| Check | Result |")
    print("|---|---|")
    print(f"| Max score difference vs scikit-learn | {np.max(np.abs(onnx_scores - ref_scores)):.2e} |")
    print(f"| Anomaly decisions identical | {bool(np.array_equal(onnx_flags, ref_flags))} ({len(ref_flags)} windows) |")
    print(f"| scikit-learn latency, 1 window (p50 / p99) | {sk_p50:.0f} / {sk_p99:.0f} us |")
    print(f"| ONNX Runtime latency, 1 window (p50 / p99) | {ort_p50:.0f} / {ort_p99:.0f} us |")


if __name__ == "__main__":
    main()

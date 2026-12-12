"""Bus monitor detectors.

Every detector is trained on clean traffic only (no attack examples) and then
raises alerts on new traffic. Rule-based detectors encode protocol knowledge;
the window anomaly model is an unsupervised k-nearest-neighbour novelty
detector over per-window statistics, small enough to run on an embedded
monitor.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .protocol import BusMessage

WINDOW_US = 100_000.0  # 100 ms analysis windows


@dataclass(frozen=True)
class Alert:
    t_us: float
    detector: str
    reason: str


def window_index(t_us: float) -> int:
    return int(t_us // WINDOW_US)


class ScheduleConformanceDetector:
    """Flags transfers that are not part of the learned bus schedule."""

    name = "schedule"

    def fit(self, messages: list[BusMessage]) -> ScheduleConformanceDetector:
        self.known_keys = {m.key for m in messages}
        return self

    def detect(self, messages: list[BusMessage]) -> list[Alert]:
        alerts = []
        for m in messages:
            if m.key not in self.known_keys:
                kind = "mode code" if m.cmd.is_mode_code else "unscheduled transfer"
                alerts.append(Alert(m.t_us, self.name, f"{kind} RT{m.cmd.rt} SA{m.cmd.sa}"))
            elif m.status is not None and m.status.rt != m.cmd.rt:
                alerts.append(
                    Alert(m.t_us, self.name, f"status from RT{m.status.rt}, expected RT{m.cmd.rt}")
                )
        return alerts


class FreshnessDetector:
    """Flags stale or duplicated data using the rolling counter in word 0."""

    name = "freshness"

    def fit(self, messages: list[BusMessage]) -> FreshnessDetector:
        self.known_keys = {m.key for m in messages}
        return self

    def detect(self, messages: list[BusMessage]) -> list[Alert]:
        alerts = []
        high_water: dict[tuple, int] = {}
        for m in messages:
            if not m.data or m.key not in self.known_keys:
                continue  # unknown transfers are the schedule detector's job
            counter = m.data[0]
            if m.key in high_water:
                delta = (counter - high_water[m.key]) & 0xFFFF
                if delta == 0 or delta > 0x8000:
                    alerts.append(Alert(m.t_us, self.name, f"stale counter on RT{m.cmd.rt} SA{m.cmd.sa}"))
                    continue
            high_water[m.key] = counter
        return alerts


class ResponseTimeDetector:
    """Flags responses whose timing does not match the device's learned profile."""

    name = "timing"

    def __init__(self, z_threshold: float = 6.0, min_std_us: float = 0.05) -> None:
        self.z_threshold = z_threshold
        self.min_std_us = min_std_us

    def fit(self, messages: list[BusMessage]) -> ResponseTimeDetector:
        samples = defaultdict(list)
        for m in messages:
            if m.response_us is not None:
                samples[m.cmd.rt].append(m.response_us)
        self.profile = {
            rt: (float(np.mean(v)), max(float(np.std(v)), self.min_std_us)) for rt, v in samples.items()
        }
        return self

    def zscore(self, m: BusMessage) -> float | None:
        if m.response_us is None or m.cmd.rt not in self.profile:
            return None
        mean, std = self.profile[m.cmd.rt]
        return (m.response_us - mean) / std

    def detect(self, messages: list[BusMessage]) -> list[Alert]:
        alerts = []
        for m in messages:
            z = self.zscore(m)
            if z is not None and abs(z) > self.z_threshold:
                alerts.append(Alert(m.t_us, self.name, f"RT{m.cmd.rt} response z={z:+.1f}"))
        return alerts


class RateDetector:
    """Flags windows where a transfer occurs more often than its schedule allows."""

    name = "rate"

    def __init__(self, tolerance: float = 1.5) -> None:
        self.tolerance = tolerance

    def fit(self, messages: list[BusMessage]) -> RateDetector:
        counts = Counter((window_index(m.t_us), m.key) for m in messages)
        self.max_per_window: dict[tuple, int] = defaultdict(int)
        for (_, key), n in counts.items():
            self.max_per_window[key] = max(self.max_per_window[key], n)
        return self

    def detect(self, messages: list[BusMessage]) -> list[Alert]:
        counts = Counter((window_index(m.t_us), m.key) for m in messages)
        alerts = []
        for (w, key), n in sorted(counts.items()):
            limit = self.max_per_window.get(key)
            if limit and n > limit * self.tolerance:
                alerts.append(
                    Alert(w * WINDOW_US, self.name, f"RT{key[0]} SA{key[2]}: {n} msgs/window, max {limit}")
                )
        return alerts


class WindowAnomalyDetector:
    """Unsupervised k-NN novelty detector over per-window traffic statistics.

    Features are standardised with floors on the standard deviation, because
    several of them are constant on clean traffic. A window is anomalous when
    its mean distance to the k nearest clean training windows exceeds the
    largest leave-one-out distance seen in training, times a margin. Unlike
    tree ensembles, a distance model still reacts to features that never
    varied during training.
    """

    name = "ml_window"
    feature_names = (
        "message_count",
        "bus_utilization",
        "response_z_mean",
        "response_z_max",
        "stale_counter_fraction",
        "novel_key_fraction",
    )
    std_floor = np.array([0.5, 0.005, 0.1, 0.5, 0.01, 0.01])

    def __init__(self, k: int = 5, margin: float = 1.5) -> None:
        self.k = k
        self.margin = margin

    def fit(self, messages: list[BusMessage]) -> WindowAnomalyDetector:
        self.timing = ResponseTimeDetector().fit(messages)
        self.freshness = FreshnessDetector().fit(messages)
        self.known_keys = {m.key for m in messages}
        features, _ = self.features(messages)
        self.mean = features.mean(axis=0)
        self.std = np.maximum(features.std(axis=0), self.std_floor)
        self.train_scaled = (features - self.mean) / self.std
        self.index = NearestNeighbors(n_neighbors=self.k + 1).fit(self.train_scaled)
        distances, _ = self.index.kneighbors(self.train_scaled)
        train_scores = distances[:, 1:].mean(axis=1)  # skip each window's distance to itself
        self.threshold = float(train_scores.max()) * self.margin
        return self

    def features(self, messages: list[BusMessage]) -> tuple[np.ndarray, list[int]]:
        windows: dict[int, list[BusMessage]] = defaultdict(list)
        for m in messages:
            windows[window_index(m.t_us)].append(m)
        stale = {a.t_us for a in self.freshness.detect(messages)}
        rows, ids = [], []
        for w in sorted(windows):
            msgs = windows[w]
            z = [abs(v) for v in (self.timing.zscore(m) for m in msgs) if v is not None]
            rows.append(
                [
                    len(msgs),
                    sum(m.duration_us for m in msgs) / WINDOW_US,
                    float(np.mean(z)) if z else 0.0,
                    float(np.max(z)) if z else 0.0,
                    sum(m.t_us in stale for m in msgs) / len(msgs),
                    sum(m.key not in self.known_keys for m in msgs) / len(msgs),
                ]
            )
            ids.append(w)
        return np.asarray(rows, dtype=float), ids

    def score(self, messages: list[BusMessage]) -> tuple[np.ndarray, list[int]]:
        features, ids = self.features(messages)
        distances, _ = self.index.kneighbors((features - self.mean) / self.std, n_neighbors=self.k)
        return distances.mean(axis=1), ids

    def detect(self, messages: list[BusMessage]) -> list[Alert]:
        scores, ids = self.score(messages)
        return [
            Alert(w * WINDOW_US, self.name, f"novelty score {s:.1f} > {self.threshold:.1f}")
            for w, s in zip(ids, scores)
            if s > self.threshold
        ]


def default_detectors() -> list:
    return [
        ScheduleConformanceDetector(),
        FreshnessDetector(),
        ResponseTimeDetector(),
        RateDetector(),
        WindowAnomalyDetector(),
    ]

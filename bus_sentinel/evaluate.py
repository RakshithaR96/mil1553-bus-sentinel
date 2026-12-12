"""Window-level evaluation of detector alerts against ground-truth labels."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .detect import Alert, window_index
from .protocol import BusMessage

ATTACK_TYPES = ("flood", "replay", "spoofed_response", "bc_impersonation")


@dataclass(frozen=True)
class DetectorScore:
    detector: str
    recall: dict[str, float]  # fraction of attack windows alerted, per attack type
    false_positive_windows: int
    clean_windows: int


def evaluate(messages: list[BusMessage], alerts: dict[str, list[Alert]]) -> list[DetectorScore]:
    labels: dict[int, set[str]] = defaultdict(set)
    for m in messages:
        w = window_index(m.t_us)
        labels[w]  # register every window that saw traffic
        if m.label != "normal":
            labels[w].add(m.label)
    attack_windows = {a: {w for w, ls in labels.items() if a in ls} for a in ATTACK_TYPES}
    clean = {w for w, ls in labels.items() if not ls}

    all_alerts = dict(alerts)
    all_alerts["combined"] = [a for group in alerts.values() for a in group]

    scores = []
    for name, group in all_alerts.items():
        alerted = {window_index(a.t_us) for a in group}
        recall = {
            a: (len(alerted & ws) / len(ws) if ws else float("nan")) for a, ws in attack_windows.items()
        }
        scores.append(DetectorScore(name, recall, len(alerted & clean), len(clean)))
    return scores


def to_markdown(scores: list[DetectorScore]) -> str:
    header = "| Detector | " + " | ".join(ATTACK_TYPES) + " | False alarms |"
    lines = [header, "|" + "---|" * (len(ATTACK_TYPES) + 2)]
    for s in scores:
        cells = " | ".join(f"{s.recall[a]:.0%}" for a in ATTACK_TYPES)
        lines.append(f"| {s.detector} | {cells} | {s.false_positive_windows} / {s.clean_windows} |")
    return "\n".join(lines)

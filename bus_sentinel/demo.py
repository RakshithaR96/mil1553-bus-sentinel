"""End-to-end demo: train on clean traffic, inject attacks, detect, evaluate.

    python -m bus_sentinel.demo [--plot docs/detection_timeline.png]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass

from .attacks import inject_bc_impersonation, inject_flood, inject_replay, inject_spoofed_responses
from .detect import WINDOW_US, Alert, default_detectors, window_index
from .evaluate import ATTACK_TYPES, evaluate, to_markdown
from .protocol import BusMessage
from .traffic import TrafficGenerator

SCENARIO = {
    "flood": (10.0, 2.0),
    "replay": (20.0, 5.0),
    "spoofed_response": (32.0, 5.0),
    "bc_impersonation": (45.0, 5.0),
}


@dataclass
class DemoResult:
    messages: list[BusMessage]
    alerts: dict[str, list[Alert]]


def build_attack_traffic(duration_s: float = 60.0, seed: int = 2) -> list[BusMessage]:
    messages = TrafficGenerator(seed=seed).generate(duration_s)
    messages = inject_flood(messages, *SCENARIO["flood"], seed=seed)
    messages = inject_replay(messages, *SCENARIO["replay"], rt=3, sa=2)
    messages = inject_spoofed_responses(messages, *SCENARIO["spoofed_response"], rt=1, seed=seed)
    messages = inject_bc_impersonation(messages, *SCENARIO["bc_impersonation"], seed=seed)
    return messages


def run(train_s: float = 120.0, test_s: float = 60.0) -> DemoResult:
    train = TrafficGenerator(seed=1).generate(train_s)
    test = build_attack_traffic(test_s)
    alerts = {}
    for detector in default_detectors():
        detector.fit(train)
        alerts[detector.name] = detector.detect(test)
    return DemoResult(test, alerts)


def plot(result: DemoResult, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "flood": "#d62728",
        "replay": "#9467bd",
        "spoofed_response": "#ff7f0e",
        "bc_impersonation": "#1f77b4",
    }
    utilization = defaultdict(float)
    for m in result.messages:
        utilization[window_index(m.t_us)] += m.duration_us / WINDOW_US
    windows = sorted(utilization)

    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=(11, 5.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]}
    )
    for ax in (ax_top, ax_bottom):
        for attack, (start, duration) in SCENARIO.items():
            ax.axvspan(start, start + duration, color=colors[attack], alpha=0.15, lw=0)

    ax_top.plot([w * WINDOW_US / 1e6 for w in windows], [utilization[w] * 100 for w in windows], color="#333")
    ax_top.set_ylabel("Bus utilization (%)")
    ax_top.set_ylim(0, max(utilization.values()) * 100 * 1.35)
    for attack, (start, duration) in SCENARIO.items():
        ax_top.text(start + duration / 2, 0.97, attack.replace("_", "\n"), transform=ax_top.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8, color=colors[attack])

    names = list(result.alerts)
    for row, name in enumerate(names):
        times = sorted({window_index(a.t_us) * WINDOW_US / 1e6 for a in result.alerts[name]})
        ax_bottom.scatter(times, [row] * len(times), marker="|", s=120, color="#333")
    ax_bottom.set_yticks(range(len(names)), names)
    ax_bottom.set_ylim(-0.6, len(names) - 0.4)
    ax_bottom.set_xlabel("Time (s)")
    ax_bottom.set_title("Alerts per detector (one tick per 100 ms window)", fontsize=10, loc="left")
    ax_top.set_title("Synthetic MIL-STD-1553B traffic with injected attacks", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", help="save a detection timeline PNG to this path")
    args = parser.parse_args()

    result = run()
    counts = {a: sum(m.label == a for m in result.messages) for a in ATTACK_TYPES}
    print(f"{len(result.messages)} messages, attack messages: {counts}\n")
    print(to_markdown(evaluate(result.messages, result.alerts)))
    if args.plot:
        plot(result, args.plot)
        print(f"\nplot saved to {args.plot}")


if __name__ == "__main__":
    main()

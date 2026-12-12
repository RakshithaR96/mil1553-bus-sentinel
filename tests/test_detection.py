import pytest

from bus_sentinel.attacks import (
    inject_bc_impersonation,
    inject_flood,
    inject_replay,
    inject_spoofed_responses,
)
from bus_sentinel.demo import run
from bus_sentinel.detect import (
    FreshnessDetector,
    RateDetector,
    ResponseTimeDetector,
    ScheduleConformanceDetector,
    WindowAnomalyDetector,
    default_detectors,
)
from bus_sentinel.evaluate import evaluate
from bus_sentinel.traffic import TrafficGenerator


@pytest.fixture(scope="module")
def train():
    return TrafficGenerator(seed=1).generate(60.0)


@pytest.fixture(scope="module")
def clean():
    return TrafficGenerator(seed=7).generate(20.0)


def test_attack_injection_does_not_modify_input(clean):
    before = list(clean)
    inject_flood(clean, 1.0, 1.0)
    inject_replay(clean, 8.0, 1.0, rt=3, sa=2)
    assert clean == before


@pytest.mark.parametrize("seed", [7, 11, 23])
def test_no_false_alarms_on_clean_traffic(train, seed):
    clean = TrafficGenerator(seed=seed).generate(20.0)
    for detector in default_detectors():
        assert detector.fit(train).detect(clean) == [], detector.name


@pytest.mark.parametrize(
    "inject,detector",
    [
        (lambda m: inject_flood(m, 5.0, 1.0), RateDetector()),
        (lambda m: inject_replay(m, 10.0, 2.0, rt=3, sa=2), FreshnessDetector()),
        (lambda m: inject_spoofed_responses(m, 5.0, 2.0, rt=1), ResponseTimeDetector()),
        (lambda m: inject_bc_impersonation(m, 5.0, 2.0), ScheduleConformanceDetector()),
    ],
)
def test_rule_detector_catches_its_attack(train, clean, inject, detector):
    assert detector.fit(train).detect(inject(clean))


@pytest.mark.parametrize(
    "inject",
    [
        lambda m: inject_flood(m, 5.0, 1.0),
        lambda m: inject_replay(m, 10.0, 2.0, rt=3, sa=2),
        lambda m: inject_spoofed_responses(m, 5.0, 2.0, rt=1),
        lambda m: inject_bc_impersonation(m, 5.0, 2.0),
    ],
)
def test_window_model_catches_every_attack(train, clean, inject):
    assert WindowAnomalyDetector().fit(train).detect(inject(clean))


def test_demo_scenario_is_fully_covered_without_false_alarms():
    result = run(train_s=60.0)
    combined = next(s for s in evaluate(result.messages, result.alerts) if s.detector == "combined")
    assert all(r == 1.0 for r in combined.recall.values())
    assert combined.false_positive_windows == 0

import numpy as np
import onnx
import pytest

from bus_sentinel.demo import build_attack_traffic
from bus_sentinel.detect import WindowAnomalyDetector
from bus_sentinel.edge import OnnxWindowScorer, build_window_model, export_window_model
from bus_sentinel.traffic import TrafficGenerator


@pytest.fixture(scope="module")
def detector():
    return WindowAnomalyDetector().fit(TrafficGenerator(seed=1).generate(60.0))


@pytest.fixture(scope="module")
def scorer(detector, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "window_model.onnx"
    export_window_model(detector, str(path))
    return OnnxWindowScorer(str(path))


def test_exported_model_is_valid(detector):
    model = build_window_model(detector)
    onnx.checker.check_model(model)
    assert [i.name for i in model.graph.input] == ["features"]
    assert [o.name for o in model.graph.output] == ["score", "is_anomaly"]


def test_onnx_scores_match_scikit_learn(detector, scorer):
    traffic = build_attack_traffic()
    features, _ = detector.features(traffic)
    ref_scores, _ = detector.score(traffic)
    scores, flags = scorer(features)
    np.testing.assert_allclose(scores, ref_scores, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(flags, ref_scores > detector.threshold)


def test_onnx_model_flags_attacks_but_not_clean_traffic(detector, scorer):
    clean, _ = detector.features(TrafficGenerator(seed=9).generate(10.0))
    attacked, _ = detector.features(build_attack_traffic())
    assert not scorer(clean)[1].any()
    assert scorer(attacked)[1].any()

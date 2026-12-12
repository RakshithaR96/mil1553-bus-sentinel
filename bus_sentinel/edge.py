"""Export the window novelty model to ONNX for edge deployment.

The k-NN model is written as a small hand-built ONNX graph instead of going
through a converter, so every operation is visible:

    features (N, 6)
      -> Sub(mean) -> Div(std)                 standardise
      -> Sub(training points) -> Mul -> Sum    squared distances, (N, M)
      -> Sqrt -> TopK(k, smallest) -> Mean     novelty score, (N,)
      -> Greater(threshold)                    anomaly flag, (N,)

The training windows are stored in the graph as a constant, so the exported
file is the whole model. Run it with ONNX Runtime on any target that has it.
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .detect import WindowAnomalyDetector

OPSET = 17


def build_window_model(detector: WindowAnomalyDetector) -> onnx.ModelProto:
    train = np.asarray(detector.train_scaled, dtype=np.float32)  # standardised training windows
    n_features = train.shape[1]

    initializers = [
        numpy_helper.from_array(detector.mean.astype(np.float32), "mean"),
        numpy_helper.from_array(detector.std.astype(np.float32), "std"),
        numpy_helper.from_array(train[np.newaxis, :, :], "train_points"),  # (1, M, F)
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axis_1"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "axis_2"),
        numpy_helper.from_array(np.array([detector.k], dtype=np.int64), "k"),
        numpy_helper.from_array(np.array(detector.threshold, dtype=np.float32), "threshold"),
    ]
    nodes = [
        helper.make_node("Sub", ["features", "mean"], ["centred"]),
        helper.make_node("Div", ["centred", "std"], ["scaled"]),
        helper.make_node("Unsqueeze", ["scaled", "axis_1"], ["scaled_3d"]),  # (N, 1, F)
        helper.make_node("Sub", ["scaled_3d", "train_points"], ["diff"]),  # (N, M, F)
        helper.make_node("Mul", ["diff", "diff"], ["squared"]),
        helper.make_node("ReduceSum", ["squared", "axis_2"], ["sq_dist"], keepdims=0),  # (N, M)
        helper.make_node("Sqrt", ["sq_dist"], ["dist"]),
        helper.make_node("TopK", ["dist", "k"], ["nearest", "nearest_idx"], axis=1, largest=0),
        helper.make_node("ReduceMean", ["nearest"], ["score_2d"], axes=[1], keepdims=0),
        helper.make_node("Identity", ["score_2d"], ["score"]),
        helper.make_node("Greater", ["score", "threshold"], ["is_anomaly"]),
    ]
    graph = helper.make_graph(
        nodes,
        "mil1553_window_novelty",
        inputs=[helper.make_tensor_value_info("features", TensorProto.FLOAT, ["N", n_features])],
        outputs=[
            helper.make_tensor_value_info("score", TensorProto.FLOAT, ["N"]),
            helper.make_tensor_value_info("is_anomaly", TensorProto.BOOL, ["N"]),
        ],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        producer_name="mil1553-bus-sentinel",
        doc_string="k-NN novelty detector over 100 ms bus traffic windows. Feature order: "
        + ", ".join(detector.feature_names),
    )
    model.ir_version = 9  # broadly supported by ONNX Runtime releases
    onnx.checker.check_model(model)
    return model


def export_window_model(detector: WindowAnomalyDetector, path: str) -> int:
    """Write the model to ``path`` and return the file size in bytes."""
    data = build_window_model(detector).SerializeToString()
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


class OnnxWindowScorer:
    """Scores window feature rows with ONNX Runtime."""

    def __init__(self, path_or_bytes) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # embedded monitors typically get one core
        self.session = ort.InferenceSession(path_or_bytes, options, providers=["CPUExecutionProvider"])

    def __call__(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        score, flag = self.session.run(None, {"features": np.asarray(features, dtype=np.float32)})
        return score, flag

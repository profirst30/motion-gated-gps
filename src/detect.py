"""Two motion detectors: an accelerometer-style threshold and a tiny INT8 CNN."""
import time
import numpy as np


def magnitude_std(x):
    """Standard deviation of |a| over each window, in g (what a wake-up threshold sees)."""
    return np.linalg.norm(x, axis=-1).std(axis=1)


def fit_threshold(feature, moving):
    """Threshold that maximises balanced accuracy on the training set."""
    cands = np.quantile(feature, np.linspace(0.01, 0.99, 197))
    def bacc(t):
        p = feature > t
        return (p[moving].mean() + (~p[~moving]).mean()) / 2
    return float(max(cands, key=bacc))


def build_cnn(n_steps, n_classes=3, seed=0):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    L = tf.keras.layers
    m = tf.keras.Sequential([
        L.Input((n_steps, 3)),
        L.Conv1D(8, 5, activation="relu"),
        L.MaxPooling1D(2),
        L.Conv1D(16, 5, activation="relu"),
        L.GlobalAveragePooling1D(),
        L.Dense(n_classes),
    ])
    m.compile("adam", tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    return m


def to_int8_tflite(model, x_repr):
    """Full-integer INT8 TFLite model (int8 input and output), as STEdgeAI expects."""
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([s[None]] for s in x_repr)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


class Int8Runner:
    """Runs the INT8 model one window at a time, like the node would."""

    def __init__(self, tflite_bytes):
        import tensorflow as tf
        self.it = tf.lite.Interpreter(model_content=tflite_bytes, num_threads=1)
        self.it.allocate_tensors()
        self.inp, self.out = self.it.get_input_details()[0], self.it.get_output_details()[0]

    def __call__(self, w):
        s, z = self.inp["quantization"]
        q = np.clip(np.round(w / s + z), -128, 127).astype(np.int8)
        self.it.set_tensor(self.inp["index"], q[None])
        self.it.invoke()
        return self.it.get_tensor(self.out["index"])[0]

    def predict(self, x):
        return np.array([int(np.argmax(self(w))) for w in x])

    def latency_us(self, w, n=2000):
        self(w)
        t = []
        for _ in range(n):
            t0 = time.perf_counter(); self(w); t.append(time.perf_counter() - t0)
        return float(np.median(t) * 1e6)

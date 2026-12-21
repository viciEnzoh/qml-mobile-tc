import math

import numpy as np
import pennylane as qml
import tensorflow as tf
from sklearn.decomposition import PCA
from tensorflow.keras.layers import (Input, Dense, Dropout, Flatten, Reshape, Conv1D, MaxPooling1D, Conv2D,
                                     MaxPooling2D, BatchNormalization, LSTM, Layer, LayerNormalization,
                                     MultiHeadAttention)
from tensorflow.keras.models import Model


ENCODERS = ["pca", "dense", "cnn1d", "cnn2d", "txformer", "cnnlstm"]
FEATURE_MAPS = ["ampe", "ange", "iqpe", "qaoae", "ringe", "wfe"]
ANSATZE = ["wel", "sel"]
MEASUREMENTS = ["pauli", "paulix2", "probs"]
CLASSICAL_ENCODERS = ["cnn1d", "cnn2d", "txformer", "cnnlstm"]

DEFAULT_N_LAYERS = {"wel": 1, "sel": 3}
QAOAE_N_LAYERS = 2

NAME_TOKENS = {
    "pca": "PCA", "dense": "Dense", "cnn1d": "CNN1D", "cnn2d": "CNN2D", "txformer": "TxFormer", "cnnlstm": "CNNLSTM",
    "ampe": "Ampe", "ange": "Ange", "iqpe": "Iqpe", "qaoae": "Qaoae", "ringe": "Ringe", "wfe": "Wfe",
    "wel": "WEL", "sel": "SEL",
    "pauli": "Pauli", "paulix2": "PauliX2", "probs": "Probs",
}


# NAMING

def get_model_name(encoder, feature_map, ansatz, measurement, n_qubits, n_layers, n_packets, n_features, num_classes):
    return f"{get_model_name_short(encoder, feature_map, ansatz, measurement, n_qubits, n_layers)}" \
           f"_{n_packets}x{n_features}_C{num_classes}"


def get_model_name_short(encoder, feature_map, ansatz, measurement, n_qubits, n_layers):
    t = NAME_TOKENS
    return f"{t[feature_map]}{t[encoder]}_{t[ansatz]}_{t[measurement]}_Q{n_qubits}_L{n_layers}"


def get_classical_model_name(encoder, n_packets, n_features, num_classes):
    return f"{NAME_TOKENS[encoder]}_{n_packets}x{n_features}_C{num_classes}"


def get_classical_model_name_short(encoder):
    return NAME_TOKENS[encoder]


# QUANTUM DEVICE

def select_quantum_device(dev_name, n_qubits, n_shots=None, random_seed=2020):
    if dev_name in ("default.qubit", "default.mixed"):
        return qml.device(dev_name, wires=n_qubits, shots=n_shots, seed=random_seed)

    if dev_name.startswith("fake"):
        import qiskit_ibm_runtime.fake_provider as fp
        from qiskit_aer.noise import NoiseModel
        backends = {
            "fake_london": fp.FakeLondonV2,
            "fake_lagos": fp.FakeLagosV2,
        }
        noise_model = NoiseModel.from_backend(backends[dev_name]())
        return qml.device("qiskit.aer", wires=n_qubits, backend="aer_simulator", shots=n_shots,
                          noise_model=noise_model, transpile=True,
                          transpile_kwargs={"optimization_level": 3, "routing_method": "sabre"},
                          seed=random_seed)

    raise ValueError(f"Unknown device: {dev_name}")


# DIMENSIONS (d_lat)

def latent_dim_mapping(n_qubits):
    return {"ampe": 2**n_qubits, "ange": n_qubits, "iqpe": n_qubits, "qaoae": n_qubits,
            "ringe": 2*n_qubits, "wfe": 2*n_qubits}


def meas_qoutputsize_mapping(n_qubits):
    return {"pauli": n_qubits, "paulix2": 2*n_qubits, "probs": 2**n_qubits}


def ansatz_weight_shapes(ansatz, n_qubits, n_layers):
    if ansatz == "wel":
        return {"weights": (n_layers, n_qubits)}
    if ansatz == "sel":
        return {"weights": (n_layers, n_qubits, 3)}
    raise ValueError(f"Unknown ansatz: {ansatz}")


def feature_map_weight_shapes(feature_map, n_qubits):
    if feature_map == "qaoae":
        return {"enc_weights": (QAOAE_N_LAYERS, 2*n_qubits)}
    return {}


# QUANTUM CIRCUIT BLOCKS

def apply_feature_map(feature_map, inputs, wires, enc_weights=None):
    n = len(wires)
    if feature_map == "ampe":
        qml.AmplitudeEmbedding(inputs, wires=wires, normalize=True, pad_with=0.0)
    elif feature_map == "ange":
        qml.AngleEmbedding(inputs, wires=wires)
    elif feature_map == "iqpe":
        qml.IQPEmbedding(inputs, wires=wires, n_repeats=1)
    elif feature_map == "qaoae":
        qml.QAOAEmbedding(inputs, enc_weights, wires=wires)
    elif feature_map == "ringe":
        x1, x2 = tf.split(inputs, num_or_size_splits=2, axis=-1)
        qml.AngleEmbedding(x1, rotation="Y", wires=wires)
        for i in range(n - 1):
            qml.CNOT(wires=[wires[i], wires[i + 1]])
        qml.CNOT(wires=[wires[n - 1], wires[0]])
        qml.AngleEmbedding(x2, rotation="Y", wires=wires)
        for i in range(n - 1):
            qml.CNOT(wires=[wires[i + 1], wires[i]])
        qml.CNOT(wires=[wires[0], wires[n - 1]])
    elif feature_map == "wfe":
        x1, x2 = tf.split(inputs, num_or_size_splits=2, axis=-1)
        qml.AngleEmbedding(x1, rotation="Y", wires=wires)
        for i in range(n):
            for j in range(i + 1, n):
                qml.CNOT(wires=[wires[i], wires[j]])
        qml.AngleEmbedding(x2, rotation="Z", wires=wires)
    else:
        raise ValueError(f"Unknown feature map: {feature_map}")


def apply_ansatz(ansatz, weights, wires):
    n = len(wires)
    if ansatz == "wel":
        for g in range(weights.shape[0]):
            for i in range(n):
                qml.RX(weights[g][i] / 4, wires=wires[i])
            for i in range(n - 1):
                qml.CNOT(wires=[wires[i], wires[i + 1]])
            qml.CNOT(wires=[wires[n - 1], wires[0]])
    elif ansatz == "sel":
        qml.StronglyEntanglingLayers(weights, wires=wires)
    else:
        raise ValueError(f"Unknown ansatz: {ansatz}")


def apply_measurement(measurement, wires):
    if measurement == "pauli":
        return [qml.expval(qml.PauliZ(i)) for i in wires]
    if measurement == "paulix2":
        return [qml.expval(qml.PauliZ(i)) for i in wires] + [qml.expval(qml.PauliX(i)) for i in wires]
    if measurement == "probs":
        return qml.probs(wires=wires)
    raise ValueError(f"Unknown measurement: {measurement}")


def build_quantum_layer(feature_map, ansatz, measurement, n_qubits, n_layers=None,
                        dev_name="default.qubit", n_shots=None, random_seed=2020):
    n_layers = n_layers or DEFAULT_N_LAYERS[ansatz]
    wires = list(range(n_qubits))
    dev = select_quantum_device(dev_name, n_qubits, n_shots, random_seed)

    if feature_map == "qaoae":
        @qml.qnode(dev, interface="tf")
        def qnode(inputs, enc_weights, weights):
            apply_feature_map(feature_map, inputs, wires, enc_weights)
            apply_ansatz(ansatz, weights, wires)
            return apply_measurement(measurement, wires)
    else:
        @qml.qnode(dev, interface="tf")
        def qnode(inputs, weights):
            apply_feature_map(feature_map, inputs, wires)
            apply_ansatz(ansatz, weights, wires)
            return apply_measurement(measurement, wires)

    weight_shapes = {**feature_map_weight_shapes(feature_map, n_qubits),
                     **ansatz_weight_shapes(ansatz, n_qubits, n_layers)}
    output_dim = meas_qoutputsize_mapping(n_qubits)[measurement]
    return qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=output_dim, name="quantum_layer")


# TRANSFORMER LAYERS

class PositionalEncoding(Layer):
    def __init__(self, d_model, dropout=0.0, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.dropout_rate = dropout
        self.dropout = Dropout(dropout) if dropout > 0 else None

    def call(self, x, training=None):
        L = tf.shape(x)[1]
        position = tf.cast(tf.range(L), tf.float32)[:, None]
        div_term = tf.exp(tf.range(0, self.d_model, 2, dtype=tf.float32) * (-math.log(10000.0) / self.d_model))
        angles = position * div_term
        pe = tf.reshape(tf.stack([tf.sin(angles), tf.cos(angles)], axis=-1), (L, self.d_model))
        x = x * math.sqrt(self.d_model) + tf.cast(pe, x.dtype)[None]
        if self.dropout is not None:
            x = self.dropout(x, training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model, "dropout": self.dropout_rate})
        return config


class TransformerEncoderLayer(Layer):
    def __init__(self, d_model, nhead, dim_feedforward=512, dropout=0.1, norm_first=False, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout_rate = dropout
        self.norm_first = norm_first
        self.self_attn = MultiHeadAttention(num_heads=nhead, key_dim=d_model // nhead, dropout=dropout)
        self.linear1 = Dense(dim_feedforward)
        self.linear2 = Dense(d_model)
        self.norm1 = LayerNormalization(epsilon=1e-5)
        self.norm2 = LayerNormalization(epsilon=1e-5)
        self.dropout = Dropout(dropout)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)

    def call(self, x, attention_mask=None, training=None):
        if self.norm_first:
            h = self.norm1(x)
            h = self.self_attn(h, h, attention_mask=attention_mask, training=training)
            x = x + self.dropout1(h, training=training)
            h = tf.nn.gelu(self.linear1(self.norm2(x)), approximate=False)
            h = self.linear2(self.dropout(h, training=training))
            return x + self.dropout2(h, training=training)
        h = self.self_attn(x, x, attention_mask=attention_mask, training=training)
        x = self.norm1(x + self.dropout1(h, training=training))
        h = tf.nn.gelu(self.linear1(x), approximate=False)
        h = self.linear2(self.dropout(h, training=training))
        return self.norm2(x + self.dropout2(h, training=training))

    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model, "nhead": self.nhead, "dim_feedforward": self.dim_feedforward,
                       "dropout": self.dropout_rate, "norm_first": self.norm_first})
        return config


class CLSToken(Layer):
    def __init__(self, d_model, init_std=1.0, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.init_std = init_std

    def build(self, input_shape):
        self.cls_token = self.add_weight(name="cls_token", shape=(1, 1, self.d_model),
                                         initializer=tf.keras.initializers.RandomNormal(stddev=self.init_std),
                                         trainable=True)
        super().build(input_shape)

    def call(self, x):
        cls = tf.tile(tf.cast(self.cls_token, x.dtype), [tf.shape(x)[0], 1, 1])
        return tf.concat([cls, x], axis=1)

    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model, "init_std": self.init_std})
        return config


class CLSPick(Layer):
    def call(self, x):
        return x[:, 0]


class PaddingMask(Layer):
    # Packet is padding if its `pad_field` == 0; CLS token always visible.
    def __init__(self, pad_field=0, **kwargs):
        super().__init__(**kwargs)
        self.pad_field = pad_field

    def call(self, x):
        valid = tf.not_equal(x[..., self.pad_field], 0.0)
        valid = tf.concat([tf.ones_like(valid[:, :1]), valid], axis=1)
        return tf.logical_and(valid[:, None, :], tf.ones_like(valid)[:, :, None])

    def get_config(self):
        config = super().get_config()
        config.update({"pad_field": self.pad_field})
        return config


CUSTOM_OBJECTS = {"PositionalEncoding": PositionalEncoding, "TransformerEncoderLayer": TransformerEncoderLayer,
                  "CLSToken": CLSToken, "CLSPick": CLSPick, "PaddingMask": PaddingMask}


# PCA

def fit_pca_encoder(X_train, d_lat, random_seed=2020):
    pca = PCA(n_components=d_lat, random_state=random_seed)
    pca.fit(np.reshape(X_train, (len(X_train), -1)))
    return pca


def apply_pca_encoder(pca, X):
    return pca.transform(np.reshape(X, (len(X), -1)))


# Encoders (F_in)

def _encoder_dense(x):
    return Flatten()(x)


def _encoder_cnn1d(x):
    x = Conv1D(32, kernel_size=3, activation="relu")(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Conv1D(64, kernel_size=3, activation="relu")(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Flatten()(x)
    x = Dense(128, activation="relu")(x)
    return Dropout(0.5)(x)


def _encoder_cnn2d(x, n_packets, n_features):
    x = Reshape((n_packets, n_features, 1))(x)
    x = Conv2D(32, kernel_size=(4, 2), strides=1, padding="same", activation="relu")(x)
    x = MaxPooling2D(pool_size=(3, 2), strides=1, padding="same")(x)
    x = BatchNormalization()(x)
    x = Conv2D(64, kernel_size=(4, 2), strides=1, padding="same", activation="relu")(x)
    x = MaxPooling2D(pool_size=(3, 2) if n_features >= 6 else (3, 1), strides=1, padding="same")(x)
    x = BatchNormalization()(x)
    return Flatten()(x)


def _encoder_cnnlstm(x, n_packets, n_features):
    padding = "valid" if (n_packets >= 7 and n_features >= 3) else "same"
    x = Reshape((n_packets, n_features, 1))(x)
    x = Conv2D(32, kernel_size=(4, 2), strides=1, padding=padding, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Conv2D(64, kernel_size=(4, 2), strides=1, padding=padding, activation="relu")(x)
    x = BatchNormalization()(x)
    _, h, w, c = x.shape
    x = Reshape((w, c * h))(x)
    x = LSTM(100)(x)
    x = Dropout(0.2)(x)
    x = Dense(100, activation="relu")(x)
    return Dropout(0.4)(x)


def _encoder_txformer(x, d_model=64, nhead=4, dim_feedforward=128, num_layers=2, dropout=0.1, pad_field=0):
    attn_mask = PaddingMask(pad_field=pad_field)(x)
    x = LayerNormalization(epsilon=1e-5)(x)
    x = Dense(d_model)(x)
    x = CLSToken(d_model, init_std=0.02)(x)
    x = PositionalEncoding(d_model, dropout=dropout)(x)
    for _ in range(num_layers):
        x = TransformerEncoderLayer(d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                    dropout=dropout, norm_first=True)(x, attention_mask=attn_mask)
    x = LayerNormalization(epsilon=1e-5)(x)
    return CLSPick()(x)


def build_encoder(encoder, inputs, n_packets, n_features):
    if encoder == "dense":
        return _encoder_dense(inputs)
    if encoder == "cnn1d":
        return _encoder_cnn1d(inputs)
    if encoder == "cnn2d":
        return _encoder_cnn2d(inputs, n_packets, n_features)
    if encoder == "cnnlstm":
        return _encoder_cnnlstm(inputs, n_packets, n_features)
    if encoder == "txformer":
        return _encoder_txformer(inputs)
    raise ValueError(f"Unknown encoder: {encoder}")


def projection_activation(encoder, feature_map):
    # Dense encoder: ReLU except AMPe (sigmoid); deep encoders: sigmoid.
    if encoder == "dense" and feature_map != "ampe":
        return "relu"
    return "sigmoid"


# MODELS

def build_hqnn(encoder, feature_map, ansatz, measurement, n_qubits, n_packets, n_features, num_classes,
               n_layers=None, dev_name="default.qubit", n_shots=None, random_seed=2020):
    # PCA: inputs are the precomputed d_lat principal components (see fit_pca_encoder).
    n_layers = n_layers or DEFAULT_N_LAYERS[ansatz]
    d_lat = latent_dim_mapping(n_qubits)[feature_map]

    if encoder == "pca":
        inputs = Input(shape=(d_lat,))
        z = inputs
    else:
        inputs = Input(shape=(n_packets, n_features))
        x = build_encoder(encoder, inputs, n_packets, n_features)
        z = Dense(d_lat, activation=projection_activation(encoder, feature_map), name="latent")(x)

    h = build_quantum_layer(feature_map, ansatz, measurement, n_qubits, n_layers, dev_name, n_shots, random_seed)(z)
    outputs = Dense(num_classes, activation="softmax", name="classifier")(h)

    name = get_model_name(encoder, feature_map, ansatz, measurement, n_qubits, n_layers,
                          n_packets, n_features, num_classes)
    return Model(inputs=inputs, outputs=outputs, name=name)


def build_classical(encoder, n_packets, n_features, num_classes):
    inputs = Input(shape=(n_packets, n_features))
    x = build_encoder(encoder, inputs, n_packets, n_features)
    if encoder == "cnn2d":
        x = Dense(200, activation="relu")(x)
    outputs = Dense(num_classes, activation="softmax", name="classifier")(x)
    return Model(inputs=inputs, outputs=outputs,
                 name=get_classical_model_name(encoder, n_packets, n_features, num_classes))

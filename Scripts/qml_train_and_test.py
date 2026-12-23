import argparse
import json
import os
import pickle
import time

import numpy as np
import tensorflow as tf
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from tensorflow.keras.callbacks import Callback, CSVLogger, EarlyStopping

from qml_models import (ANSATZE, CLASSICAL_ENCODERS, DEFAULT_N_LAYERS, ENCODERS, FEATURE_MAPS, MEASUREMENTS,
                        apply_pca_encoder, build_classical, build_hqnn, fit_pca_encoder, latent_dim_mapping)


SPLIT_SEED = 2020  # fixed: train/val/test split and oversampling
TEST_SIZE = 0.2
VAL_SIZE = 0.2
N_FEATURES = 4  # DIR, PL, WIN, IAT
ECE_BINS = 10

METRIC_NAMES = ["Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F-measure", f"ECE ({ECE_BINS} bins)"]
OUTPUT_FOLDERS = ["models", "performance", "predictions", "soft_values", "training_predictions", "training_soft_values"]

# ARGUMENTS

def parse_args():
    p = argparse.ArgumentParser(description="Held-out training of HQNN and classical traffic classifiers")
    p.add_argument("--dataset", required=True, help="path to the data set pickle file: samples + labels")
    p.add_argument("--outdir", required=True, help="parent folder of the run folder")
    p.add_argument("--num-packets", type=int, default=10, help="number of packets for early TC (default: %(default)s)")
    p.add_argument("--num-classes", type=int, default=40, help="most popular classes to keep (default: %(default)s)")

    p.add_argument("--encoder", required=True, choices=ENCODERS, help="data compression method")
    p.add_argument("--feature-map", default="ampe", choices=FEATURE_MAPS, help="quantum feature map (default: %(default)s)")
    p.add_argument("--ansatz", default="sel", choices=ANSATZE, help="variational ansatz (default: %(default)s)")
    p.add_argument("--measurement", default="probs", choices=MEASUREMENTS, help="quantum measurement (default: %(default)s)")
    p.add_argument("--qubits", type=int, default=5, help="number of qubits for QML-based models (default: %(default)s)")
    p.add_argument("--layers", type=int, help="ansatz depth (default: 1 for WEL, 3 for SEL)")
    p.add_argument("--classical", action="store_true", help="NoQ baseline; quantum options are ignored (default: %(default)s)")

    p.add_argument("--epochs", type=int, default=100, help="maximum number of training epochs (default: %(default)s)")
    p.add_argument("--batch-size", type=int, default=50, help="training batch size (default: %(default)s)")
    p.add_argument("--lr", type=float, default=0.001, help="Adam learning rate (default: %(default)s)")
    p.add_argument("--patience", type=int, default=10, help="early stopping patience, in epochs (default: %(default)s)")
    p.add_argument("--seed", type=int, help="training seed; the split does not change")
    p.add_argument("--oversampling", action="store_true", help="randomly oversample the training set (default: %(default)s)")
    args = p.parse_args()

    if args.classical and args.encoder not in CLASSICAL_ENCODERS:
        p.error(f"--classical requires --encoder in {CLASSICAL_ENCODERS}")
    if args.layers is None:
        args.layers = DEFAULT_N_LAYERS[args.ansatz]
    if args.layers < 1:
        p.error("--layers must be at least 1")
    if args.encoder == "pca":
        d_lat = latent_dim_mapping(args.qubits)[args.feature_map]
        if d_lat > args.num_packets * N_FEATURES:
            p.error(f"PCA cannot extract {d_lat} components from {args.num_packets}x{N_FEATURES} inputs")
    if args.classical:
        args.feature_map = args.ansatz = args.measurement = args.qubits = args.layers = None
    return args


# DATA

def load_dataset(path, n_packets, num_classes):
    with open(path, "rb") as f:
        if f.read(20).startswith(b"version https://git"):
            raise SystemExit(f"{path} is a Git LFS pointer: run 'git lfs install && git lfs pull'")
    with open(path, "rb") as f:
        X = np.asarray(pickle.load(f))
        labels = np.asarray(pickle.load(f))

    if X.ndim != 3 or X.shape[1] < n_packets or X.shape[2] < N_FEATURES:
        raise ValueError(f"Expected samples of at least {n_packets}x{N_FEATURES}, got shape {X.shape}")
    X = X[:, :n_packets, :N_FEATURES].astype(np.float64)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)  # ids over all dataset classes
    labels_map = {i: str(c) for i, c in enumerate(label_encoder.classes_)}
    if num_classes > len(labels_map):
        raise ValueError(f"--num-classes is {num_classes}, but the dataset has {len(labels_map)} classes")
    class_ids = np.sort(np.argsort(-np.bincount(y), kind="stable")[:num_classes])
    mask = np.isin(y, class_ids)
    labels_map = {int(i): labels_map[i] for i in class_ids}
    return X[mask], np.searchsorted(class_ids, y[mask]), class_ids, labels_map


def split_dataset(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                                                        random_state=SPLIT_SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=VAL_SIZE, stratify=y_train,
                                                      random_state=SPLIT_SEED)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def scale(scaler, X):
    return scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)


def oversample(y):
    ros = RandomOverSampler(sampling_strategy="not majority", random_state=SPLIT_SEED)
    ros.fit_resample(np.arange(len(y)).reshape(-1, 1), y)
    return ros.sample_indices_


# METRICS

def compute_ece(y_true, soft_values, n_bins=ECE_BINS):
    conf = soft_values.max(axis=1)
    correct = soft_values.argmax(axis=1) == y_true
    bins = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    return sum(np.mean(bins == b) * abs(correct[bins == b].mean() - conf[bins == b].mean())
               for b in np.unique(bins))


def compute_metrics(y_true, soft_values):
    y_pred = soft_values.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    metrics = {"accuracy": accuracy_score(y_true, y_pred), "precision": precision, "recall": recall, "f1": f1,
               "ece": compute_ece(y_true, soft_values)}
    return {k: round(100 * float(v), 4) for k, v in metrics.items()}


# OUTPUT

class EpochTimer(Callback):
    def __init__(self):
        super().__init__()
        self.times = []

    def on_epoch_begin(self, epoch, logs=None):
        self.start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.perf_counter() - self.start)


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def write_row(path, header, values):
    with open(path, "w") as f:
        f.write("\t".join(header) + "\n")
        f.write("\t".join(f"{v:.4f}" for v in values) + "\n")


def write_summary(path, model):
    with open(path, "w") as f:
        model.summary(print_fn=lambda line, **kwargs: f.write(line + "\n"))


def write_model(outdir, model):
    with open(os.path.join(outdir, "models", f"{model.name}_model.json"), "w") as f:
        f.write(model.to_json())
    model.save_weights(os.path.join(outdir, "models", f"{model.name}_model.h5"))


def write_predictions(outdir, name, y_true, soft_values, class_ids, prefix=""):
    y_true, y_pred = class_ids[y_true], class_ids[soft_values.argmax(axis=1)]
    with open(os.path.join(outdir, f"{prefix}predictions", f"{name}_predictions.dat"), "w") as f:
        f.write("Actual\tPredicted\n")
        f.writelines(f"{t}\t{p}\n" for t, p in zip(y_true, y_pred))
    with open(os.path.join(outdir, f"{prefix}soft_values", f"{name}_soft_values.dat"), "w") as f:
        f.write("Actual\tSoft_values\n")
        f.writelines(f"{t}\t{','.join(f'{v:.6f}' for v in row)}\n" for t, row in zip(y_true, soft_values))


# ---------------------------------------------------------------- Main

def main():
    args = parse_args()
    if args.seed is not None:
        tf.keras.utils.set_random_seed(args.seed)
    tf.get_logger().setLevel("ERROR")  # silence PennyLane complex-to-real cast warnings

    if args.classical:
        model = build_classical(args.encoder, args.num_packets, N_FEATURES, args.num_classes)
    else:
        model = build_hqnn(args.encoder, args.feature_map, args.ansatz, args.measurement, args.qubits,
                           args.num_packets, N_FEATURES, args.num_classes, n_layers=args.layers)

    name = model.name

    # Data
    print(f"[DEBUG] Loading dataset: {args.dataset}")
    X, y, class_ids, labels_map = load_dataset(args.dataset, args.num_packets, args.num_classes)
    print(f"      {len(y)} biflows, {len(class_ids)} classes, input {X.shape[1]}x{X.shape[2]}")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_dataset(X, y)
    split_sizes = {"train": len(y_train), "val": len(y_val), "test": len(y_test)}

    base_name = f"{name}{'_OS' if args.oversampling else ''}"
    run = 1
    while os.path.exists(os.path.join(args.outdir, f"{base_name}_{run}")):
        run += 1
    run_name = f"{base_name}_{run}"
    outdir = os.path.join(args.outdir, run_name)
    perf_prefix = os.path.join(outdir, "performance", name)

    for folder in OUTPUT_FOLDERS:
        os.makedirs(os.path.join(outdir, folder), exist_ok=True)

    # Preprocessing, fitted on the training set only
    print("[DEBUG] Preprocessing" + (" + oversampling" if args.oversampling else "")
          + (" + PCA" if args.encoder == "pca" else ""))
    scaler = MinMaxScaler().fit(X_train.reshape(-1, N_FEATURES))
    X_train, X_val, X_test = (scale(scaler, x) for x in (X_train, X_val, X_test))
    if args.oversampling:
        idx = oversample(y_train)
        X_train, y_train = X_train[idx], y_train[idx]
        split_sizes["train_oversampled"] = len(y_train)
    pca = None
    if args.encoder == "pca":
        pca = fit_pca_encoder(X_train, latent_dim_mapping(args.qubits)[args.feature_map])
        X_train, X_val, X_test = (apply_pca_encoder(pca, x) for x in (X_train, X_val, X_test))
    print("      " + ", ".join(f"{k}: {v}" for k, v in split_sizes.items()))

    write_json(os.path.join(outdir, "labels_map.json"), labels_map)

    # Training
    print(f"[DEBUG] Training {run_name} (max {args.epochs} epochs, batch size {args.batch_size}, lr {args.lr})")
    model.compile(loss="categorical_crossentropy", optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
                  metrics=["accuracy"])
    model.summary()
    write_summary(os.path.join(outdir, f"{name}_model_summary.txt"), model)
    timer = EpochTimer()
    callbacks = [timer, CSVLogger(os.path.join(outdir, "epoch_fit_results.csv")),
                 EarlyStopping(monitor="val_accuracy", min_delta=0, patience=args.patience, mode="max", verbose=1)]
    start = time.perf_counter()
    model.fit(X_train, tf.keras.utils.to_categorical(y_train, args.num_classes),
              validation_data=(X_val, tf.keras.utils.to_categorical(y_val, args.num_classes)),
              epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks, verbose=2)
    training_time = time.perf_counter() - start
    print(f"      Completed {len(timer.times)} epochs in {training_time:.1f}s")
    write_model(outdir, model)

    config = {**vars(args), "model_name": name, "split_seed": SPLIT_SEED, "split_sizes": split_sizes,
              "class_ids": class_ids.tolist(),
              "trainable_params": int(sum(np.prod(w.shape) for w in model.trainable_weights))}
    write_json(os.path.join(outdir, "config.json"), config)

    # Test
    print(f"[DEBUG] Testing on {len(y_test)} biflows")
    start = time.perf_counter()
    soft_values = model.predict(X_test, batch_size=args.batch_size, verbose=0)
    test_time = time.perf_counter() - start
    print(f"      Completed in {test_time:.1f}s")
    training_soft_values = model.predict(X_train, batch_size=args.batch_size, verbose=0)
    write_predictions(outdir, name, y_test, soft_values, class_ids)
    write_predictions(outdir, name, y_train, training_soft_values, class_ids, prefix="training_")

    write_row(f"{perf_prefix}_per_epoch_times.dat", [f"Epoch_{i + 1}" for i in range(len(timer.times))], timer.times)
    write_row(f"{perf_prefix}_training_times.dat", ["Training_time"], [training_time])
    write_row(f"{perf_prefix}_test_times.dat", ["Test_time"], [test_time])

    # Metrics
    print("[DEBUG] Computing metrics")
    training_metrics = compute_metrics(y_train, training_soft_values)
    write_row(f"{perf_prefix}_training_performance.dat", METRIC_NAMES, training_metrics.values())
    metrics = compute_metrics(y_test, soft_values)
    write_row(f"{perf_prefix}_performance.dat", METRIC_NAMES, metrics.values())
    print("Test: " + ", ".join(f"ece ({ECE_BINS} bins) {v:.2f}" if k == "ece" else f"{k} {v:.2f}%" for k, v in metrics.items()))
    print(f"Results: {outdir}")


if __name__ == "__main__":
    main()

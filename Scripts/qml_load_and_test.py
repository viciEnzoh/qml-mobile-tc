import argparse
import json
import multiprocessing
import os
import re
import time
from collections import namedtuple

import numpy as np
import pennylane as qml
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits

from qml_models import (apply_ansatz, apply_feature_map, apply_measurement, apply_pca_encoder, build_classical,
                        build_hqnn, fit_pca_encoder, latent_dim_mapping)
from qml_train_and_test import (ECE_BINS, METRIC_NAMES, N_FEATURES, SPLIT_SEED, compute_metrics, load_dataset,
                                oversample, scale, split_dataset, write_json, write_predictions, write_row)


SEED = 2020  # simulator and transpiler seed
CHUNK_SIZE = 25  # samples per worker task
PROGRESS_INTERVAL = 30  # seconds
SOFT_VALUES_TOL = 1e-4  # stored soft values have 6 decimals
MIN_AGREEMENT = 0.999

# Applied in this order when combined: name -> (PennyLane channel, folder tag)
CHANNELS = {
    "amplitude_damping": (qml.AmplitudeDamping, "ad"),
    "phase_damping": (qml.PhaseDamping, "pd"),
    "depolarizing": (qml.DepolarizingChannel, "dep"),
    "bit_flip": (qml.BitFlip, "bf"),
}
IDEAL_BACKEND = "default.qubit"
FAKE_BACKENDS = {"fake_london": "FakeLondonV2", "fake_lagos": "FakeLagosV2"}

OUTPUT_FOLDERS = ["performance", "predictions", "soft_values"]
RUN_SPECIFIC_KEYS = {"seed", "outdir", "dataset"}  # may differ between repetitions

Circuit = namedtuple("Circuit", "feature_map ansatz measurement n_qubits")
Noise = namedtuple("Noise", "channels backend shots")


# ARGUMENTS

def parse_args():
    p = argparse.ArgumentParser(description="Test of pre-trained traffic classifiers on noisy quantum simulators")
    p.add_argument("--run-dir", required=True, nargs="+",
                   help="one or more run folders of the same model; if more than one, "
                        "the mean and std of the metrics are also saved")
    p.add_argument("--outdir", required=True, help="parent folder of the results, outside the run folders")
    p.add_argument("--dataset", help="path to the data set pickle file (default: the one used for training)")

    g = p.add_argument_group("noisy channels", "applied after every gate, on each qubit involved (default.mixed)")
    for name in CHANNELS:
        g.add_argument(f"--{name.replace('_', '-')}", type=float, metavar="GAMMA", help="error probability in [0, 1]")

    g = p.add_argument_group("backends", "finite-shot simulation, alternative to the noisy channels")
    g.add_argument("--backend", choices=[IDEAL_BACKEND, *FAKE_BACKENDS],
                   help="default.qubit: sampling error only; fake_*: IBM noise model on qiskit.aer")
    g.add_argument("--shots", type=int, help="shots per sample, required by fake_* backends (default: None, exact simulation)")

    p.add_argument("--workers", type=int, default=os.cpu_count(),
                   help="parallel processes for the noisy circuit (default: %(default)s)")
    args = p.parse_args()

    channels = tuple((name, getattr(args, name)) for name in CHANNELS if getattr(args, name) is not None)
    if any(not 0 <= gamma <= 1 for _, gamma in channels):
        p.error("error probabilities must be in [0, 1]")
    if channels and args.backend:
        p.error("noisy channels and --backend are mutually exclusive")
    if args.shots is not None and not args.backend:
        p.error("--shots requires --backend")
    if args.shots is not None and args.shots < 1:
        p.error("--shots must be at least 1")
    if args.workers < 1:
        p.error("--workers must be at least 1")
    if args.backend in FAKE_BACKENDS and args.shots is None:
        p.error("fake backends require --shots")

    args.run_dir = [os.path.realpath(d) for d in args.run_dir]
    outdir = os.path.realpath(args.outdir)
    if any(os.path.commonpath([outdir, d]) == d for d in args.run_dir):
        p.error("--outdir must be outside the run folders")
    args.noise = Noise(channels, args.backend, args.shots) if channels or args.shots else None
    return args


def condition_name(noise):
    if noise is None:
        return IDEAL_BACKEND
    if noise.channels:
        return "default.mixed_" + "_".join(f"{CHANNELS[name][1]}{gamma:g}" for name, gamma in noise.channels)
    return f"{noise.backend}_shots{noise.shots}"


# TRAINED RUNS

def load_configs(run_dirs):
    configs = []
    for run_dir in run_dirs:
        with open(os.path.join(run_dir, "config.json")) as f:
            config = json.load(f)
        if "class_ids" not in config:
            raise SystemExit(f"{run_dir}: no class_ids in config.json, retrain with the current training script")
        configs.append(config)
        diff = [k for k in configs[0].keys() | config.keys()
                if k not in RUN_SPECIFIC_KEYS and configs[0].get(k) != config.get(k)]
        if diff:
            raise SystemExit(f"{run_dir} is not a repetition of {run_dirs[0]}: different {', '.join(sorted(diff))}")
    return configs


def load_model(run_dir, config):
    if config["classical"]:
        model = build_classical(config["encoder"], config["num_packets"], N_FEATURES, config["num_classes"])
    else:
        model = build_hqnn(config["encoder"], config["feature_map"], config["ansatz"], config["measurement"],
                           config["qubits"], config["num_packets"], N_FEATURES, config["num_classes"],
                           n_layers=config["layers"])
    model.load_weights(os.path.join(run_dir, "models", f"{config['model_name']}_model.h5"))
    return model


def load_test_set(path, config):
    # Same split and preprocessing as training; scaler and PCA are refitted on the training set
    X, y, class_ids, _ = load_dataset(path, config["num_packets"], config["num_classes"])
    if class_ids.tolist() != config["class_ids"]:
        raise SystemExit(f"{path}: classes differ from the ones used for training")
    (X_train, y_train), _, (X_test, y_test) = split_dataset(X, y)
    scaler = MinMaxScaler().fit(X_train.reshape(-1, N_FEATURES))
    X_test = scale(scaler, X_test)
    if config["encoder"] == "pca":
        X_train = scale(scaler, X_train)
        if config["oversampling"]:
            X_train = X_train[oversample(y_train)]
        pca = fit_pca_encoder(X_train, latent_dim_mapping(config["qubits"])[config["feature_map"]])
        X_test = apply_pca_encoder(pca, X_test)
    return X_test, y_test, class_ids


def check_against_training(run_dir, name, y_true, soft_values, class_ids):
    # Noise-free outputs must match the ones stored by the training script
    stored = np.loadtxt(os.path.join(run_dir, "predictions", f"{name}_predictions.dat"), skiprows=1, dtype=int, ndmin=2)
    if not np.array_equal(stored[:, 0], class_ids[y_true]):
        raise SystemExit(f"{run_dir}: the test set differs from the one used for training")
    with open(os.path.join(run_dir, "soft_values", f"{name}_soft_values.dat")) as f:
        next(f)
        stored_soft = np.array([line.split("\t")[1].split(",") for line in f], dtype=float)

    agreement = float(np.mean(stored[:, 1] == class_ids[soft_values.argmax(axis=1)]))
    max_diff = float(np.abs(stored_soft - soft_values).max())
    reproduced = agreement >= MIN_AGREEMENT and max_diff <= SOFT_VALUES_TOL
    print(f"      Training test {'reproduced' if reproduced else 'NOT REPRODUCED, results may be unreliable'}: "
          f"{100 * agreement:.2f}% equal predictions, max soft value difference {max_diff:.1e}")
    return {"reproduced": reproduced, "prediction_agreement": agreement, "soft_values_max_diff": max_diff}


# NOISY CIRCUIT

def make_circuit(circuit, amplitude_as_gates=False):
    wires = list(range(circuit.n_qubits))

    def gates(inputs, weights, enc_weights=None):
        if amplitude_as_gates:
            qml.MottonenStatePreparation(inputs, wires=wires)
        else:
            apply_feature_map(circuit.feature_map, inputs, wires, enc_weights)
        apply_ansatz(circuit.ansatz, weights, wires)

    def qfunc(**params):
        # Some feature maps return TF tensors: convert them, no gradients are needed
        with qml.QueuingManager.stop_recording():
            tape = qml.tape.make_qscript(gates)(**params)
            (tape,), _ = qml.transforms.convert_to_numpy_parameters(tape)
        for op in tape.operations:
            qml.apply(op)
        return apply_measurement(circuit.measurement, wires)

    return qfunc


def add_gate_noise(qnode, channels):
    channels = [(CHANNELS[name][0], gamma) for name, gamma in channels if gamma > 0]
    if not channels:
        return qnode

    @qml.BooleanFn
    def is_gate(op):
        return isinstance(op, qml.operation.Operation) and not isinstance(
            op, (qml.operation.Channel, qml.operation.StatePrepBase, qml.GlobalPhase))

    def noise_on_each_wire(op, **kwargs):
        for wire in op.wires:
            for channel, gamma in channels:
                channel(gamma, wires=wire)

    # level="device": noise follows each elementary gate, after device decomposition
    return qml.add_noise(qnode, qml.NoiseModel({is_gate: noise_on_each_wire}), level="device")


def make_aer_device(circuit, noise):
    # Noise model, native gates and coupling map of the fake backend
    import qiskit_ibm_runtime.fake_provider as fake_provider
    from qiskit_aer import AerSimulator
    backend = getattr(fake_provider, FAKE_BACKENDS[noise.backend])()
    if backend.num_qubits < circuit.n_qubits:
        raise ValueError(f"{noise.backend} has {backend.num_qubits} qubits, the circuit needs {circuit.n_qubits}")
    return qml.device("qiskit.aer", wires=circuit.n_qubits, backend=AerSimulator.from_backend(backend),
                      shots=noise.shots, seed_transpiler=SEED, seed_simulator=SEED, max_parallel_threads=1,
                      optimization_level=3, routing_method="sabre")


def make_qnode(circuit, noise, sample_index):
    if noise.channels:
        # StatePrep is noiseless on default.mixed: use Mottonen gates, so that noise also affects AMPe
        qfunc = make_circuit(circuit, amplitude_as_gates=circuit.feature_map == "ampe")
        dev = qml.device("default.mixed", wires=circuit.n_qubits)
        return add_gate_noise(qml.QNode(qfunc, dev, interface=None, diff_method=None), noise.channels)
    if noise.backend == IDEAL_BACKEND:
        # Per-sample seed: results do not depend on the number of workers
        dev = qml.device(IDEAL_BACKEND, wires=circuit.n_qubits, shots=noise.shots, seed=SEED + sample_index)
    else:
        dev = make_aer_device(circuit, noise)
    return qml.QNode(make_circuit(circuit), dev, interface=None, diff_method=None)


_QNODES = {}


def init_worker():
    # One CPU thread per process, no GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    threadpool_limits(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)


def run_chunk(task):
    circuit, noise, weights, inputs, start = task
    outputs = []
    for i, x in enumerate(inputs, start):
        if noise.backend == IDEAL_BACKEND:
            qnode = make_qnode(circuit, noise, i)
        else:
            if (circuit, noise) not in _QNODES:
                _QNODES[circuit, noise] = make_qnode(circuit, noise, i)
            qnode = _QNODES[circuit, noise]
        outputs.append(np.hstack(qnode(inputs=x, **weights)))
    return np.stack(outputs)


def run_circuit(circuit, noise, weights, inputs, pool):
    inputs = np.asarray(inputs, dtype=np.float64)
    if circuit.feature_map == "ampe":
        inputs = inputs / np.linalg.norm(inputs, axis=1, keepdims=True)  # Qiskit needs double-precision norms
    tasks = [(circuit, noise, weights, inputs[i:i + CHUNK_SIZE], i) for i in range(0, len(inputs), CHUNK_SIZE)]
    outputs, done = [], 0
    start = last = time.perf_counter()
    for chunk in pool.imap(run_chunk, tasks):
        outputs.append(chunk)
        done += len(chunk)
        now = time.perf_counter()
        if now - last >= PROGRESS_INTERVAL and done < len(inputs):
            print(f"      {done}/{len(inputs)} biflows, about {(now - start) / done * (len(inputs) - done) / 60:.1f} "
                  f"min left", flush=True)
            last = now
    return np.concatenate(outputs)


def predict_noisy(model, config, noise, X, pool):
    # Classical layers run in Keras, the circuit runs outside TensorFlow
    circuit = Circuit(config["feature_map"], config["ansatz"], config["measurement"], config["qubits"])
    latent = X
    if config["encoder"] != "pca":
        encoder = tf.keras.Model(model.input, model.get_layer("latent").output)
        latent = encoder.predict(X, batch_size=config["batch_size"], verbose=0)
    weights = {k: w.numpy().astype(np.float64) for k, w in model.get_layer("quantum_layer").qnode_weights.items()}
    h = run_circuit(circuit, noise, weights, latent, pool)
    return model.get_layer("classifier")(tf.constant(h, dtype=tf.float32)).numpy()


# OUTPUT

def format_metrics(metrics):
    return ", ".join(f"ece ({ECE_BINS} bins) {v}" if k == "ece" else f"{k} {v}%" for k, v in metrics.items())


def write_results(outdir, name, y_true, soft_values, class_ids, metrics, test_time, config):
    for folder in OUTPUT_FOLDERS:
        os.makedirs(os.path.join(outdir, folder), exist_ok=True)
    perf_prefix = os.path.join(outdir, "performance", name)
    write_predictions(outdir, name, y_true, soft_values, class_ids)
    write_row(f"{perf_prefix}_performance.dat", METRIC_NAMES, metrics.values())
    write_row(f"{perf_prefix}_test_times.dat", ["Test_time"], [test_time])
    write_json(os.path.join(outdir, "config.json"), config)


def main():
    args = parse_args()
    configs = load_configs(args.run_dir)
    config = configs[0]
    name, noise = config["model_name"], args.noise
    if noise and config["classical"]:
        raise SystemExit("Quantum noise does not apply to classical models")
    condition = condition_name(noise)
    outdir = os.path.join(args.outdir, condition)

    # Workers are forked before TensorFlow is initialized
    pool = multiprocessing.get_context("fork").Pool(args.workers, initializer=init_worker) if noise else None
    tf.get_logger().setLevel("ERROR")  # silence PennyLane complex-to-real cast warnings

    # Data
    dataset = args.dataset or config["dataset"]
    print(f"[DEBUG] Loading dataset: {dataset}")
    X_test, y_test, class_ids = load_test_set(dataset, config)

    # Test
    all_metrics = []
    for run_dir, config in zip(args.run_dir, configs):
        run_name = os.path.basename(run_dir)
        print(f"[DEBUG] Testing {run_name} on {condition}, {len(y_test)} biflows")
        model = load_model(run_dir, config)
        start = time.perf_counter()
        soft_values = model.predict(X_test, batch_size=config["batch_size"], verbose=0)
        test_time = time.perf_counter() - start
        check = check_against_training(run_dir, name, y_test, soft_values, class_ids)
        if noise:
            start = time.perf_counter()
            soft_values = predict_noisy(model, config, noise, X_test, pool)
            test_time = time.perf_counter() - start
        print(f"      Completed in {test_time:.1f}s")

        metrics = compute_metrics(y_test, soft_values)
        all_metrics.append(metrics)
        test_config = {"model_name": name, "run_dir": run_dir, "dataset": dataset, "condition": condition,
                       "channels": dict(noise.channels) if noise else {}, "backend": args.backend,
                       "shots": args.shots, "simulator_seed": SEED, "split_seed": SPLIT_SEED,
                       "class_ids": class_ids.tolist(), "noise_free_check": check}
        write_results(os.path.join(outdir, run_name), name, y_test, soft_values, class_ids, metrics, test_time,
                      test_config)
        print("Test: " + format_metrics({k: f"{v:.2f}" for k, v in metrics.items()}))

    if pool:
        pool.close()
        pool.join()

    # Mean and standard deviation over the repetitions
    if len(all_metrics) > 1:
        values = {k: [m[k] for m in all_metrics] for k in all_metrics[0]}
        summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in values.items()}
        base_name = re.sub(r"_\d+$", "", os.path.basename(args.run_dir[0]))
        write_json(os.path.join(outdir, f"{base_name}_summary.json"),
                   {"runs": [os.path.basename(d) for d in args.run_dir], "metrics": summary})
        print(f"Mean over {len(all_metrics)} runs: "
              + format_metrics({k: f"{s['mean']:.2f} +/- {s['std']:.2f}" for k, s in summary.items()}))
    print(f"Results: {outdir}")


if __name__ == "__main__":
    main()
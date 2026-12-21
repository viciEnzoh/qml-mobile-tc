# Quantum Machine Learning Mobile Network Traffic Classification

A QML framework based on PennyLane+Keras/TensorFlow for Network Traffic Classification.

## Project Structure

```
.
├── Datasets/       # Dataset files in PICKLE format
├── PostAnalysis/   # Post-analysis plotting and tabling scripts
├── Results/        # Output folder for results
├── Scripts/    # Scripts to run the experiments
├── LICENSE
├── README.md
└── requirements.txt
```

## Quick Start

Clone the repository:
```bash
git clone https://github.com/viciEnzoh/qml-mobile-tc.git
```

Create a virtual environment:
```
cd qml-mobile-tc
python3 -m venv q_venv
source q_venv/bin/activate
pip install -r requirements.txt
```

Then, go in the **`Scripts`** folder and launch the wished script.

## Info for reproducibility

In the following table, we report all the configurations used for the experiments conducted in this paper:

| Parameter Category | Configuration |
| :--- | :--- |
| Optimization & Training | *Optimizer*: *Adam*<br>*Learning Rate*: *0.001*<br>*Loss Function*: *Categorical Cross Entropy*<br>*Max Epochs*: *100*<br>*Early Stopping*: *Patience = 10 epochs*<br>*Evaluation Strategy*: *Held-out (training:test=80:20, training:validation=80:20)* |
| QML Models Specs | *Number of qubits*: *4,5,6,7*<br>*Data Compressions*: *PCA, Dense, 1D-CNN, 2D-CNN, CNN+LSTM, TxFormer*<br>*Feature Maps*: *Amplitude (AMPe), Angle (ANGe), IQPe, QAOAe, RINGe, Waterfall (WFe)*<br>*Ansatze*: *Strongly Entangling Layers, Weakly Entangling Layers*<br>*Measurements schemes*: *Pauli, Paulix2, Probs* |
| Simulation & Hardware | *Simulators*: *`default.qubit`, `default.mixed`, `aer.qiskit`*<br>*Noisy Channels*: *Amplitude Damping, Phase Damping, Bit Flip, Depolarizing Channel* <br>*Noisy Backends*: *Fake Lagos, Fake London*<br>*Number of shots*: *8, 64, 1024, 4096, 16894* |
<!-- | Operational Evaluation | *Misuse Detection Metric*: **<br>*Attack Classification Metric*: **<br>*Time-to-Insight Deadlines (tau)*: **<br>*Calibration Metric*: ** | -->
---

## Example scripts

- **`qml_train_and_test.py`** — Train and evaluate a DL/QML model.
```bash
  python3 qml_train_and_test.py
```

- **`qml_load_and_test.py`** — Evaluate a pre-trained stored model.
```bash
  python3 qml_load_and_test.py
```

## License

This project is licensed under the GNU General Public License v3.0 — see the [LICENSE](LICENSE) file for details.
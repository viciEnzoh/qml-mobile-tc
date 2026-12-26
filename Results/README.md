# Results

Classification results of QML models for mobile app traffic classification, on two tasks of different difficulty. Each model/task pair is run 5 times, and results are meant to be averaged over the repetitions.


## Location

```
/home/$USER/qml-mobile-tc/Results/<model_name>_<n_cl>cl/<model_name><n_rep>/
```

## Experiments

| `model_name` | Model |
|---|---|
| `hybrid` | CNN+LSTM |
| `ampe_fixed_probs` | AMPe (Dense) |
| `hybrid_ampe_probs` | AMPe (CNN+LSTM) |

| `n_cl` | Task |
|---|---|
| `5` | EASY |
| `40` | HARD |

**Number of repetitions** (`n_rep`) ranges from 1 to 5.

## Contents of a run

Only the most notable results are shown; each run also contains other files and directories.

```
<model_name><n_rep>/
├── labels_map.json          # class index (string) -> app name, all 40 apps
├── epoch_fit_results.csv    # per-epoch training history
├── *_model_summary.txt      # model summary
├── models/                  # trained model (.h5, .json)
├── performance/             # overall, per-epoch and top-k metrics; training and test times
├── confusion_matrix/        # confusion matrices
├── predictions/             # actual and predicted class per sample
├── soft_values/             # actual class and class probabilities per sample
├── training_predictions/    # same as predictions/, on the training set
├── training_soft_values/    # same as soft_values/, on the training set
└── ...
```

`soft_values` files are tab-separated, with a header: `Actual` is the class index in `labels_map.json`, followed by the comma-separated class probabilities.

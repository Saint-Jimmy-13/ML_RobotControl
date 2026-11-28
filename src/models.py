"""Model definitions and training routines for Neural Network and baselines."""

from __future__ import annotations

import itertools
import time
from typing import Any, Dict, Sequence

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from src.config import FIXED_SEED


def create_nn_model(
    input_dim: int,
    output_dim: int,
    hidden_units: Sequence[int] = (128, 64),
    dropout: float = 0.0,
    lr: float = 0.001,
):
    """Create and compile a Feedforward Neural Network for multi-output regression."""
    from tensorflow.keras.layers import Dense, Dropout
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    model = Sequential()
    model.add(Dense(hidden_units[0], input_dim=input_dim, activation="relu"))
    if dropout > 0:
        model.add(Dropout(dropout))

    for units in hidden_units[1:]:
        model.add(Dense(units, activation="relu"))
        if dropout > 0:
            model.add(Dropout(dropout))

    model.add(Dense(output_dim, activation="linear"))
    model.compile(optimizer=Adam(learning_rate=lr), loss="mse", metrics=["mae"])
    return model


def run_nn_training(
    X_train,
    y_train,
    X_val,
    y_val,
    param_grid: Dict[str, list[Any]],
    max_epochs: int = 150,
):
    """Run grid search over Neural Network hyperparameters and return best model and results."""
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    best_r2 = -float("inf")
    best_model = None
    best_params = None
    best_history = None
    all_results = []

    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    print(f"Training NN: Testing {len(combinations)} configurations...")

    for i, params in enumerate(combinations):
        print(f"    [{i + 1}/{len(combinations)}] Config: {params}...", end=" ")

        model = create_nn_model(
            input_dim=X_train.shape[1],
            output_dim=y_train.shape[1],
            hidden_units=params["hidden_units"],
            dropout=params.get("dropout", 0.0),
            lr=params.get("lr", 0.001),
        )

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=30, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=0),
        ]

        start_time = time.time()
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=max_epochs,
            batch_size=params["batch_size"],
            callbacks=callbacks,
            verbose=0,
        )
        duration = time.time() - start_time

        y_pred = model.predict(X_val, verbose=0)
        val_r2 = r2_score(y_val, y_pred)
        val_mse = mean_squared_error(y_val, y_pred)

        print(f"Val R2: {val_r2:.4f} (Time: {duration:.1f}s)")

        all_results.append({
            "Model": "Neural Network",
            "Params": str(params),
            "R2 Score (Val)": val_r2,
            "MSE (Val)": val_mse,
            "Training Time (s)": duration,
        })

        if val_r2 > best_r2:
            best_r2 = val_r2
            best_model = model
            best_params = params
            best_history = history

    print(f"\nBest NN Configuration: {best_params} (R2: {best_r2:.4f})")
    return best_model, best_params, best_history, all_results


def train_sklearn_models(X_train, y_train, seed: int = FIXED_SEED):
    """Train KNN, Random Forest, and SVR baselines using 3-fold GridSearchCV."""
    models = {
        "KNN": {
            "model": KNeighborsRegressor(),
            "params": {
                "reg__estimator__n_neighbors": [5, 9],
                "reg__estimator__weights": ["distance"],
            },
        },
        "RandomForest": {
            "model": RandomForestRegressor(random_state=seed, n_jobs=-1),
            "params": {
                "reg__estimator__n_estimators": [100],
                "reg__estimator__max_depth": [10, None],
            },
        },
        "SVR": {
            "model": SVR(),
            "params": {
                "reg__estimator__C": [1.0, 10.0],
                "reg__estimator__epsilon": [0.1],
            },
        },
    }

    best_models = {}
    all_results = []

    for name, config in models.items():
        print(f"\nTraining Model: {name}...")
        pipe = Pipeline([("reg", MultiOutputRegressor(config["model"]))])
        scoring = {"R2": "r2", "MSE": "neg_mean_squared_error"}

        search = GridSearchCV(
            pipe,
            config["params"],
            cv=3,
            scoring=scoring,
            refit="R2",
            return_train_score=False,
            n_jobs=-1,
        )

        start_time = time.time()
        search.fit(X_train, y_train)
        duration = time.time() - start_time

        cv_results = search.cv_results_
        for i in range(len(cv_results["params"])):
            all_results.append({
                "Model": name,
                "Params": str(cv_results["params"][i]),
                "R2 Score (Val)": cv_results["mean_test_R2"][i],
                "MSE (Val)": -cv_results["mean_test_MSE"][i],
                "Training Time (s)": cv_results["mean_fit_time"][i],
            })

        best_models[name] = {
            "model": search.best_estimator_,
            "score": search.best_score_,
            "best_params": search.best_params_,
        }
        print(f"    -> Best {name} CV R2: {search.best_score_:.4f} (Time: {duration:.1f}s)")
        print(f"    -> Best Params: {search.best_params_}")

    return best_models, all_results

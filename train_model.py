from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

DATA_DIR = Path("data")
FEATURES = [
    "glasfaser_pct",
    "rezyklat_pct",
    "modifier_pct",
    "additiv_pct",
    "pp_neuware_pct",
    "temp_c",
]
TARGETS = ["zugfestigkeit_mpa", "kerbschlag_kjm2"]


def train() -> None:
    df = pd.read_csv(DATA_DIR / "compounds.csv")
    X = df[FEATURES]

    models = {}
    metrics = {}

    for target in TARGETS:
        y = df[target]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = XGBRegressor(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        models[target] = model
        metrics[target] = {
            "r2": round(float(r2_score(y_test, preds)), 3),
            "mae": round(float(mean_absolute_error(y_test, preds)), 2),
        }
        print(f"[{target}] R² = {metrics[target]['r2']} | MAE = {metrics[target]['mae']}")

    joblib.dump(
        {"models": models, "metrics": metrics, "features": FEATURES},
        DATA_DIR / "compound_models.joblib",
    )
    print("Modelle gespeichert -> data/compound_models.joblib")


if __name__ == "__main__":
    train()

"""
Réentraînement de l'Agent 2 (LSTM) sur le découpage chronologique commun.

Même découpage que l'Agent 1 et l'Agent 3 (create_temporal_splits), même règle
de fenêtres que l'Agent 2 (fenêtres de 10 flux, dans le même fichier et le même
découpage), et même entraînement que experiment.py. Seule la source des données change.

Règles respectées :
- le préprocesseur est ajusté sur le découpage d'entraînement uniquement ;
- la validation sert à sélectionner le meilleur checkpoint ;
- le test sert à la mesure finale, et n'influence aucun choix.

Usage (sur Kaggle, avec GPU) :
    python -m src.agents.agent2.temporal_experiment
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.agents.agent1.preprocessing import build_preprocessor
from src.agents.agent1.temporal_experiment import create_temporal_splits
from src.agents.agent2.experiment import predict_sequences, set_seed, train_and_evaluate_sequence_model
from src.agents.agent2.models import save_agent2_bundle
from src.agents.agent2.sequence_builder import create_sequences_per_file
from src.agents.agent3.export_outputs import load_labelled_flows
from src.data.preprocess import get_feature_columns

SEQUENCE_LENGTH = 10
STRIDE = 5
THRESHOLD = 0.5
RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "reports" / "results" / "agent2" / "temporal"


def split_by_file(split_df: pd.DataFrame) -> list:
    """Découpe un split en une liste de DataFrames, un par fichier source, triés par temps."""
    ordered = split_df.sort_values(["source_file", "Stime", "row_in_file"], kind="mergesort")
    return [group.reset_index(drop=True) for _, group in ordered.groupby("source_file", sort=True)]


def build_sequences(files: list, preprocessor, feature_columns: list):
    """Transforme chaque fichier, puis crée les fenêtres à l'intérieur de chaque fichier."""
    X_list = [preprocessor.transform(f[feature_columns]) for f in files]
    y_list = [f["Label"].to_numpy().astype(int) for f in files]
    return create_sequences_per_file(X_list, y_list, sequence_length=SEQUENCE_LENGTH, stride=STRIDE)


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main() -> None:
    set_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Périphérique :", device)

    feature_columns = get_feature_columns()

    # 1) Découpage chronologique commun (identique à l'Agent 1 et à l'Agent 3)
    flows = load_labelled_flows()
    splits = create_temporal_splits(flows)
    train_files = split_by_file(splits["training"])
    val_files = split_by_file(splits["validation"])
    test_files = split_by_file(splits["testing"])

    # 2) Préprocesseur ajusté sur l'entraînement uniquement
    preprocessor = build_preprocessor(scale_numerical=True, dense_output=True)
    preprocessor.fit(pd.concat(train_files, ignore_index=True)[feature_columns])

    # 3) Fenêtres à l'intérieur de chaque fichier et de chaque split
    X_train, y_train = build_sequences(train_files, preprocessor, feature_columns)
    X_val, y_val = build_sequences(val_files, preprocessor, feature_columns)
    X_test, y_test = build_sequences(test_files, preprocessor, feature_columns)
    print(f"Fenêtres : train={len(X_train):,} | val={len(X_val):,} | test={len(X_test):,}")

    # 4) Entraînement du LSTM, avec sélection du checkpoint sur la validation
    result = train_and_evaluate_sequence_model(
        model_name="LSTM",
        model_type="lstm",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        device=device,
    )
    model = result["model"]

    # 5) Mesure finale sur le test, sans rien modifier au modèle
    test_pred = predict_sequences(model, X_test, device).reshape(-1)
    test_metrics = binary_metrics(y_test, test_pred)
    print("Test :", json.dumps(test_metrics, indent=2))

    # 6) Sauvegarde du checkpoint, du préprocesseur et des métadonnées
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path, preproc_path = save_agent2_bundle(
        checkpoint_path=MODELS_DIR / "agent2_best_model.pt",
        model=model,
        model_type="lstm",
        input_size=X_train.shape[2],
        sequence_length=SEQUENCE_LENGTH,
        preprocessor=preprocessor,
        threshold=THRESHOLD,
        best_epoch=result["best_epoch"],
    )

    metadata = {
        "agent": "agent_2",
        "model_type": "lstm",
        "split": "temporal",
        "sequence_length": SEQUENCE_LENGTH,
        "stride": STRIDE,
        "threshold": THRESHOLD,
        "input_size": int(X_train.shape[2]),
        "feature_count": len(feature_columns),
        "best_epoch": int(result["best_epoch"]),
        "validation_f1": float(result["metrics"]["f1_score"]),
        "test_metrics": test_metrics,
        "checkpoint": ckpt_path.name,
        "preprocessor": preproc_path.name if preproc_path else None,
    }
    (MODELS_DIR / "agent2_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "results.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Checkpoint :", ckpt_path)
    print("Préprocesseur :", preproc_path)
    print("Métadonnées :", MODELS_DIR / "agent2_metadata.json")


if __name__ == "__main__":
    main()

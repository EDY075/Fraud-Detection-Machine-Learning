"""Baseline reproduzível — Fraud Detection (Opção A, P1).

Pipeline: Credit Card Fraud Detection (ULB/Worldline, Kaggle mlg-ulb/creditcardfraud,
OpenML 1597, licença DbCL-1.0) -> regressão logística com class_weight='balanced'.

Uso:
    python notebook/train_baseline.py            # usa data/creditcard.csv
    python notebook/train_baseline.py --csv PATH # outro CSV com as mesmas colunas
Saídas: results/metrics.json, docs/assets/pr_curve.png,
docs/assets/threshold_analysis.png (e este relatório no stdout).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RANDOM_STATE = 42
FEATURES = [f"V{i}" for i in range(1, 29)]  # PCA, já centradas/escaladas


def load(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    n_raw = len(df)
    n_fraud_raw = int(df["Class"].sum())
    # Linhas exatamente duplicadas: a mesma transação não pode cair nos dois
    # lados do split (vazamento entre treino e teste).
    df = df.drop_duplicates().reset_index(drop=True)
    stats = {
        "n_raw": n_raw,
        "n_fraud_raw": n_fraud_raw,
        "n_after_dedup": len(df),
        "n_fraud_after_dedup": int(df["Class"].sum()),
        "n_duplicates_removed": n_raw - len(df),
        "fraud_rate_after_dedup": float(df["Class"].mean()),
    }
    return df, stats


def build_features(df: pd.DataFrame, scaler: StandardScaler | None = None):
    """V1..V28 como estão; Amount em log1p + StandardScaler (ajustado só no treino).

    Time é descartado: é só o tempo decorrido desde a 1ª transação do arquivo,
    não uma característica da transação.
    """
    X = df[FEATURES].copy()
    X["Amount_log"] = np.log1p(df["Amount"].clip(lower=0))
    if scaler is None:
        scaler = StandardScaler()
        X["Amount_log"] = scaler.fit_transform(X[["Amount_log"]])
    else:
        X["Amount_log"] = scaler.transform(X[["Amount_log"]])
    return X, scaler


def metrics_at(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "creditcard.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "metrics.json"))
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"Dataset não encontrado: {csv_path}", file=sys.stderr)
        print("Baixe com: python scripts/download_data.py", file=sys.stderr)
        return 2

    df, stats = load(csv_path)
    print(f"Linhas: {stats['n_raw']} -> {stats['n_after_dedup']} "
          f"após remover {stats['n_duplicates_removed']} duplicadas exatas")
    print(f"Fraudes: {stats['n_fraud_raw']} -> {stats['n_fraud_after_dedup']} "
          f"({stats['fraud_rate_after_dedup']:.4%})")

    train, test = train_test_split(
        df, test_size=0.20, random_state=RANDOM_STATE, stratify=df["Class"]
    )
    X_train, scaler = build_features(train)
    X_test, _ = build_features(test, scaler)
    y_train, y_test = train["Class"].values, test["Class"].values
    print(f"Treino: {len(train)} ({int(y_train.sum())} fraudes) | "
          f"Teste: {len(test)} ({int(y_test.sum())} fraudes)")

    # Baseline ingênuo: prever sempre "legítima" (classe majoritária).
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    naive = {
        "accuracy": float((dummy_pred == y_test).mean()),
        "precision": 0.0, "recall": 0.0, "f1": 0.0,
        "note": "prevê sempre a classe majoritária (legítima): "
                "não detecta nenhuma fraude",
    }

    model = LogisticRegression(
        class_weight="balanced", max_iter=1000, solver="lbfgs", C=1.0,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]

    # Comparação: a mesma regressão logística sem ponderação de classe.
    plain = LogisticRegression(
        max_iter=1000, solver="lbfgs", C=1.0, random_state=RANDOM_STATE
    )
    plain.fit(X_train, y_train)
    plain_proba = plain.predict_proba(X_test)[:, 1]
    plain_m05 = metrics_at(y_test, plain_proba, 0.5)
    plain_m05["pr_auc"] = float(average_precision_score(y_test, plain_proba))
    plain_m05["roc_auc"] = float(roc_auc_score(y_test, plain_proba))

    pr_auc = float(average_precision_score(y_test, proba))
    roc_auc = float(roc_auc_score(y_test, proba))
    m05 = metrics_at(y_test, proba, 0.5)

    # Análise de limiar: 0,10 a 0,99 (o melhor F1 do modelo ponderado fica
    # acima de 0,90, porque class_weight='balanced' infla as probabilidades).
    thresholds = [round(0.1 * i, 2) for i in range(1, 10)] + [0.95, 0.98, 0.99]
    by_threshold = [metrics_at(y_test, proba, t) for t in thresholds]
    best_f1 = max(by_threshold, key=lambda m: m["f1"])
    # Menor limiar que mantém recall >= 0,80, com a melhor precision nesse grupo.
    recall80 = [m for m in by_threshold if m["recall"] >= 0.80]
    best_recall80 = max(recall80, key=lambda m: m["precision"]) if recall80 else None

    results = {
        "dataset": {
            "name": "Credit Card Fraud Detection",
            "source": "Kaggle mlg-ulb/creditcardfraud (OpenML data_id=1597)",
            "license": "DbCL-1.0 (Open Data Commons Database Contents License)",
            "rows_raw": stats["n_raw"],
            "frauds_raw": stats["n_fraud_raw"],
            "rows_after_dedup": stats["n_after_dedup"],
            "frauds_after_dedup": stats["n_fraud_after_dedup"],
            "test_size": len(test),
            "test_frauds": int(y_test.sum()),
            "random_state": RANDOM_STATE,
        },
        "model": "LogisticRegression(class_weight='balanced', C=1.0, max_iter=1000)",
        "features": FEATURES + ["log1p(Amount) padronizado"],
        "naive_baseline_majority": naive,
        "logreg_no_class_weight_threshold_0.5": plain_m05,
        "threshold_0.5": m05,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "thresholds": by_threshold,
        "best_f1_threshold": best_f1,
        "best_precision_with_recall_ge_0.80": best_recall80,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Gráficos.
    assets = ROOT / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    precision, recall, _ = precision_recall_curve(y_test, proba)
    fig, ax = plt.subplots()
    ax.plot(recall, precision)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Curva Precision-Recall — baseline (PR-AUC = {pr_auc:.3f})")
    fig.tight_layout()
    fig.savefig(assets / "pr_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots()
    ts = [m["threshold"] for m in by_threshold]
    ax.plot(ts, [m["precision"] for m in by_threshold], marker="o", label="Precision")
    ax.plot(ts, [m["recall"] for m in by_threshold], marker="o", label="Recall")
    ax.plot(ts, [m["f1"] for m in by_threshold], marker="o", label="F1")
    ax.set_xlabel("Limiar de decisão")
    ax.set_ylabel("Métrica")
    ax.set_title("Precision / Recall / F1 por limiar — baseline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(assets / "threshold_analysis.png", dpi=150)
    plt.close(fig)

    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nMétricas salvas em {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

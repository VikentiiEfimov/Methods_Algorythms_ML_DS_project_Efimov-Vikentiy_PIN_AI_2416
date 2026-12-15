import time
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_val_predict,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, precision_score, recall_score,
    balanced_accuracy_score, roc_curve,
)


def find_best_threshold(model, X, y, metric="f1",
                        thresholds=None, n_splits=3, subsample=None):
    """
    Подбирает порог по out-of-fold предсказаниям на train.
    НЕ использует test → честная оценка.

    model       : обученная sklearn-модель (или необученная — клонируется)
    X, y        : train-выборка (после масштабирования и отбора признаков)
    metric      : 'f1' | 'balanced_accuracy'
    thresholds  : сетка; по умолчанию 0.05..0.65 с шагом 0.01
    subsample   : если не None (float в (0,1)) — для ускорения CV
                  берётся только эта доля train. Порог всё равно
                  оценивается на train → утечки нет.
    """
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.65, 61)

    if subsample is not None and 0.0 < subsample < 1.0:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X), size=int(len(X) * subsample), replace=False)
        X, y = X[idx], y[idx]

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = cross_val_predict(
        model, X, y, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    best_t, best_score = 0.5, -1.0
    for t in thresholds:
        preds = (oof >= t).astype(int)
        if metric == "f1":
            score = f1_score(y, preds)
        elif metric == "balanced_accuracy":
            score = balanced_accuracy_score(y, preds)
        else:
            raise ValueError(metric)
        if score > best_score:
            best_t, best_score = float(t), float(score)
    return best_t, best_score, oof


def evaluate_models(X_train, y_train, X_test, y_test,
                    feature_set_name, n_features, threshold=0.25):
    """Обучает базовые классификаторы и считает метрики на test (с фикс. порогом)."""
    models = {
        "LogisticRegression": LogisticRegression(max_iter=500, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, max_depth=10, n_jobs=-1, random_state=42
        ),
    }

    results, trained_models = [], {}
    for model_name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)

        results.append({
            "Набор признаков": feature_set_name,
            "Кол-во признаков": n_features,
            "Модель": model_name,
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
            "PR-AUC": round(average_precision_score(y_test, y_prob), 4),
            f"F1 (th={threshold})": round(f1_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall": round(recall_score(y_test, y_pred), 4),
            "Время обучения (с)": round(train_time, 2),
        })
        trained_models[model_name] = (model, y_prob)
    return results, trained_models


def main():
    print("=" * 75)
    print("ШАГ 3.2: ОБУЧЕНИЕ НА 100% ВЫБОРКЕ, ТЮНИНГ И СОХРАНЕНИЕ ТОП-3 МОДЕЛЕЙ")
    print("=" * 75)

    artifacts = joblib.load("selection_artifacts.pkl")
    X_train_scaled = artifacts["X_train_scaled"]
    X_test_scaled = artifacts["X_test_scaled"]
    y_train = artifacts["y_train"]
    y_test = artifacts["y_test"]
    scaler = artifacts["scaler"]
    feature_names = artifacts["feature_names"]
    selected_subsets = artifacts["selected_subsets"]
    top2_names = artifacts["top2_names"]
    dataset_info = artifacts["dataset_info"]

    baseline_threshold = 0.25
    all_results, models_by_method = [], {}

    # 1. Baseline
    print("\n-> Обучение Baseline на всех признаках...")
    res_all, m_all = evaluate_models(
        X_train_scaled, y_train, X_test_scaled, y_test,
        "Baseline (Все признаки)", len(feature_names), threshold=baseline_threshold
    )
    all_results.extend(res_all)
    models_by_method["Baseline (Все признаки)"] = (
        m_all, list(range(len(feature_names))), feature_names
    )

    # 2. Обучение на 2 лучших наборах
    for method_name in top2_names:
        print(f"-> Обучение моделей на признаках: {method_name}...")
        sel_indices = selected_subsets[method_name]["indices"]
        sel_features = selected_subsets[method_name]["features"]

        res_m, m_dict = evaluate_models(
            X_train_scaled[:, sel_indices], y_train,
            X_test_scaled[:, sel_indices], y_test,
            method_name, len(sel_features), threshold=baseline_threshold
        )
        all_results.extend(res_m)
        models_by_method[method_name] = (m_dict, sel_indices, sel_features)

    results_df = pd.DataFrame(all_results)
    print("\n--- ИТОГОВАЯ ТАБЛИЦА СРАВНЕНИЯ НА ТЕСТОВОЙ ВЫБОРКЕ ---")
    print(results_df.to_string(index=False))
    results_df.to_csv("comparison_results.csv", index=False)

    # ROC-кривые
    plt.figure(figsize=(8, 6))
    for m_label, (m_dict, _, f_list) in models_by_method.items():
        prob = m_dict["HistGradientBoosting"][1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_val = roc_auc_score(y_test, prob)
        plt.plot(fpr, tpr, linewidth=2,
                 label=f"{m_label} ({len(f_list)} призн.) | AUC = {auc_val:.4f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.title("Сравнение ROC-кривых (HistGradientBoosting)")
    plt.xlabel("False Positive Rate (1 - Специфичность)")
    plt.ylabel("True Positive Rate (Чувствительность)")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("roc_comparison.png", dpi=150)
    plt.close()

    # 3. Тюнинг гиперпараметров + OOF-тюнинг порога
    print("\n" + "=" * 75)
    print("ПОДБОР ГИПЕРПАРАМЕТРОВ (RandomizedSearchCV) + ПОРОГ (OOF, F1)")
    print("=" * 75)

    tuning_configs = {
        "LogisticRegression": (
            LogisticRegression(max_iter=500, random_state=42),
            {"C": [0.01, 0.1, 1.0, 10.0], "solver": ["lbfgs", "liblinear"]},
            6,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=42),
            {
                "learning_rate": [0.03, 0.05, 0.1],
                "max_iter": [150, 250, 350],
                "max_leaf_nodes": [15, 31, 63],
                "min_samples_leaf": [20, 50, 100],
                "l2_regularization": [0.0, 0.1, 1.0],
            },
            6,
        ),
        "RandomForest": (
            RandomForestClassifier(n_jobs=-1, random_state=42),
            {
                "n_estimators": [100, 150],
                "max_depth": [8, 12, 16],
                "min_samples_leaf": [10, 30, 50],
                "max_features": ["sqrt", "log2"],
            },
            4,
        ),
    }

    tuning_records, tuned_candidates = [], []
    feature_sets_to_tune = ["Baseline (Все признаки)"] + top2_names

    for method_name in feature_sets_to_tune:
        _, sel_indices, sel_features = models_by_method[method_name]
        X_tr_curr = X_train_scaled[:, sel_indices]
        X_te_curr = X_test_scaled[:, sel_indices]

        print(f"\n>>> Набор признаков: {method_name} ({len(sel_features)} шт.)")

        for model_label, (base_est, param_grid, n_iter_search) in tuning_configs.items():
            t0 = time.time()
            search = RandomizedSearchCV(
                estimator=base_est,
                param_distributions=param_grid,
                n_iter=n_iter_search,
                scoring="roc_auc",
                cv=3,
                random_state=42,
                n_jobs=-1,
            )
            search.fit(X_tr_curr, y_train)
            tuned_est = search.best_estimator_

            t0_th = time.time()
            best_th, best_f1_cv, _ = find_best_threshold(
                tuned_est, X_tr_curr, y_train,
                metric="f1", n_splits=3,
                # subsample=0.25,   # раскомментируйте, если CV слишком долгий
            )
            th_elapsed = time.time() - t0_th
            elapsed = time.time() - t0

            # Метрики на test с индивидуальным порогом
            probs = tuned_est.predict_proba(X_te_curr)[:, 1]
            preds = (probs >= best_th).astype(int)

            # F1 на старом фикс. пороге — для наглядного сравнения в отчёте
            preds_025 = (probs >= baseline_threshold).astype(int)
            f1_025 = f1_score(y_test, preds_025)

            roc_val = roc_auc_score(y_test, probs)
            pr_val = average_precision_score(y_test, probs)
            f1_val = f1_score(y_test, preds)
            prec_val = precision_score(y_test, preds)
            rec_val = recall_score(y_test, preds)

            print(
                f"  [{model_label}] ROC-AUC: {roc_val:.4f} | PR-AUC: {pr_val:.4f} | "
                f"F1: {f1_val:.4f} (th={best_th:.3f}) | "
                f"F1@0.25: {f1_025:.4f} | "
                f"P={prec_val:.4f} R={rec_val:.4f} | "
                f"tuning={elapsed:.1f}s (порог {th_elapsed:.1f}s)"
            )

            record = {
                "Метод отбора": method_name,
                "Кол-во признаков": len(sel_features),
                "Модель": model_label,
                "ROC-AUC (test)": round(roc_val, 4),
                "PR-AUC (test)": round(pr_val, 4),
                "Порог (CV)": round(best_th, 3),
                "F1 (CV, train)": round(best_f1_cv, 4),
                "F1 (test)": round(f1_val, 4),
                "F1 (test, th=0.25)": round(f1_025, 4),
                "Precision": round(prec_val, 4),
                "Recall": round(rec_val, 4),
                "Время подбора (с)": round(elapsed, 2),
                "Лучшие гиперпараметры": json.dumps(search.best_params_, ensure_ascii=False),
            }
            tuning_records.append(record)

            tuned_candidates.append({
                "roc_auc": roc_val,
                "model": tuned_est,
                "model_label": model_label,
                "method_name": method_name,
                "features": sel_features,
                "indices": sel_indices,
                "params": search.best_params_,
                "threshold_tuned": round(best_th, 3),
                "metrics": {
                    "roc_auc": round(float(roc_val), 4),
                    "pr_auc": round(float(pr_val), 4),
                    "f1_score": round(float(f1_val), 4),
                    "f1_score_at_0_25": round(float(f1_025), 4),
                    "precision": round(float(prec_val), 4),
                    "recall": round(float(rec_val), 4),
                    "threshold_tuned_cv": round(float(best_th), 3),
                    "threshold_baseline": baseline_threshold,
                },
            })

    models_tuning_df = pd.DataFrame(tuning_records).sort_values(
        by="ROC-AUC (test)", ascending=False
    )
    print("\n--- СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ ТЮНИНГА ---")
    print(models_tuning_df[[
        "Метод отбора", "Кол-во признаков", "Модель",
        "ROC-AUC (test)", "PR-AUC (test)",
        "Порог (CV)", "F1 (test)", "F1 (test, th=0.25)",
    ]].to_string(index=False))
    models_tuning_df.to_csv("tuning_results.csv", index=False)

    # 4. Сохранение ТОП-3
    tuned_candidates.sort(key=lambda x: x["roc_auc"], reverse=True)
    top3_models = tuned_candidates[:3]

    print("\n" + "=" * 75)
    print("СОХРАНЕНИЕ ТОП-3 ЛУЧШИХ МОДЕЛЕЙ")
    print("=" * 75)

    for rank, item in enumerate(top3_models, start=1):
        winner_model = item["model"]
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        model_class_name = type(winner_model).__name__
        base_filename = f"top{rank}_{model_class_name}_{timestamp}"
        pkl_filename = f"{base_filename}.pkl"
        json_filename = f"{base_filename}.json"

        model_package = {
            "rank": rank,
            "model": winner_model,
            "scaler": scaler,
            "selected_features": item["features"],
            "selected_indices": item["indices"],
            "all_features": feature_names,
            "threshold": item["threshold_tuned"],
        }
        joblib.dump(model_package, pkl_filename)

        metadata = {
            "rank": rank,
            "model_name": model_class_name,
            "created_at": timestamp,
            "feature_selection_method": item["method_name"],
            "selected_features_count": len(item["features"]),
            "selected_features": item["features"],
            "dataset_info": dataset_info,
            "hyperparameters": item["params"],
            "test_metrics": item["metrics"],
            "threshold_tuned_cv": item["threshold_tuned"],
        }
        with open(json_filename, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=4)

        print(
            f"#{rank}: {model_class_name} | {item['method_name']} "
            f"({len(item['features'])} призн.) | ROC-AUC={item['roc_auc']:.4f} | "
            f"th={item['threshold_tuned']:.3f} -> {pkl_filename}"
        )

    print("=" * 75)


if __name__ == "__main__":
    main()
import time
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)


def evaluate_models(X_train, y_train, X_test, y_test, feature_set_name, n_features, threshold=0.25):
    """Обучает базовые классификаторы на переданном наборе признаков и считает метрики на test."""
    models = {
        "LogisticRegression": LogisticRegression(max_iter=500, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, max_depth=10, n_jobs=-1, random_state=42
        ),
    }

    results = []
    trained_models = {}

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

    threshold = 0.25
    all_results = []
    models_by_method = {}

    # 1. Baseline: Все признаки (п. 3.5 курсовой)
    print("\n-> Обучение Baseline на всех признаках...")
    res_all, m_all = evaluate_models(
        X_train_scaled, y_train, X_test_scaled, y_test,
        "Baseline (Все признаки)", len(feature_names), threshold=threshold
    )
    all_results.extend(res_all)
    models_by_method["Baseline (Все признаки)"] = (m_all, list(range(len(feature_names))), feature_names)

    # 2. Обучение на 2 лучших наборах признаков (п. 3.4 курсовой)
    for method_name in top2_names:
        print(f"-> Обучение моделей на признаках: {method_name}...")
        sel_indices = selected_subsets[method_name]["indices"]
        sel_features = selected_subsets[method_name]["features"]

        res_m, m_dict = evaluate_models(
            X_train_scaled[:, sel_indices], y_train,
            X_test_scaled[:, sel_indices], y_test,
            method_name, len(sel_features), threshold=threshold
        )
        all_results.extend(res_m)
        models_by_method[method_name] = (m_dict, sel_indices, sel_features)

    results_df = pd.DataFrame(all_results)
    print("\n--- ИТОГОВАЯ ТАБЛИЦА СРАВНЕНИЯ НА 100 000 ТЕСТОВЫХ СТРОК ---")
    print(results_df.to_string(index=False))
    results_df.to_csv("comparison_results.csv", index=False)

    # График 4: Сравнение ROC-кривых на 100% выборке
    plt.figure(figsize=(8, 6))
    for m_label, (m_dict, _, f_list) in models_by_method.items():
        prob = m_dict["HistGradientBoosting"][1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_val = roc_auc_score(y_test, prob)
        plt.plot(fpr, tpr, linewidth=2, label=f"{m_label} ({len(f_list)} призн.) | AUC = {auc_val:.4f}")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.title("Сравнение ROC-кривых на 100% выборке (HistGradientBoosting)")
    plt.xlabel("False Positive Rate (1 - Специфичность)")
    plt.ylabel("True Positive Rate (Чувствительность)")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("roc_comparison.png", dpi=150)
    plt.close()

    # 3. Подбор гиперпараметров для всех моделей (п. 3.6 курсовой)
    print("\n" + "=" * 75)
    print("ПОДБОР ГИПЕРПАРАМЕТРОВ ДЛЯ ВСЕХ МОДЕЛЕЙ (RandomizedSearchCV)")
    print("=" * 75)

    tuning_configs = {
        "LogisticRegression": (
            LogisticRegression(max_iter=500, random_state=42),
            {
                "C": [0.01, 0.1, 1.0, 10.0],
                "solver": ["lbfgs", "liblinear"],
            },
            6,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=42),
            {
                "learning_rate": [0.03, 0.05, 0.1],
                "max_iter": list((150, 250, 350)),
                "max_leaf_nodes": list((15, 31, 63)),
                "min_samples_leaf": list((20, 50, 100)),
                "l2_regularization": [0.0, 0.1, 1.0],
            },
            6,
        ),
        "RandomForest": (
            RandomForestClassifier(n_jobs=-1, random_state=42),
            {
                "n_estimators": list((100, 150)),
                "max_depth": list((8, 12, 16)),
                "min_samples_leaf": list((10, 30, 50)),
                "max_features": ["sqrt", "log2"],
            },
            4,
        ),
    }

    tuning_records = []
    tuned_candidates = []

    # Прогоняем тюнинг по всем вариантам признаков (Baseline + 2 победителя отбора)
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
            elapsed = time.time() - t0

            tuned_est = search.best_estimator_
            probs = tuned_est.predict_proba(X_te_curr)[:, 1]
            preds = (probs >= threshold).astype(int)

            roc_val = roc_auc_score(y_test, probs)
            pr_val = average_precision_score(y_test, probs)
            f1_val = f1_score(y_test, preds)
            prec_val = precision_score(y_test, preds)
            rec_val = recall_score(y_test, preds)

            print(
                f"  [{model_label}] ROC-AUC: {roc_val:.4f} | PR-AUC: {pr_val:.4f} | "
                f"F1: {f1_val:.4f} | Время: {elapsed:.1f}с | Параметры: {search.best_params_}"
            )

            record = {
                "Метод отбора": method_name,
                "Кол-во признаков": len(sel_features),
                "Модель": model_label,
                "ROC-AUC (test)": round(roc_val, 4),
                "PR-AUC (test)": round(pr_val, 4),
                f"F1 (th={threshold})": round(f1_val, 4),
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
                "metrics": {
                    "roc_auc": round(float(roc_val), 4),
                    "pr_auc": round(float(pr_val), 4),
                    "f1_score_th_025": round(float(f1_val), 4),
                    "precision": round(float(prec_val), 4),
                    "recall": round(float(rec_val), 4),
                    "threshold": threshold,
                },
            })

    models_tuning_df = pd.DataFrame(tuning_records).sort_values(by="ROC-AUC (test)", ascending=False)
    print("\n--- СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ ТЮНИНГА ГИПЕРПАРАМЕТРОВ ---")
    print(models_tuning_df[["Метод отбора", "Кол-во признаков", "Модель", "ROC-AUC (test)", "PR-AUC (test)", f"F1 (th={threshold})", "Время подбора (с)"]].to_string(index=False))
    models_tuning_df.to_csv("tuning_results.csv", index=False)

    # 4. Сохранение ТОП-3 лучших моделей с версионированием (п. 3.7 курсовой)
    tuned_candidates.sort(key=lambda x: x["roc_auc"], reverse=True)
    top3_models = tuned_candidates[:3]

    print("\n" + "=" * 75)
    print("СОХРАНЕНИЕ ТОП-3 ЛУЧШИХ МОДЕЛЕЙ (ВЕРСИОНИРОВАНИЕ ПО ДАТЕ И ВРЕМЕНИ)")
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
            "threshold": threshold,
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
        }
        with open(json_filename, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=4)

        print(
            f"#{rank}: {model_class_name} | Признаки: {item['method_name']} "
            f"({len(item['features'])} шт.) | ROC-AUC: {item['roc_auc']:.4f} -> {pkl_filename}"
        )

    print("=" * 75)


if __name__ == "__main__":
    main()
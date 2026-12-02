import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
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

# Импортируем все три модуля отбора признаков
from lasso_selector import LassoFeatureSelector
from dfs_selector import DFSFeatureSelector
from gp_selector import SymbolicRegressionSelector


def evaluate_models(X_train, y_train, X_test, y_test, feature_set_name, n_features):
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
        y_pred = (y_prob >= 0.25).astype(int)

        results.append({
            "Набор признаков": feature_set_name,
            "Кол-во признаков": n_features,
            "Модель": model_name,
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
            "PR-AUC": round(average_precision_score(y_test, y_prob), 4),
            "F1 (th=0.25)": round(f1_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall": round(recall_score(y_test, y_pred), 4),
            "Время обучения (с)": round(train_time, 2),
        })
        trained_models[model_name] = (model, y_prob)

    return results, trained_models


def main():
    print("=" * 75)
    print("ЭТАП 2: ОТБОР ПРИЗНАКОВ НА 2% ВЫБОРКЕ (LASSO, DFS, GP) И ОБУЧЕНИЕ НА 100%")
    print("=" * 75)

    # 1. Загрузка данных и защита от утечки (Data Leakage)
    df = pd.read_csv("circulation_preprocessed.csv")
    target_col = "ascvd_event"
    leak_cols = [
        "ascvd_event", "time_ascvd_yrs",
        "hf_event", "time_hf_yrs",
        "af_event", "time_af_yrs",
    ]

    X = df.drop(columns=[c for c in leak_cols if c in df.columns])
    y = df[target_col].values
    feature_names = X.columns.tolist()
    print(f"Всего строк: {len(df)} | Признаков: {len(feature_names)} | Класс 1: {y.mean():.2%}")

    # 2. Разбиение на Train (80% = 400k) и Test (20% = 100k) со стратификацией
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X.values, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # ------------------------------------------------------------------
    # 3. ВЫДЕЛЕНИЕ 2% СТРАТИФИЦИРОВАННОЙ ВЫБОРКИ ДЛЯ ОТБОРА ПРИЗНАКОВ
    # ------------------------------------------------------------------
    X_sub2, _, y_sub2, _ = train_test_split(
        X_train_scaled, y_train, train_size=0.02, stratify=y_train, random_state=42
    )
    X_sub_tr, X_sub_val, y_sub_tr, y_sub_val = train_test_split(
        X_sub2, y_sub2, test_size=0.25, stratify=y_sub2, random_state=42
    )
    print(f"\nВыборка 2% для отбора признаков: {len(X_sub2)} строк (train={len(X_sub_tr)}, val={len(X_sub_val)})")

    # А. Встроенный метод: LASSO (L1)
    print("\n" + "-" * 75)
    t0 = time.time()
    lasso = LassoFeatureSelector(C=0.03, threshold=1e-3, max_iter=500, random_state=42)
    lasso.fit(X_sub_tr, y_sub_tr, feature_names=feature_names)
    lasso_time = time.time() - t0

    # Б. Комбинаторный метод: Поиск в глубину (DFS / Branch & Bound)
    print("\n" + "-" * 75)
    t0 = time.time()
    dfs = DFSFeatureSelector(max_features=8, min_improvement=0.0005, max_evaluations=800, random_state=42)
    dfs.fit(X_sub_tr, y_sub_tr, feature_names=feature_names)
    dfs_time = time.time() - t0

    # В. Эволюционный метод: Символьная регрессия (GP)
    print("\n" + "-" * 75)
    t0 = time.time()
    gp = SymbolicRegressionSelector(
        population_size=120,
        generations=40,
        max_depth=4,
        tournament_size=5,
        crossover_prob=0.7,
        mutation_prob=0.25,
        parsimony_coeff=0.002,
        sample_size=None,  # Данные уже ограничены 2%
        random_state=42,
    )
    gp.fit(X_sub_tr, y_sub_tr, feature_names=feature_names)
    gp_time = time.time() - t0
    best_formula = gp.best_individual_.to_formula(feature_names)

    # ------------------------------------------------------------------
    # 4. СРАВНЕНИЕ ВСЕХ 3 МЕТОДОВ НА ВАЛИДАЦИИ 2% И ВЫБОР 2 ЛУЧШИХ
    # ------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("СРАВНЕНИЕ 3 АЛГОРИТМОВ ОТБОРА ПРИЗНАКОВ НА 2% ВЫБОРКЕ")
    print("=" * 75)

    selectors_pool = {
        "LASSO (L1)": (lasso, lasso_time),
        "DFS (Branch & Bound)": (dfs, dfs_time),
        "GP (Символьная регрессия)": (gp, gp_time),
    }

    selection_summary = []
    for name, (sel, elapsed) in selectors_pool.items():
        if len(sel.selected_indices_) == 0:
            sel.selected_indices_ = [0]
            sel.selected_features_ = [feature_names[0]]

        eval_clf = LogisticRegression(max_iter=500, random_state=42)
        eval_clf.fit(sel.transform(X_sub_tr), y_sub_tr)
        val_probs = eval_clf.predict_proba(sel.transform(X_sub_val))[:, 1]
        val_auc = roc_auc_score(y_sub_val, val_probs)
        val_pr = average_precision_score(y_sub_val, val_probs)

        selection_summary.append({
            "Алгоритм отбора": name,
            "Кол-во признаков": len(sel.selected_features_),
            "ROC-AUC (val 2%)": round(val_auc, 4),
            "PR-AUC (val 2%)": round(val_pr, 4),
            "Время отбора (с)": round(elapsed, 2),
            "Отобранные признаки": ", ".join(sel.selected_features_),
        })

    sel_df = pd.DataFrame(selection_summary).sort_values(by="ROC-AUC (val 2%)", ascending=False)
    print(sel_df[["Алгоритм отбора", "Кол-во признаков", "ROC-AUC (val 2%)", "PR-AUC (val 2%)", "Время отбора (с)"]].to_string(index=False))
    sel_df.to_csv("feature_selection_2pct_results.csv", index=False)

    # Автоматически выбираем ТОП-2 лучших алгоритма отбора по ROC-AUC
    top2_names = sel_df["Алгоритм отбора"].head(2).tolist()
    print(f"\n>>> Выбраны 2 лучших алгоритма для обучения на 100% выборки: {top2_names}")

    # ------------------------------------------------------------------
    # 5. ОБУЧЕНИЕ МОДЕЛЕЙ НА 100% ДАННЫХ (BASELINE + 2 ЛУЧШИХ ОТБОРА)
    # ------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("ОБУЧЕНИЕ И СРАВНЕНИЕ МОДЕЛЕЙ НА ПОЛНОЙ ВЫБОРКЕ (400k TRAIN / 100k TEST)")
    print("=" * 75)

    all_results = []
    models_by_method = {}

    # А. Baseline: Все признаки (пункт 3.5 курсовой)
    res_all, m_all = evaluate_models(
        X_train_scaled, y_train, X_test_scaled, y_test,
        "Baseline (Все признаки)", len(feature_names)
    )
    all_results.extend(res_all)
    models_by_method["Baseline (Все признаки)"] = (m_all, list(range(len(feature_names))), feature_names)

    # Б. Два победивших метода отбора
    for method_name in top2_names:
        sel = selectors_pool[method_name][0]
        X_tr_sel = sel.transform(X_train_scaled)
        X_te_sel = sel.transform(X_test_scaled)

        res_m, m_dict = evaluate_models(
            X_tr_sel, y_train, X_te_sel, y_test,
            method_name, len(sel.selected_features_)
        )
        all_results.extend(res_m)
        models_by_method[method_name] = (m_dict, sel.selected_indices_, sel.selected_features_)

    results_df = pd.DataFrame(all_results)
    print("\n--- ИТОГОВАЯ ТАБЛИЦА СРАВНЕНИЯ НА 100 000 ТЕСТОВЫХ СТРОК ---")
    print(results_df.to_string(index=False))
    results_df.to_csv("comparison_results.csv", index=False)

    # ------------------------------------------------------------------
    # 6. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
    # ------------------------------------------------------------------
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(gp.history_) + 1), gp.history_, marker="o", linewidth=2, color="#1f77b4")
    plt.title("Сходимость эволюционного алгоритма (Символьная регрессия GP)")
    plt.xlabel("Поколение")
    plt.ylabel("Fitness (ROC-AUC - штраф за сложность)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("gp_convergence.png", dpi=150)
    plt.close()

    top_lasso = lasso.get_top_features(15).iloc[::-1]
    colors = ["#d62728" if c > 0 else "#2ca02c" for c in top_lasso["coef"]]
    plt.figure(figsize=(10, 6))
    plt.barh(top_lasso["feature"], top_lasso["coef"], color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title("Топ-15 признаков по коэффициентам LASSO (на 2% выборке)")
    plt.xlabel("Коэффициент модели")
    plt.tight_layout()
    plt.savefig("lasso_feature_importance.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    for m_label, (m_dict, _, f_list) in models_by_method.items():
        prob = m_dict["HistGradientBoosting"][1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_val = roc_auc_score(y_test, prob)
        plt.plot(fpr, tpr, linewidth=2, label=f"{m_label} ({len(f_list)} призм.) | AUC = {auc_val:.4f}")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.title("Сравнение ROC-кривых на 100% выборке (HistGradientBoosting)")
    plt.xlabel("False Positive Rate (1 - Специфичность)")
    plt.ylabel("True Positive Rate (Чувствительность)")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("roc_comparison.png", dpi=150)
    plt.close()
    # ------------------------------------------------------------------
    # 7. ПОДБОР ГИПЕРПАРАМЕТРОВ ДЛЯ ЛУЧШЕГО ИЗ 2 ОТОБРАННЫХ МЕТОДОВ (ПУНКТ 3.6)
    # ------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("ПОДБОР ГИПЕРПАРАМЕТРОВ ДЛЯ ЛУЧШЕЙ МОДЕЛИ (RandomizedSearchCV)")
    print("=" * 75)
    best_sel_name = max(
        top2_names,
        key=lambda name: roc_auc_score(y_test, models_by_method[name][0]["HistGradientBoosting"][1])
    )
    _, best_indices, best_features = models_by_method[best_sel_name]
    print(f"Победитель для финального тюнинга: {best_sel_name} ({len(best_features)} признаков)")
    X_tr_best = X_train_scaled[:, best_indices]
    X_te_best = X_test_scaled[:, best_indices]
    param_dist = {
        "learning_rate": [0.03, 0.05, 0.1],
        "max_iter": list((150, 250, 350)),
        "max_leaf_nodes": list((15, 31, 63)),
        "min_samples_leaf": list((20, 50, 100)),
        "l2_regularization": [0.0, 0.1, 1.0],
    }
    search = RandomizedSearchCV(
        HistGradientBoostingClassifier(random_state=42),
        param_distributions=param_dist,
        n_iter=8,
        scoring="roc_auc",
        cv=3,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_tr_best, y_train)
    tuned_model = search.best_estimator_
    tuned_probs = tuned_model.predict_proba(X_te_best)[:, 1]
    tuned_preds = (tuned_probs >= 0.25).astype(int)
    print(f"Лучшие гиперпараметры: {search.best_params_}")
    print(f"Тюнингованная модель -> ROC-AUC: {roc_auc_score(y_test, tuned_probs):.4f} | "
        f"PR-AUC: {average_precision_score(y_test, tuned_probs):.4f} | "
        f"F1 (th=0.25): {f1_score(y_test, tuned_preds):.4f}")
    
    # ------------------------------------------------------------------
    # 8. СОХРАНЕНИЕ АРТЕФАКТОВ ДЛЯ ПРИЛОЖЕНИЯ (ГЛАВА 4)
    # ------------------------------------------------------------------
    artifacts = {
        "model": tuned_model,
        "scaler": scaler,
        "best_method": best_sel_name,
        "selected_features": best_features,
        "selected_indices": best_indices,
        "all_features": feature_names,
        "gp_formula": best_formula,
        "threshold": 0.25,
    }
    joblib.dump(artifacts, "ascvd_model_bundle.joblib")
    print("\nВсе артефакты успешно сохранены в 'ascvd_model_bundle.joblib'!")

if __name__ == "__main__": main()
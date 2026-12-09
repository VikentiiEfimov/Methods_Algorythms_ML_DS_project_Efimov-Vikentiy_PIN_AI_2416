import io
import time
import contextlib
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from lasso_selector import LassoFeatureSelector
from dfs_selector import DFSFeatureSelector
from gp_selector import SymbolicRegressionSelector


def get_base_evaluator(random_state=42):
    """Единый базовый классификатор для объективного сравнения подмножеств признаков."""
    return HistGradientBoostingClassifier(
        max_iter=50, max_depth=4, learning_rate=0.08, random_state=random_state
    )


def tune_feature_selectors(X_tr, y_tr, X_val, y_val, feature_names):
    """Перебирает гиперпараметры для LASSO, DFS и GP на 2% выборке."""
    tuning_logs = []
    best_selectors = {}

    def eval_selector(sel, method_name, params_str, elapsed):
        if len(sel.selected_indices_) == 0:
            sel.selected_indices_ = [0]
            sel.selected_features_ = [feature_names[0]]

        clf = get_base_evaluator(random_state=42)
        clf.fit(sel.transform(X_tr), y_tr)
        probs = clf.predict_proba(sel.transform(X_val))[:, 1]

        auc = roc_auc_score(y_val, probs)
        pr = average_precision_score(y_val, probs)
        tuning_logs.append({
            "Алгоритм": method_name,
            "Параметры": params_str,
            "Признаков": len(sel.selected_features_),
            "ROC-AUC (val)": round(auc, 4),
            "PR-AUC (val)": round(pr, 4),
            "Время (с)": round(elapsed, 2),
        })
        return auc, elapsed

    # 1. Перебор для LASSO (L1) — встроенный метод (п. 3.1)
    print("-> [3.1] Подбор параметров LASSO (L1)...")
    best_lasso_auc = -1.0
    for C in (0.005, 0.01, 0.03, 0.05, 0.1):
        for th in (1e-4, 1e-3):
            t0 = time.time()
            sel = LassoFeatureSelector(C=C, threshold=th, max_iter=500, random_state=42)
            with contextlib.redirect_stdout(io.StringIO()):
                sel.fit(X_tr, y_tr, feature_names=feature_names)
            elapsed = time.time() - t0
            auc, _ = eval_selector(sel, "LASSO (L1)", f"C={C}, th={th}", elapsed)
            if auc > best_lasso_auc:
                best_lasso_auc = auc
                best_selectors["LASSO (L1)"] = (sel, elapsed)

    # 2. Перебор для DFS (Branch & Bound) — комбинаторный метод (п. 3.2)
    print("-> [3.2] Подбор параметров DFS (Branch & Bound)...")
    best_dfs_auc = -1.0
    for max_f in (5, 8, 12):
        for min_imp in (0.0002, 0.001):
            t0 = time.time()
            sel = DFSFeatureSelector(
                max_features=max_f, min_improvement=min_imp, max_evaluations=800, random_state=42
            )
            with contextlib.redirect_stdout(io.StringIO()):
                sel.fit(X_tr, y_tr, feature_names=feature_names)
            elapsed = time.time() - t0
            auc, _ = eval_selector(
                sel, "DFS (Branch & Bound)", f"max_f={max_f}, imp={min_imp}", elapsed
            )
            if auc > best_dfs_auc:
                best_dfs_auc = auc
                best_selectors["DFS (Branch & Bound)"] = (sel, elapsed)

    # 3. Перебор для GP (Символьная регрессия) — эволюционный метод (п. 3.3)
    print("-> [3.3] Подбор параметров GP (Символьная регрессия)...")
    best_gp_auc = -1.0
    for parsimony in (0.0005, 0.002):
        for depth in (3, 5):
            t0 = time.time()
            sel = SymbolicRegressionSelector(
                population_size=120,
                generations=40,
                max_depth=depth,
                parsimony_coeff=parsimony,
                sample_size=None,
                random_state=42,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                sel.fit(X_tr, y_tr, feature_names=feature_names)
            elapsed = time.time() - t0
            auc, _ = eval_selector(
                sel, "GP (Символьная регрессия)", f"depth={depth}, штраф={parsimony}", elapsed
            )
            if auc > best_gp_auc:
                best_gp_auc = auc
                best_selectors["GP (Символьная регрессия)"] = (sel, elapsed)

    logs_df = pd.DataFrame(tuning_logs)
    logs_df.to_csv("selectors_hyperparam_tuning.csv", index=False)
    print("\n--- РЕЗУЛЬТАТЫ ПОДБОРА ПАРАМЕТРОВ СЕЛЕКТОРОВ ---")
    print(logs_df.to_string(index=False))
    return best_selectors, logs_df


def save_selection_plots(tuning_df, gp, lasso):
    """Сохраняет графики отбора признаков для Главы 3."""
    # График 1: Зависимость ROC-AUC от числа признаков
    plt.figure(figsize=(9, 5))
    for alg_name, group in tuning_df.groupby("Алгоритм"):
        group_sorted = group.sort_values("Признаков")
        plt.plot(
            group_sorted["Признаков"],
            group_sorted["ROC-AUC (val)"],
            marker="o",
            linewidth=2,
            label=alg_name,
        )
    plt.title("Зависимость качества (ROC-AUC) от числа отобранных признаков")
    plt.xlabel("Количество отобранных признаков")
    plt.ylabel("ROC-AUC на валидации (2%)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("selectors_tuning_plot.png", dpi=150)
    plt.close()

    # График 2: Сходимость эволюционного алгоритма GP
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(gp.history_) + 1), gp.history_, marker="o", linewidth=2, color="#1f77b4")
    plt.title("Сходимость лучшей конфигурации GP (Символьная регрессия)")
    plt.xlabel("Поколение")
    plt.ylabel("Fitness (ROC-AUC - штраф за сложность)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("gp_convergence.png", dpi=150)
    plt.close()

    # График 3: Топ-15 признаков по коэффициентам LASSO
    top_lasso = lasso.get_top_features(15).iloc[::-1]
    colors = ["#d62728" if c > 0 else "#2ca02c" for c in top_lasso["coef"]]
    plt.figure(figsize=(10, 6))
    plt.barh(top_lasso["feature"], top_lasso["coef"], color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title(f"Топ-15 признаков по коэффициентам LASSO (C={lasso.C})")
    plt.xlabel("Коэффициент модели")
    plt.tight_layout()
    plt.savefig("lasso_feature_importance.png", dpi=150)
    plt.close()


def main():
    print("=" * 75)
    print("ШАГ 3.1: ПОДБОР ПАРАМЕТРОВ ОТБОРА ПРИЗНАКОВ НА 2% ВЫБОРКЕ")
    print("=" * 75)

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

    # Разбиение на Train (80%) и Test (20%) со стратификацией
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X.values, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # Выделение 2% стратифицированной выборки (8000 строк: 6000 train, 2000 val)
    X_sub2, _, y_sub2, _ = train_test_split(
        X_train_scaled, y_train, train_size=0.02, stratify=y_train, random_state=42
    )
    X_sub_tr, X_sub_val, y_sub_tr, y_sub_val = train_test_split(
        X_sub2, y_sub2, test_size=0.25, stratify=y_sub2, random_state=42
    )
    print(f"\nВыборка 2% для отбора признаков: {len(X_sub2)} строк (train={len(X_sub_tr)}, val={len(X_sub_val)})")
    print("-" * 75)

    selectors_pool, tuning_df = tune_feature_selectors(
        X_sub_tr, y_sub_tr, X_sub_val, y_sub_val, feature_names
    )

    lasso = selectors_pool["LASSO (L1)"][0]
    gp = selectors_pool["GP (Символьная регрессия)"][0]
    best_formula = gp.best_individual_.to_formula(feature_names)
    print(f"\nЛучшая формула GP: {best_formula}")

    # Сравнение 3 лучших конфигураций на валидации 2%
    print("\n" + "=" * 75)
    print("СРАВНЕНИЕ ЛУЧШИХ КОНФИГУРАЦИЙ 3 АЛГОРИТМОВ НА 2% ВЫБОРКЕ")
    print("=" * 75)

    selection_summary = []
    selected_subsets = {}

    for name, (sel, elapsed) in selectors_pool.items():
        eval_clf = get_base_evaluator(random_state=42)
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
        selected_subsets[name] = {
            "indices": sel.selected_indices_,
            "features": sel.selected_features_,
        }

    sel_df = pd.DataFrame(selection_summary).sort_values(by="ROC-AUC (val 2%)", ascending=False)
    print(sel_df[["Алгоритм отбора", "Кол-во признаков", "ROC-AUC (val 2%)", "PR-AUC (val 2%)", "Время отбора (с)"]].to_string(index=False))
    sel_df.to_csv("feature_selection_2pct_results.csv", index=False)

    top2_names = sel_df["Алгоритм отбора"].head(2).tolist()
    print(f"\n>>> Выбраны 2 лучших алгоритма для этапа обучения на 100%: {top2_names}")

    save_selection_plots(tuning_df, gp, lasso)

    # Сохраняем все артефакты для шага 3.2
    artifacts = {
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": feature_names,
        "selected_subsets": selected_subsets,
        "top2_names": top2_names,
        "dataset_info": {
            "total_samples": int(len(df)),
            "selection_subsample_rows": int(len(X_sub2)),
            "train_samples": int(len(X_train_raw)),
            "test_samples": int(len(X_test_raw)),
            "positive_class_ratio": round(float(y.mean()), 4),
        },
    }
    joblib.dump(artifacts, "selection_artifacts.pkl")
    print("\nАртефакты отбора успешно сохранены в 'selection_artifacts.pkl'!")


if __name__ == "__main__":
    main()
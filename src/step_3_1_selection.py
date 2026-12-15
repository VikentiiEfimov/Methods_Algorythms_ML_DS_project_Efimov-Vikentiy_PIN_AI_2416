import io
import time
import contextlib
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from lasso_selector import LassoFeatureSelector
from dfs_selector import DFSFeatureSelector
from gp_selector import SymbolicRegressionSelector


def get_evaluator(kind: str = "lr", random_state: int = 42):
    """Возвращает один из трёх базовых классификаторов-оценщиков."""
    kind = kind.lower()
    if kind == "lr":
        return LogisticRegression(max_iter=1000, random_state=random_state)
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=100, max_depth=4, learning_rate=0.08,
            min_samples_leaf=50, l2_regularization=1.0,
            random_state=random_state,
        )
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=30,
            n_jobs=-1, random_state=random_state,
        )
    raise ValueError(f"Unknown evaluator kind: {kind!r}")


def cv_auc_of_selector(sel, X, y, kind="lr", n_splits=3):
    """
    Средний ROC-AUC по 3 фолдам для подмножества признаков,
    отобранного уже обученным селектором `sel`.

    ВНИМАНИЕ: селектор обучен на подвыборке X_sub_tr ⊂ X, поэтому
    фолды, содержащие X_sub_tr в валидации, слегка оптимистичны.
    Для относительного сравнения гиперпараметров это допустимо
    (все селекторы видят одну и ту же подвыборку), но std НЕ
    интерпретируйте как «честный» CI.
    """
    X_sel = sel.transform(X)
    if X_sel.shape[1] == 0:
        return 0.5, 0.0

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    clf = get_evaluator(kind)
    scores = cross_val_score(clf, X_sel, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    return float(scores.mean()), float(scores.std())


def tune_feature_selectors(X_tr, y_tr, X_cv, y_cv, feature_names):
    """
    Перебирает гиперпараметры для LASSO, DFS и GP.
    Селектор обучается на X_tr, оценивается через CV на X_cv (2% выборка).
    """
    tuning_logs = []
    best_selectors = {}

    def eval_selector(sel, method_name, params_str, elapsed):
        if len(sel.selected_indices_) == 0:
            sel.selected_indices_ = [0]
            sel.selected_features_ = [feature_names[0]]

        # CV оценщик = LR
        auc, auc_std = cv_auc_of_selector(sel, X_cv, y_cv, kind="lr")

        tuning_logs.append({
            "Алгоритм": method_name,
            "Параметры": params_str,
            "Признаков": len(sel.selected_features_),
            "ROC-AUC (CV)": round(auc, 4),
            "ROC-AUC std": round(auc_std, 4),
            "Время (с)": round(elapsed, 2),
        })
        return auc, elapsed

    # 1. LASSO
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

    # 2. DFS
    print("-> [3.2] Подбор параметров DFS (Branch & Bound)...")
    best_dfs_auc = -1.0
    for max_f in (5, 8, 12):
        for min_imp in (0.0002, 0.001):
            t0 = time.time()
            sel = DFSFeatureSelector(
                max_features=max_f, min_improvement=min_imp,
                max_evaluations=800, random_state=42,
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

    # 3. GP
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


# финальная таблица 3×3
def compare_selectors_on_evaluators(selectors_pool, X_fit, y_fit, X_val, y_val,
                                     evaluators=("lr", "hgb", "rf")):
    """
    Сравнивает победителей трёх селекторов на одной валидационной выборке
    с использованием трёх разных базовых классификаторов.
    """
    rows = []
    for sel_name, (sel, _) in selectors_pool.items():
        X_fit_sel = sel.transform(X_fit)
        X_val_sel = sel.transform(X_val)
        for kind in evaluators:
            clf = get_evaluator(kind)
            clf.fit(X_fit_sel, y_fit)
            probs = clf.predict_proba(X_val_sel)[:, 1]
            rows.append({
                "Селектор": sel_name,
                "Оценщик": kind.upper(),
                "Признаков": X_val_sel.shape[1],
                "ROC-AUC": round(roc_auc_score(y_val, probs), 4),
                "PR-AUC": round(average_precision_score(y_val, probs), 4),
            })
    return pd.DataFrame(rows).sort_values(["Селектор", "Оценщик"])


def save_selection_plots(tuning_df, gp, lasso):
    """Сохраняет графики отбора признаков для Главы 3."""
    # График 1: ROC-AUC от числа признаков
    plt.figure(figsize=(9, 5))
    for alg_name, group in tuning_df.groupby("Алгоритм"):
        group_sorted = group.sort_values("Признаков")
        plt.plot(
            group_sorted["Признаков"],
            group_sorted["ROC-AUC (CV)"],
            marker="o", linewidth=2, label=alg_name,
        )
    plt.title("Зависимость качества (ROC-AUC) от числа отобранных признаков")
    plt.xlabel("Количество отобранных признаков")
    plt.ylabel("ROC-AUC (3-fold CV, LR-оценщик)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("selectors_tuning_plot.png", dpi=150)
    plt.close()

    # График 2: сходимость GP
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(gp.history_) + 1), gp.history_,
             marker="o", linewidth=2, color="#1f77b4")
    plt.title("Сходимость лучшей конфигурации GP (Символьная регрессия)")
    plt.xlabel("Поколение")
    plt.ylabel("Fitness (ROC-AUC - штраф за сложность)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("gp_convergence.png", dpi=150)
    plt.close()

    # График 3: топ-15 LASSO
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

    # 2% выборка = 8000 строк; X_sub_tr (6000) для обучения селектора,
    # X_sub2 (8000) для CV-оценки, X_sub_val (2000) для финальной таблицы 3×3
    X_sub2, _, y_sub2, _ = train_test_split(
        X_train_scaled, y_train, train_size=0.02, stratify=y_train, random_state=42
    )
    X_sub_tr, X_sub_val, y_sub_tr, y_sub_val = train_test_split(
        X_sub2, y_sub2, test_size=0.25, stratify=y_sub2, random_state=42
    )
    print(f"\nВыборка 2%: {len(X_sub2)} (train={len(X_sub_tr)}, val={len(X_sub_val)})")

    # CV по X_sub2, а не split по X_sub_val
    selectors_pool, tuning_df = tune_feature_selectors(
        X_sub_tr, y_sub_tr, X_sub2, y_sub2, feature_names
    )

    lasso = selectors_pool["LASSO (L1)"][0]
    gp = selectors_pool["GP (Символьная регрессия)"][0]
    best_formula = gp.best_individual_.to_formula(feature_names)
    print(f"\nЛучшая формула GP: {best_formula}")

    # финальная таблица 3×3
    print("\n" + "=" * 75)
    print("СРАВНЕНИЕ 3 СЕЛЕКТОРОВ × 3 ОЦЕНЩИКА НА 2% ВЫБОРКЕ")
    print("=" * 75)

    final_table = compare_selectors_on_evaluators(
        selectors_pool, X_sub_tr, y_sub_tr, X_sub_val, y_sub_val,
        evaluators=("lr", "hgb", "rf"),
    )
    print(final_table.to_string(index=False))
    final_table.to_csv("selectors_x_evaluators_3x3.csv", index=False)

    # Выбор топ-2 по среднему ROC-AUC через все 3 оценщика
    best_per_selector = (
        final_table.groupby("Селектор")["ROC-AUC"].mean().sort_values(ascending=False)
    )
    top2_names = best_per_selector.head(2).index.tolist()
    print(f"\n>>> Средний ROC-AUC по 3 оценщикам:\n{best_per_selector.round(4)}")
    print(f">>> Выбраны 2 лучших алгоритма: {top2_names}")

    # Для шага 3.2 сохраняем индексы/имена признаков
    selected_subsets = {}
    for name, (sel, _) in selectors_pool.items():
        selected_subsets[name] = {
            "indices": sel.selected_indices_,
            "features": sel.selected_features_,
        }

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
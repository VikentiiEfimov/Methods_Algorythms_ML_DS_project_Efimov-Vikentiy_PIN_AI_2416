import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


class DFSFeatureSelector:
    def __init__(self, max_features=8, min_improvement=0.0005, max_evaluations=800, random_state=42):
        self.max_features = max_features
        self.min_improvement = min_improvement
        self.max_evaluations = max_evaluations
        self.random_state = random_state

        self.best_score_ = 0.0
        self.selected_indices_ = []
        self.selected_features_ = []
        self.evaluations_ = 0

    def _evaluate_subset(self, X_tr, y_tr, X_val, y_val, indices):
        self.evaluations_ += 1
        clf = HistGradientBoostingClassifier(
            max_iter=40, max_depth=4, learning_rate=0.08, random_state=self.random_state
        )
        clf.fit(X_tr[:, indices], y_tr)
        preds = clf.predict_proba(X_val[:, indices])[:, 1]
        return roc_auc_score(y_val, preds)

    def fit(self, X, y, feature_names=None):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int32)
        n_samples, n_features = X_arr.shape

        if feature_names is None:
            feature_names = [f"x_{i}" for i in range(n_features)]
        self.feature_names_ = list(feature_names)

        print(f"Запуск DFS (Branch & Bound): max_features={self.max_features}, выборка={n_samples} строк...")

        X_tr_in, X_val_in, y_tr_in, y_val_in = train_test_split(
            X_arr, y_arr, test_size=0.25, stratify=y_arr, random_state=self.random_state
        )

        # Сортируем признаки по индивидуальному ROC-AUC для эффективного отсечения ветвей
        single_scores = []
        for i in range(n_features):
            score = self._evaluate_subset(X_tr_in, y_tr_in, X_val_in, y_val_in, [i])
            single_scores.append((i, score))

        single_scores.sort(key=lambda x: x[1], reverse=True)
        ordered_indices = [idx for idx, _ in single_scores]

        self.selected_indices_ = [ordered_indices[0]]
        self.best_score_ = single_scores[0][1]

        def dfs(current_subset, current_score, start_pos):
            if self.evaluations_ >= self.max_evaluations or len(current_subset) >= self.max_features:
                return

            for pos in range(start_pos, len(ordered_indices)):
                if self.evaluations_ >= self.max_evaluations:
                    break

                next_feat = ordered_indices[pos]
                new_subset = current_subset + [next_feat]
                new_score = self._evaluate_subset(X_tr_in, y_tr_in, X_val_in, y_val_in, new_subset)

                # Ветвимся только при значимом приросте качества (отсечение слабых ветвей)
                if new_score > current_score + self.min_improvement:
                    if new_score > self.best_score_:
                        self.best_score_ = new_score
                        self.selected_indices_ = new_subset
                    dfs(new_subset, new_score, pos + 1)

        # Запускаем поиск из топ-10 самых сильных стартовых признаков
        for start_idx in range(min(10, len(ordered_indices))):
            if self.evaluations_ >= self.max_evaluations:
                break
            dfs([ordered_indices[start_idx]], single_scores[start_idx][1], start_idx + 1)

        self.selected_indices_ = sorted(self.selected_indices_)
        self.selected_features_ = [self.feature_names_[i] for i in self.selected_indices_]
        print(f"DFS завершён. Проверено узлов: {self.evaluations_}, отобрано признаков: {len(self.selected_features_)}.")
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr[:, self.selected_indices_]

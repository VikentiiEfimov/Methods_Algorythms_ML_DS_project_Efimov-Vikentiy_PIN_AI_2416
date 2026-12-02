import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


class LassoFeatureSelector:
    def __init__(self, C=0.01, threshold=1e-4, max_iter=500, random_state=42):
        """
        Отбор признаков на основе L1-регуляризации (LASSO для классификации).
        
        Параметры:
        - C: обратная сила регуляризации (меньше C -> жестче отбор признаков).
        - threshold: порог модуля веса, ниже которого признак считается зануленным.
        - max_iter: максимальное число итераций солвера 'saga'.
        """
        self.C = C
        self.threshold = threshold
        self.max_iter = max_iter
        self.random_state = random_state

        self.model_ = None
        self.coef_ = None
        self.selected_indices_ = []
        self.selected_features_ = []
        self.feature_importances_ = None

    def fit(self, X, y, feature_names=None):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int32)
        n_samples, n_features = X_arr.shape

        if feature_names is None:
            feature_names = [f"x_{i}" for i in range(n_features)]
        self.feature_names_ = list(feature_names)

        print(f"Запуск LASSO (L1): C={self.C}, выборка={n_samples} строк, признаков={n_features}...")

        # Используем solver='saga', так как он оптимален для L1 на больших датасетах (400k+ строк)
        self.model_ = LogisticRegression(
            l1_ratio=1,
            C=self.C,
            solver="saga",
            max_iter=self.max_iter,
            random_state=self.random_state,
            n_jobs=-1,
        )

        self.model_.fit(X_arr, y_arr)

        # Извлекаем веса (коэффициенты) признаков
        self.coef_ = self.model_.coef_.ravel()
        abs_coef = np.abs(self.coef_)

        # Оставляем только те признаки, вес которых превышает порог
        self.selected_indices_ = np.where(abs_coef > self.threshold)[0].tolist()
        self.selected_features_ = [self.feature_names_[i] for i in self.selected_indices_]

        # Формируем удобную таблицу важности признаков для отчета
        self.feature_importances_ = pd.DataFrame({
            "feature": self.feature_names_,
            "coef": self.coef_,
            "abs_coef": abs_coef,
            "selected": abs_coef > self.threshold,
        }).sort_values(by="abs_coef", ascending=False).reset_index(drop=True)

        print(f"LASSO завершён. Отобрано признаков: {len(self.selected_features_)} из {n_features}.")
        return self

    def transform(self, X):
        """Возвращает матрицу только с отобранными признаками."""
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr[:, self.selected_indices_]

    def get_top_features(self, top_n=15):
        """Возвращает топ-N самых весомых признаков с их коэффициентами."""
        if self.feature_importances_ is None:
            raise ValueError("Сначала вызовите метод fit().")
        return self.feature_importances_.head(top_n)

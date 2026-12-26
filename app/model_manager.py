import json
import os
import pickle
import joblib
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Set, Tuple


DEFAULT_THRESHOLD: float = 0.16

# Точный список всех 56 признаков из пайплайна с медианными/базовыми значениями
DEFAULT_PATIENT_VALUES: Dict[str, Any] = {
    "age": 57.0, "sex_male": 0, "height_cm": 170.9, "weight_kg": 79.1,
    "bmi": 27.3, "waist_cm": 92.1, "hip_cm": 106.0, "whr": 0.87,
    "waist_height_ratio": 0.539, "body_fat_pct": 30.0, "trunk_fat_pct": 32.0,
    "sbp_mmHg": 134.0, "dbp_mmHg": 82.0, "hypertension": 0,
    "ldl_mgdl": 137.0, "hdl_mgdl": 56.4, "tg_mgdl": 131.5,
    "apoA_mgdl": 149.7, "apoB_mgdl": 100.1, "crp_mgL": 1.30,
    "lpa_nmolL": 18.7, "glucose_mgdl": 98.1, "hba1c_pct": 5.5,
    "diabetes": 0, "diabetes_uncontrolled": 0,
    "creatinine_mgdl": 0.95, "cystatin_c_mgL": 0.92, "egfr_ckd_epi": 84.7,
    "ckd": 0, "pack_years": 0.0, "sedentary": 0, "pa_met_h_wk": 20.0,
    "diet_score": 4.5, "townsend": -1.48, "psychosocial_stress": 0,
    "pct_life_in_uk": 94.8, "family_history": 0,
    "on_bp_meds": 0, "on_dm_meds": 0, "on_statin": 0,
    "early_menopause": 0, "gest_htn": 0, "gest_dm": 0,
    "preeclampsia": 0, "iugr": 0,
    # Точные OHE-столбцы из .json / .pkl
    "ancestry_SouthAsian": 0,
    "smoking_status_former": 0,
    "smoking_status_never": 1,
    "education_level_NVQ/HNC/HND": 0,
    "education_level_O/GCSE/CSE": 1,
    "education_level_degree": 0,
    "education_level_none": 0,
    "income_bracket_31-52k": 1,
    "income_bracket_52-100k": 0,
    "income_bracket_<18k": 0,
    "income_bracket_>100k": 0
}

# Бинарные признаки (0 или 1) для корректного отображения в интерфейсе
BINARY_FEATURES: Set[str] = {
    "sex_male", "hypertension", "diabetes", "diabetes_uncontrolled", "ckd",
    "sedentary", "psychosocial_stress", "family_history",
    "on_bp_meds", "on_dm_meds", "on_statin",
    "early_menopause", "gest_htn", "gest_dm", "preeclampsia", "iugr",
    "ancestry_SouthAsian", "smoking_status_former", "smoking_status_never",
    "education_level_NVQ/HNC/HND", "education_level_O/GCSE/CSE",
    "education_level_degree", "education_level_none",
    "income_bracket_31-52k", "income_bracket_52-100k",
    "income_bracket_<18k", "income_bracket_>100k"
}

# Допустимые границы числовых признаков (на основе описательной статистики и квантилей)
FEATURE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "age": (40.0, 85.0),
    "height_cm": (140.0, 205.0),
    "weight_kg": (31.0, 176.0),
    "bmi": (16.0, 50.5),
    "waist_cm": (60.0, 150.0),
    "hip_cm": (70.0, 146.0),
    "whr": (0.60, 1.31),
    "waist_height_ratio": (0.29, 1.01),
    "body_fat_pct": (5.0, 60.0),
    "trunk_fat_pct": (5.0, 70.0),
    "sbp_mmHg": (76.0, 210.0),
    "dbp_mmHg": (45.0, 130.0),
    "ldl_mgdl": (20.0, 260.0),
    "hdl_mgdl": (20.0, 120.0),
    "tg_mgdl": (30.0, 600.0),
    "apoA_mgdl": (60.0, 250.0),
    "apoB_mgdl": (40.0, 192.0),
    "crp_mgL": (0.1, 15.0),
    "lpa_nmolL": (1.0, 300.0),
    "glucose_mgdl": (60.0, 175.0),
    "hba1c_pct": (4.5, 8.7),
    "creatinine_mgdl": (0.4, 2.2),
    "cystatin_c_mgL": (0.4, 2.0),
    "egfr_ckd_epi": (34.0, 200.0),
    "pack_years": (0.0, 55.0),
    "pa_met_h_wk": (0.0, 96.0),
    "diet_score": (0.0, 7.0),
    "townsend": (-10.0, 12.0),
    "pct_life_in_uk": (0.0, 100.0)
}

# Предзагруженные клинические профили
PRESET_PROFILES: Dict[str, Dict[str, Any]] = {
    "Профиль 1: Низкий риск (здоровый образ жизни)": {
        **DEFAULT_PATIENT_VALUES,
        "age": 43.0, "sex_male": 0, "bmi": 22.1, "waist_cm": 76.0, "whr": 0.78,
        "sbp_mmHg": 114.0, "dbp_mmHg": 72.0, "hypertension": 0,
        "ldl_mgdl": 95.0, "hdl_mgdl": 70.0, "tg_mgdl": 80.0, "apoB_mgdl": 74.0,
        "glucose_mgdl": 85.0, "hba1c_pct": 5.0, "crp_mgL": 0.5, "lpa_nmolL": 10.0,
        "pa_met_h_wk": 45.0, "diet_score": 6.5, "family_history": 0,
        "smoking_status_never": 1, "smoking_status_former": 0
    },
    "Профиль 2: Умеренный риск (среднестатистический пациент)": {
        **DEFAULT_PATIENT_VALUES,
        "age": 58.0, "sex_male": 1, "bmi": 28.2, "waist_cm": 95.0, "whr": 0.91,
        "sbp_mmHg": 136.0, "dbp_mmHg": 84.0, "hypertension": 0,
        "ldl_mgdl": 144.0, "hdl_mgdl": 50.0, "tg_mgdl": 165.0, "apoB_mgdl": 108.0,
        "glucose_mgdl": 102.0, "hba1c_pct": 5.6, "crp_mgL": 1.9,
        "pa_met_h_wk": 14.0, "diet_score": 4.0, "family_history": 1,
        "smoking_status_never": 0, "smoking_status_former": 1, "pack_years": 8.0
    },
    "Профиль 3: Высокий риск (метаболический синдром и гипертония)": {
        **DEFAULT_PATIENT_VALUES,
        "age": 73.0, "sex_male": 1, "bmi": 34.5, "waist_cm": 115.0, "whr": 1.05,
        "sbp_mmHg": 174.0, "dbp_mmHg": 98.0, "hypertension": 1, "on_bp_meds": 1,
        "ldl_mgdl": 198.0, "hdl_mgdl": 35.0, "tg_mgdl": 315.0, "apoB_mgdl": 152.0,
        "glucose_mgdl": 152.0, "hba1c_pct": 7.5, "diabetes": 1, "on_dm_meds": 1,
        "crp_mgL": 5.6, "lpa_nmolL": 120.0, "egfr_ckd_epi": 56.0, "ckd": 1,
        "sedentary": 1, "pa_met_h_wk": 2.0, "family_history": 1,
        "smoking_status_never": 0, "smoking_status_former": 0, "pack_years": 30.0
    }
}


class ModelManager:
    """Управление загрузкой model_package (.pkl), масштабированием и инференсом."""

    def __init__(self):
        self.model: Any = None
        self.scaler: Any = None
        self.model_name: str = ""
        self.feature_names: List[str] = []       # selected_features (для отображения в форме)
        self.selected_indices: List[int] = []    # selected_indices (для среза после scaler)
        self.all_features: List[str] = []        # all_features (56 признаков на вход scaler)
        self.threshold: float = DEFAULT_THRESHOLD
        self.json_meta: Dict[str, Any] = {}

    def load_model(self, filepath: str) -> Dict[str, Any]:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Файл модели не найден: {filepath}")

        try:
            loaded = joblib.load(filepath)
        except Exception:
            with open(filepath, "rb") as f:
                loaded = pickle.load(f)

        if not isinstance(loaded, dict) or "model" not in loaded:
            raise ValueError("Неверный формат .pkl: ожидается словарь model_package из step_3_2_training.py")

        self.model = loaded["model"]
        self.scaler = loaded.get("scaler")
        self.feature_names = list(loaded["selected_features"])
        self.selected_indices = list(loaded["selected_indices"])
        self.all_features = list(loaded["all_features"])
        self.threshold = float(loaded.get("threshold", DEFAULT_THRESHOLD))
        self.model_name = os.path.basename(filepath)

        json_path = os.path.splitext(filepath)[0] + ".json"
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                self.json_meta = json.load(f)
        else:
            self.json_meta = {
                "rank": loaded.get("rank", "—"),
                "model_name": type(self.model).__name__,
                "selected_features_count": len(self.feature_names),
                "threshold_tuned_cv": self.threshold
            }

        return {
            "model_name": self.model_name,
            "rank": self.json_meta.get("rank", loaded.get("rank", "—")),
            "method": self.json_meta.get("feature_selection_method", "—"),
            "estimator": type(self.model).__name__,
            "num_features": len(self.feature_names),
            "threshold": self.threshold,
            "test_metrics": self.json_meta.get("test_metrics", {})
        }

    def _apply_ohe_if_needed(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Если на вход подан сырой CSV с текстовыми категориями (ancestry, smoking_status,
        education_level, income_bracket), выполняет One-Hot Encoding перед сбором матрицы.
        """
        cat_cols = ["ancestry", "smoking_status", "education_level", "income_bracket"]
        present_cats = [c for c in cat_cols if c in df.columns]
        if not present_cats:
            return df

        df_encoded = pd.get_dummies(df, columns=present_cats, dtype=float)
        return df_encoded

    def _prepare_matrix(self, df_raw: pd.DataFrame) -> np.ndarray:
        """
        Применяет OHE (если нужно), собирает полную матрицу из 56 all_features,
        ограничивает выбросы, применяет scaler.transform() и вырезает selected_indices.
        """
        df_proc = self._apply_ohe_if_needed(df_raw)
        full_df = pd.DataFrame(index=df_proc.index)

        for feat in self.all_features:
            default_val = float(DEFAULT_PATIENT_VALUES.get(feat, 0.0))
            if feat in df_proc.columns:
                series = pd.to_numeric(df_proc[feat], errors="coerce").fillna(default_val)
            else:
                series = pd.Series(default_val, index=df_proc.index, dtype=float)

            # Ограничение экстремальных выбросов по границам обучающей выборки
            if feat in FEATURE_BOUNDS:
                low, high = FEATURE_BOUNDS[feat]
                series = series.clip(lower=low, upper=high)

            full_df[feat] = series

        X_full = full_df[self.all_features].to_numpy(dtype=float)

        if self.scaler is not None:
            X_scaled = self.scaler.transform(X_full)
        else:
            X_scaled = X_full

        return X_scaled[:, self.selected_indices]

    def predict_single(self, input_data: Dict[str, float], custom_threshold: float = None) -> Dict[str, Any]:
        if self.model is None:
            raise RuntimeError("Сначала загрузите .pkl модель!")

        th = custom_threshold if custom_threshold is not None else self.threshold
        df_single = pd.DataFrame([input_data])
        X_ready = self._prepare_matrix(df_single)

        prob = float(self.model.predict_proba(X_ready)[0, 1])
        pred_class = int(prob >= th)
        risk_label = "ВЫСОКИЙ РИСК (Класс 1)" if pred_class == 1 else "НИЗКИЙ РИСК (Класс 0)"

        return {
            "probability": round(prob, 4),
            "probability_pct": round(prob * 100, 2),
            "threshold": round(th, 3),
            "predicted_class": pred_class,
            "risk_label": risk_label,
            "selection_method": self.json_meta.get("feature_selection_method", "—"),
            "test_roc_auc": self.json_meta.get("test_metrics", {}).get("roc_auc", "—")
        }

    def predict_batch_csv(self, csv_path: str, custom_threshold: float = None) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Сначала загрузите .pkl модель!")

        th = custom_threshold if custom_threshold is not None else self.threshold
        df = pd.read_csv(csv_path)
        X_ready = self._prepare_matrix(df)

        probs = self.model.predict_proba(X_ready)[:, 1]
        result_df = df.copy()
        result_df["ascvd_probability"] = np.round(probs, 4)
        result_df["applied_threshold"] = round(th, 3)
        result_df["predicted_class"] = (probs >= th).astype(int)
        return result_df

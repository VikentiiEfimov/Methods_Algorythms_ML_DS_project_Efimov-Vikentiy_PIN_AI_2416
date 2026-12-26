import json
import os
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QScrollArea,
    QTableWidget, QTableWidgetItem, QTabWidget, QTextEdit,
    QVBoxLayout, QWidget
)

from logger import JsonActionLogger
from model_manager import (
    BINARY_FEATURES, DEFAULT_PATIENT_VALUES, DEFAULT_THRESHOLD,
    FEATURE_BOUNDS, ModelManager, PRESET_PROFILES
)


class MedicalClassifierWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Система классификации медицинских данных (ASCVD Risk Predictor)")
        self.resize(1180, 780)

        self.logger = JsonActionLogger()
        self.manager = ModelManager()
        self.feature_inputs = {}
        self.batch_result_df = None

        self._setup_styles()
        self._init_ui()
        self._auto_scan_artifacts()

        self.logger.log("APP_START", "SUCCESS", {"window": "MedicalClassifierWindow"})
        self._refresh_logs_view()

    def _setup_styles(self):
        self.setStyleSheet("""
            QMainWindow { background-color: #f4f6f9; }
            QGroupBox {
                font-weight: bold; font-size: 13px; color: #1e293b;
                border: 1px solid #cbd5e1; border-radius: 6px;
                margin-top: 10px; padding-top: 12px; background-color: #ffffff;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QPushButton {
                background-color: #2563eb; color: white; border: none;
                border-radius: 5px; padding: 8px 14px; font-weight: bold;
            }
            QPushButton:hover { background-color: #1d4ed8; }
            QPushButton#SecondaryBtn { background-color: #475569; }
            QPushButton#SecondaryBtn:hover { background-color: #334155; }
            QPushButton#DangerBtn { background-color: #dc2626; }
            QPushButton#DangerBtn:hover { background-color: #b91c1c; }
            QPushButton#SuccessBtn { background-color: #059669; font-size: 14px; padding: 10px 18px; }
            QPushButton#SuccessBtn:hover { background-color: #047857; }
            QLineEdit, QComboBox, QDoubleSpinBox {
                border: 1px solid #cbd5e1; border-radius: 4px; padding: 5px; background: #fff;
            }
        """)

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # --- Верхняя панель: Выбор модели и порога ---
        top_group = QGroupBox("1. Управление моделью классификации (.pkl)")
        top_layout = QHBoxLayout(top_group)

        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(340)
        self.btn_load_selected = QPushButton("Загрузить из списка")
        self.btn_load_selected.clicked.connect(self._on_load_combo_model)

        self.btn_browse_model = QPushButton("Обзор .pkl...")
        self.btn_browse_model.setObjectName("SecondaryBtn")
        self.btn_browse_model.clicked.connect(self._on_browse_model)

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.01, 0.99)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setDecimals(3)
        self.threshold_spin.setValue(DEFAULT_THRESHOLD)

        self.model_status_lbl = QLabel("Модель не загружена")
        self.model_status_lbl.setStyleSheet("color: #dc2626; font-weight: bold;")

        top_layout.addWidget(QLabel("Артефакт:"))
        top_layout.addWidget(self.model_combo)
        top_layout.addWidget(self.btn_load_selected)
        top_layout.addWidget(self.btn_browse_model)
        top_layout.addSpacing(15)
        top_layout.addWidget(QLabel("Порог (th):"))
        top_layout.addWidget(self.threshold_spin)
        top_layout.addStretch()
        top_layout.addWidget(self.model_status_lbl)

        main_layout.addWidget(top_group)

        # --- Вкладки основного функционала ---
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_single_tab(), "Индивидуальный прогноз")
        self.tabs.addTab(self._build_batch_tab(), "Пакетный прогноз (CSV)")
        self.tabs.addTab(self._build_eda_tab(), "Визуализация данных (EDA)")
        self.tabs.addTab(self._build_logs_tab(), "Логирование действий (JSON)")

        main_layout.addWidget(self.tabs)

    def _build_single_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)

        # Левая колонка: Пресеты и форма признаков
        left_group = QGroupBox("2. Параметры пациента (ввод или предзагруженный профиль)")
        left_layout = QVBoxLayout(left_group)

        preset_bar = QHBoxLayout()
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(list(PRESET_PROFILES.keys()))
        btn_apply_preset = QPushButton("Заполнить профиль")
        btn_apply_preset.setObjectName("SecondaryBtn")
        btn_apply_preset.clicked.connect(self._apply_preset)

        btn_reset = QPushButton("Сброс (медианы)")
        btn_reset.setObjectName("SecondaryBtn")
        btn_reset.clicked.connect(self._reset_inputs)

        preset_bar.addWidget(self.preset_combo, stretch=1)
        preset_bar.addWidget(btn_apply_preset)
        preset_bar.addWidget(btn_reset)
        left_layout.addLayout(preset_bar)

        # Поиск по признакам
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Фильтр признаков по названию (например: age, sbp, ldl, glucose)...")
        self.search_input.textChanged.connect(self._filter_features)
        left_layout.addWidget(self.search_input)

        # Прокручиваемая форма признаков
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.form_container = QWidget()
        self.form_layout = QFormLayout(self.form_container)
        scroll.setWidget(self.form_container)
        left_layout.addWidget(scroll)

        self._rebuild_feature_form(list(DEFAULT_PATIENT_VALUES.keys()))

        # Правая колонка: Кнопка расчёта и карточка результата
        right_group = QGroupBox("3. Результат классификации")
        right_layout = QVBoxLayout(right_group)
        right_group.setFixedWidth(380)

        self.btn_predict = QPushButton("Выполнить прогноз")
        self.btn_predict.setObjectName("SuccessBtn")
        self.btn_predict.clicked.connect(self._on_predict_single)
        right_layout.addWidget(self.btn_predict)

        self.result_card = QFrame()
        self.result_card.setStyleSheet("""
            QFrame { background-color: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px; }
        """)
        card_layout = QVBoxLayout(self.result_card)

        self.res_class_lbl = QLabel("Ожидание расчёта...")
        self.res_class_lbl.setFont(QFont("Segoe UI", 14, QFont.Bold))
        self.res_class_lbl.setAlignment(Qt.AlignCenter)

        self.res_prob_lbl = QLabel("Вероятность события: —")
        self.res_prob_lbl.setFont(QFont("Segoe UI", 12))
        self.res_prob_lbl.setAlignment(Qt.AlignCenter)

        self.res_details_txt = QTextEdit()
        self.res_details_txt.setReadOnly(True)
        self.res_details_txt.setPlaceholderText("Здесь появится интерпретация расчёта, применённый порог и метаданные модели...")

        card_layout.addWidget(self.res_class_lbl)
        card_layout.addWidget(self.res_prob_lbl)
        card_layout.addWidget(self.res_details_txt)
        right_layout.addWidget(self.result_card)

        layout.addWidget(left_group, stretch=2)
        layout.addWidget(right_group, stretch=1)
        return tab

    def _build_batch_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        bar = QHBoxLayout()
        btn_load_csv = QPushButton("Загрузить CSV с записями и выполнить прогноз")
        btn_load_csv.clicked.connect(self._on_batch_predict)

        self.btn_export_csv = QPushButton("Сохранить результаты в CSV")
        self.btn_export_csv.setObjectName("SecondaryBtn")
        self.btn_export_csv.setEnabled(False)
        self.btn_export_csv.clicked.connect(self._on_export_batch)

        self.batch_info_lbl = QLabel("Файл не загружен")
        bar.addWidget(btn_load_csv)
        bar.addWidget(self.btn_export_csv)
        bar.addWidget(self.batch_info_lbl)
        bar.addStretch()
        layout.addLayout(bar)

        self.batch_table = QTableWidget()
        layout.addWidget(self.batch_table)
        return tab

    def _build_eda_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        bar = QHBoxLayout()
        btn_heatmap = QPushButton("Матрица корреляций (heatmap_numeric.png)")
        btn_heatmap.clicked.connect(lambda: self._load_figure("heatmap_numeric.png"))

        btn_pairplot = QPushButton("Парные распределения (pairplot_key_features.png)")
        btn_pairplot.clicked.connect(lambda: self._load_figure("pairplot_key_features.png"))

        btn_custom_img = QPushButton("Открыть другой график...")
        btn_custom_img.setObjectName("SecondaryBtn")
        btn_custom_img.clicked.connect(self._browse_figure)

        bar.addWidget(btn_heatmap)
        bar.addWidget(btn_pairplot)
        bar.addWidget(btn_custom_img)
        bar.addStretch()
        layout.addLayout(bar)

        self.img_scroll = QScrollArea()
        self.img_scroll.setWidgetResizable(True)
        self.img_label = QLabel("Выберите график из раздела reports/figures для просмотра")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_scroll.setWidget(self.img_label)
        layout.addWidget(self.img_scroll)
        return tab

    def _build_logs_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        bar = QHBoxLayout()
        btn_refresh = QPushButton("Обновить журнал")
        btn_refresh.clicked.connect(self._refresh_logs_view)

        btn_export_log = QPushButton("Экспортировать копию JSON-лога...")
        btn_export_log.setObjectName("SecondaryBtn")
        btn_export_log.clicked.connect(self._export_logs)

        btn_clear_log = QPushButton("Очистить журнал")
        btn_clear_log.setObjectName("DangerBtn")
        btn_clear_log.clicked.connect(self._clear_logs)

        bar.addWidget(btn_refresh)
        bar.addWidget(btn_export_log)
        bar.addWidget(btn_clear_log)
        bar.addStretch()
        layout.addLayout(bar)

        self.logs_view = QTextEdit()
        self.logs_view.setReadOnly(True)
        self.logs_view.setFont(QFont("Consolas", 10))
        layout.addWidget(self.logs_view)
        return tab

    # --- Логика работы с моделями и формой ---
    def _auto_scan_artifacts(self):
        possible_dirs = ["artifacts", "../artifacts"]
        for d in possible_dirs:
            if os.path.isdir(d):
                pkl_files = [
                    os.path.join(d, f) for f in os.listdir(d)
                    if f.endswith(".pkl") and not f.startswith("selection")
                ]
                for p in sorted(pkl_files):
                    self.model_combo.addItem(os.path.basename(p), p)

    def _on_load_combo_model(self):
        path = self.model_combo.currentData()
        if not path:
            QMessageBox.warning(self, "Внимание", "В папке artifacts не найдено моделей. Выберите файл через «Обзор .pkl...»")
            return
        self._load_model_from_path(path)

    def _on_browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите файл модели (.pkl)", "", "Pickle Files (*.pkl *.joblib)")
        if path:
            self._load_model_from_path(path)

    def _load_model_from_path(self, path: str):
        try:
            info = self.manager.load_model(path)
            self.threshold_spin.setValue(info["threshold"])
            self.model_status_lbl.setText(f"Активна: {info['model_name']} ({info['num_features']} призн.)")
            self.model_status_lbl.setStyleSheet("color: #059669; font-weight: bold;")
            self._rebuild_feature_form(self.manager.feature_names)
            self.logger.log("LOAD_MODEL", "SUCCESS", info)
            self._refresh_logs_view()
        except Exception as e:
            self.logger.log("LOAD_MODEL", "ERROR", {"path": path, "error": str(e)})
            self._refresh_logs_view()
            QMessageBox.critical(self, "Ошибка загрузки модели", str(e))

    def _rebuild_feature_form(self, features):
        while self.form_layout.count():
            item = self.form_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.feature_inputs.clear()

        for feat in features:
            default_val = float(DEFAULT_PATIENT_VALUES.get(feat, 0.0))
            lbl = QLabel(feat)
            if feat in BINARY_FEATURES:
                widget = QComboBox()
                widget.addItem("0 (Нет)", 0.0)
                widget.addItem("1 (Да)", 1.0)
                widget.setCurrentIndex(1 if int(default_val) == 1 else 0)
            else:
                widget = QDoubleSpinBox()
                low, high = FEATURE_BOUNDS.get(feat, (-10000.0, 100000.0))
                widget.setRange(low, high)
                # Настраиваем адекватный шаг стрелок в зависимости от масштаба признака
                if (high - low) <= 2.5:
                    widget.setSingleStep(0.01)
                    widget.setDecimals(3)
                elif (high - low) <= 20.0:
                    widget.setSingleStep(0.1)
                    widget.setDecimals(2)
                else:
                    widget.setSingleStep(1.0)
                    widget.setDecimals(2)
                widget.setValue(default_val)
            self.form_layout.addRow(lbl, widget)
            self.feature_inputs[feat] = (lbl, widget)

    def _set_widget_value(self, widget, val: float):
        if isinstance(widget, QComboBox):
            widget.setCurrentIndex(1 if int(round(val)) == 1 else 0)
        else:
            widget.setValue(float(val))

    def _get_widget_value(self, widget) -> float:
        if isinstance(widget, QComboBox):
            return float(widget.currentData())
        return float(widget.value())

    def _filter_features(self, text: str):
        query = text.strip().lower()
        for feat, (lbl, widget) in self.feature_inputs.items():
            visible = query in feat.lower()
            lbl.setVisible(visible)
            widget.setVisible(visible)

    def _apply_preset(self):
        preset_name = self.preset_combo.currentText()
        values = PRESET_PROFILES[preset_name]
        for feat, (_, widget) in self.feature_inputs.items():
            if feat in values:
                self._set_widget_value(widget, values[feat])
        self.logger.log("APPLY_PRESET", "SUCCESS", {"preset": preset_name})
        self._refresh_logs_view()

    def _reset_inputs(self):
        for feat, (_, widget) in self.feature_inputs.items():
            self._set_widget_value(widget, DEFAULT_PATIENT_VALUES.get(feat, 0.0))
        self.logger.log("RESET_INPUTS", "SUCCESS")
        self._refresh_logs_view()

    def _on_predict_single(self):
        try:
            user_data = {feat: self._get_widget_value(widget) for feat, (_, widget) in self.feature_inputs.items()}
            th = self.threshold_spin.value()
            res = self.manager.predict_single(user_data, custom_threshold=th)

            is_high = res["predicted_class"] == 1
            color = "#dc2626" if is_high else "#059669"
            self.res_class_lbl.setText(res["risk_label"])
            self.res_class_lbl.setStyleSheet(f"color: {color};")
            self.res_prob_lbl.setText(f"Вероятность ASCVD: {res['probability_pct']}% (порог: {res['threshold']})")

            report_text = (
                f"Модель: {self.manager.model_name}\n"
                f"Алгоритм: {type(self.manager.model).__name__}\n"
                f"Признаков в расчёте: {len(self.manager.feature_names)}\n"
                f"Сырая вероятность: {res['probability']}\n"
                f"Порог классификации: {res['threshold']}\n"
                f"Итоговый класс: {res['predicted_class']}\n\n"
                f"Примечание: результат носит информационно-аналитический характер."
            )
            self.res_details_txt.setText(report_text)

            self.logger.log("PREDICT_SINGLE", "SUCCESS", {
                "model": self.manager.model_name,
                "result": res,
                "input_features": user_data
            })
            self._refresh_logs_view()
        except Exception as e:
            self.logger.log("PREDICT_SINGLE", "ERROR", {"error": str(e)})
            self._refresh_logs_view()
            QMessageBox.warning(self, "Ошибка прогноза", str(e))

    def _on_batch_predict(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите CSV-файл", "", "CSV Files (*.csv)")
        if not path:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            df_res = self.manager.predict_batch_csv(path, custom_threshold=self.threshold_spin.value())
            self.batch_result_df = df_res
            self.btn_export_csv.setEnabled(True)

            preview = df_res.head(100).reset_index(drop=True)
            self.batch_table.setRowCount(len(preview))
            self.batch_table.setColumnCount(len(preview.columns))
            self.batch_table.setHorizontalHeaderLabels(list(preview.columns))

            for r_idx, row in preview.iterrows():
                for c_idx, val in enumerate(row):
                    self.batch_table.setItem(r_idx, c_idx, QTableWidgetItem(str(val)))

            self.batch_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
            pos_count = int((df_res["predicted_class"] == 1).sum())
            self.batch_info_lbl.setText(f"Обработано строк: {len(df_res)} | Выявлено рисков (Класс 1): {pos_count}")

            self.logger.log("PREDICT_BATCH", "SUCCESS", {
                "file": os.path.basename(path),
                "rows": len(df_res),
                "positive_cases": pos_count
            })
            self._refresh_logs_view()
        except Exception as e:
            self.logger.log("PREDICT_BATCH", "ERROR", {"file": path, "error": str(e)})
            self._refresh_logs_view()
            QMessageBox.critical(self, "Ошибка пакетной обработки", str(e))
        finally:
            QApplication.restoreOverrideCursor()

    def _on_export_batch(self):
        if self.batch_result_df is None:
            return
        save_path, _ = QFileDialog.getSaveFileName(self, "Сохранить отчёт", "predictions_report.csv", "CSV Files (*.csv)")
        if save_path:
            # utf-8-sig обеспечивает корректное открытие кириллицы в Excel на Windows
            self.batch_result_df.to_csv(save_path, index=False, encoding="utf-8-sig")
            self.logger.log("EXPORT_BATCH_CSV", "SUCCESS", {"saved_to": save_path})
            self._refresh_logs_view()
            QMessageBox.information(self, "Готово", f"Результаты сохранены в:\n{save_path}")

    def _load_figure(self, filename: str):
        for base in ["reports/figures", "../reports/figures"]:
            full_path = os.path.join(base, filename)
            if os.path.exists(full_path):
                self._display_pixmap(full_path)
                return
        QMessageBox.warning(self, "Файл не найден", f"График {filename} не найден в папке reports/figures.")

    def _browse_figure(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите изображение", "", "Images (*.png *.jpg *.jpeg)")
        if path:
            self._display_pixmap(path)

    def _display_pixmap(self, path: str):
        pix = QPixmap(path)
        self.img_label.setPixmap(pix.scaledToWidth(950, Qt.SmoothTransformation))
        self.logger.log("VIEW_EDA_FIGURE", "SUCCESS", {"file": os.path.basename(path)})
        self._refresh_logs_view()

    def _refresh_logs_view(self):
        logs = self.logger.get_recent_logs(limit=40)
        self.logs_view.setPlainText(json.dumps(logs, ensure_ascii=False, indent=2))

    def _export_logs(self):
        save_path, _ = QFileDialog.getSaveFileName(self, "Сохранить JSON-лог", "user_actions_export.json", "JSON (*.json)")
        if save_path:
            logs = self.logger.get_recent_logs(limit=10000)
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(logs, f, ensure_ascii=False, indent=2)
            self.logger.log("EXPORT_LOGS", "SUCCESS", {"saved_to": save_path})
            self._refresh_logs_view()
            QMessageBox.information(self, "Экспорт завершён", f"Лог сохранён:\n{save_path}")

    def _clear_logs(self):
        reply = QMessageBox.question(
            self, "Подтверждение", "Очистить весь журнал действий?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.logger.clear_logs()
            self.logger.log("CLEAR_LOGS", "SUCCESS")
            self._refresh_logs_view()


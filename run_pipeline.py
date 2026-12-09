import os
import sys
import time
import glob
import shutil
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
TABLES_DIR = ROOT_DIR / "reports" / "tables"


def ensure_dirs():
    """Создаёт структуру директорий проекта, если её ещё нет."""
    for folder in (SRC_DIR, DATA_DIR, ARTIFACTS_DIR, FIGURES_DIR, TABLES_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def run_step(step_name: str, script_path: Path):
    """Запускает Python-скрипт с добавлением src/ и data/ в окружение."""
    if not script_path.exists():
        print(f"[ПРОПУСК] Файл не найден: {script_path}")
        return False

    print("\n" + "=" * 80)
    print(f"ЗАПУСК: {step_name} ({script_path.name})")
    print("=" * 80)

    env = os.environ.copy()
    # Добавляем src/ в PYTHONPATH, чтобы работали импорты lasso_selector и др.
    existing_pypath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing_pypath}".strip(os.pathsep)

    t0 = time.time()
    result = subprocess.run([sys.executable, str(script_path)], cwd=ROOT_DIR, env=env)
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"\n[ОШИБКА] Этап '{step_name}' завершился с кодом {result.returncode}.")
        sys.exit(result.returncode)

    print(f"\n[ГОТОВО] '{step_name}' выполнен за {elapsed:.1f} с.")
    return True


def organize_outputs():
    """Раскладывает сгенерированные графики, таблицы, датасеты и модели по папкам."""
    # 1. Перенос предобработанного CSV в data/ (если он появился в корне)
    prep_csv = ROOT_DIR / "circulation_preprocessed.csv"
    if prep_csv.exists():
        shutil.move(str(prep_csv), str(DATA_DIR / prep_csv.name))

    # 2. Перенос графиков (.png) в reports/figures/
    for png_file in glob.glob(str(ROOT_DIR / "*.png")):
        shutil.move(png_file, str(FIGURES_DIR / Path(png_file).name))

    # 3. Перенос таблиц результатов (.csv) в reports/tables/
    for csv_file in glob.glob(str(ROOT_DIR / "*.csv")):
        name = Path(csv_file).name
        if name not in ("Circulation_2021_500k.csv", "circulation_preprocessed.csv"):
            shutil.move(csv_file, str(TABLES_DIR / name))

    # 4. Перенос моделей (.pkl) и метаданных (.json) в artifacts/
    for pattern in ("*.pkl", "*.json"):
        for artifact_file in glob.glob(str(ROOT_DIR / pattern)):
            shutil.move(artifact_file, str(ARTIFACTS_DIR / Path(artifact_file).name))


def prepare_temp_links():
    """Временно делает файлы из data/ и artifacts/ доступными в корне для совместимости."""
    for fname in ("Circulation_2021_500k.csv", "circulation_preprocessed.csv"):
        src = DATA_DIR / fname
        dst = ROOT_DIR / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    sel_art = ARTIFACTS_DIR / "selection_artifacts.pkl"
    if sel_art.exists() and not (ROOT_DIR / "selection_artifacts.pkl").exists():
        shutil.copy2(sel_art, ROOT_DIR / "selection_artifacts.pkl")


def cleanup_temp_copies():
    """Удаляет временные копии из корня после завершения пайплайна."""
    for fname in ("Circulation_2021_500k.csv", "circulation_preprocessed.csv", "selection_artifacts.pkl"):
        tmp = ROOT_DIR / fname
        if tmp.exists():
            tmp.unlink()


def main():
    total_start = time.time()
    ensure_dirs()
    prepare_temp_links()

    try:
        # Этап 2: Предобработка и EDA (если скрипт положен в src/preprocessing.py)
        run_step("Этап 2: Предобработка данных и EDA", SRC_DIR / "preprocessing.py")

        # Этап 3.1: Подбор параметров отбора признаков на 2% выборке
        run_step("Этап 3.1: Отбор признаков (LASSO, DFS, GP)", SRC_DIR / "step_3_1_selection.py")

        # Этап 3.2: Обучение на 100% выборке, тюнинг и сохранение ТОП-3 моделей
        run_step("Этап 3.2: Обучение, тюнинг и экспорт ТОП-3 моделей", SRC_DIR / "step_3_2_training.py")

    finally:
        organize_outputs()
        cleanup_temp_copies()

    total_time = time.time() - total_start
    print("\n" + "=" * 80)
    print(f"ВЕСЬ ПАЙПЛАЙН УСПЕШНО ЗАВЕРШЁН ЗА {total_time:.1f} С!")
    print(f"• Модели и метаданные сохранены в: {ARTIFACTS_DIR}")
    print(f"• Таблицы результатов сохранены в: {TABLES_DIR}")
    print(f"• Графики для пояснительной записки в: {FIGURES_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()

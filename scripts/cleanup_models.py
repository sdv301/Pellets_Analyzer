#!/usr/bin/env python3
"""Безопасная очистка устаревших дампов legacy ML-моделей (Retention Policy).

Гарантии безопасности:
1. Защита моделей v2: каталог models/v2 категорически исключен из очистки.
2. Защита активных моделей: модели с признаком is_active=1 в базе данных никогда не удаляются.
3. Сохранение истории: минимум N последних версий каждой модели сохраняются независимо от возраста.
4. Поддержка dry-run: предварительный просмотр кандидатов без фактического удаления.
"""

import argparse
import logging
import os
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("cleanup_models")


def get_active_model_paths(db_path: str) -> set:
    """Получает список путей к активным моделям из базы данных SQLite."""
    active_paths = set()
    if not os.path.exists(db_path):
        logger.info(f"База данных {db_path} не найдена, активные модели не определены через БД.")
        return active_paths

    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        # Проверяем наличие таблицы ml_model_metrics
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='ml_model_metrics'")
        if cur.fetchone():
            # Проверяем колонки
            cur.execute("PRAGMA table_info(ml_model_metrics)")
            cols = [row[1] for row in cur.fetchall()]
            if 'model_path' in cols and 'is_active' in cols:
                cur.execute("SELECT model_path, scaler_path FROM ml_model_metrics WHERE is_active = 1")
                for row in cur.fetchall():
                    if row[0]:
                        active_paths.add(os.path.abspath(row[0]))
                    if len(row) > 1 and row[1]:
                        active_paths.add(os.path.abspath(row[1]))
        conn.close()
    except Exception as exc:
        logger.warning(f"Не удалось прочитать активные модели из БД: {exc}")

    return active_paths


def cleanup_legacy_models(models_dir: str, db_path: str = None, days: int = 30, keep_min: int = 3, dry_run: bool = False):
    """Выполняет безопасную ротацию файлов моделей."""
    models_path = Path(models_dir).resolve()
    if not models_path.exists():
        logger.info(f"Каталог {models_path} не существует. Очистка не требуется.")
        return 0

    # Жесткая защита каталога v2
    if "models/v2" in str(models_path).replace("\\", "/") or models_path.name == "v2":
        logger.error(f"ОШИБКА БЕЗОПАСНОСТИ: Попытка запустить очистку в каталоге v2 ({models_path})! Очистка прервана.")
        return 1

    active_paths = get_active_model_paths(db_path) if db_path else set()
    cutoff_time = time.time() - (days * 86400)

    # Поиск файлов моделей и скалеров
    extensions = {".joblib", ".pkl"}
    all_files = [p for p in models_path.iterdir() if p.is_file() and p.suffix.lower() in extensions]

    if not all_files:
        logger.info(f"В каталоге {models_path} нет файлов legacy-моделей.")
        return 0

    # Группировка файлов по типу/свойству (например model_q_*, scaler_q_*)
    grouped = defaultdict(list)
    for f in all_files:
        # Извлекаем префикс группы
        parts = f.stem.split("_")
        prefix = "_".join(parts[:2]) if len(parts) >= 2 else parts[0]
        grouped[prefix].append(f)

    to_delete = []
    to_keep = []

    for prefix, files in grouped.items():
        # Сортируем от самых свежих к старым
        files_sorted = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)

        for idx, f in enumerate(files_sorted):
            abs_path = str(f.resolve())

            # 1. Защита активной модели из БД
            if abs_path in active_paths:
                to_keep.append((f, "Активная модель в БД"))
                continue

            # 2. Защита N самых свежих версий
            if idx < keep_min:
                to_keep.append((f, f"Входит в топ-{keep_min} свежих версий ({idx+1}/{len(files_sorted)})"))
                continue

            # 3. Проверка возраста
            age_days = (time.time() - f.stat().st_mtime) / 86400.0
            if f.stat().st_mtime < cutoff_time:
                to_delete.append((f, age_days))
            else:
                to_keep.append((f, f"Возраст {age_days:.1f} дн. <= {days} дн."))

    logger.info(f"--- Результаты аудита retention для {models_path} ---")
    logger.info(f"Всего файлов: {len(all_files)}, Сохраняется: {len(to_keep)}, Кандидатов на удаление: {len(to_delete)}")

    for f, reason in to_keep:
        logger.info(f"  [СОХРАНЁН] {f.name} — {reason}")

    freed_bytes = 0
    for f, age_days in to_delete:
        size_kb = f.stat().st_size / 1024.0
        freed_bytes += f.stat().st_size
        if dry_run:
            logger.info(f"  [КАНДИДАТ (DRY-RUN)] {f.name} (возраст {age_days:.1f} дн., {size_kb:.1f} КБ)")
        else:
            try:
                f.unlink()
                logger.info(f"  [УДАЛЁН] {f.name} (возраст {age_days:.1f} дн., {size_kb:.1f} КБ)")
            except Exception as err:
                logger.error(f"  [ОШИБКА УДАЛЕНИЯ] {f.name}: {err}")

    logger.info(f"Освобождено места: {freed_bytes / (1024*1024):.2f} МБ (Dry-run: {dry_run})")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Безопасная очистка устаревших legacy ML моделей.")
    parser.add_argument("--models-dir", default="app/services/models", help="Каталог с legacy моделями")
    parser.add_argument("--db-path", default="data/pellets_data.db", help="Путь к SQLite базе")
    parser.add_argument("--days", type=int, default=30, help="Возраст файлов в днях для очистки (по умолчанию 30)")
    parser.add_argument("--keep-min", type=int, default=3, help="Минимум свежих версий для сохранения (по умолчанию 3)")
    parser.add_argument("--dry-run", action="store_true", help="Только показать кандидатов без удаления")

    args = parser.parse_args()

    # Поддержка переменной окружения CLEANUP_DRY_RUN
    if os.getenv("CLEANUP_DRY_RUN", "0") in ("1", "true", "True"):
        args.dry_run = True

    return cleanup_legacy_models(
        models_dir=args.models_dir,
        db_path=args.db_path,
        days=args.days,
        keep_min=args.keep_min,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    sys.exit(main())

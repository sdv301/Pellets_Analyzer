#!/usr/bin/env python3
"""Безопасная очистка устаревших дампов legacy ML-моделей.

Схема ml_model_metrics из init_db хранит метрики (is_active), но не пути к файлам.
Активный артефакт, который загружает PelletPropertyPredictor, — это файл
pellet_models.joblib в каталоге моделей. Он защищён по имени, а не правилом
«оставить 3 свежих». Каталог models/v2 не удаляется никогда.

По умолчанию скрипт работает в dry-run. Реальное удаление — только при
--apply или переменной окружения CLEANUP_APPLY=1. Явный --dry-run побеждает оба.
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

LEGACY_ACTIVE_MODEL_FILENAME = "pellet_models.joblib"
MODEL_EXTENSIONS = {".joblib", ".pkl"}


def is_under_models_v2(path) -> bool:
    """True, если path — это каталог models/v2 или лежит внутри него."""
    parts = Path(path).resolve().parts
    for index in range(len(parts) - 1):
        if parts[index] == "models" and parts[index + 1] == "v2":
            return True
    return False


def _log_metrics_schema(db_path: str) -> None:
    """Читает реальную таблицу метрик и не обращается к несуществующим колонкам путей."""
    if not db_path or not os.path.exists(db_path):
        logger.info(
            "База %s не найдена. Активный артефакт защищён по имени файла %s.",
            db_path or "(не задана)",
            LEGACY_ACTIVE_MODEL_FILENAME,
        )
        return
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='ml_model_metrics'")
        if not cur.fetchone():
            logger.info("Таблица ml_model_metrics отсутствует. Защита файла %s не зависит от БД.", LEGACY_ACTIVE_MODEL_FILENAME)
            conn.close()
            return
        cur.execute("PRAGMA table_info(ml_model_metrics)")
        cols = [row[1] for row in cur.fetchall()]
        if "is_active" not in cols:
            logger.info("В ml_model_metrics нет is_active. Защищён файл %s.", LEGACY_ACTIVE_MODEL_FILENAME)
            conn.close()
            return
        cur.execute("SELECT COUNT(*) FROM ml_model_metrics WHERE is_active = 1")
        active_rows = cur.fetchone()[0]
        conn.close()
        logger.info(
            "В ml_model_metrics активных строк метрик: %s. Пути к файлам схема не хранит; "
            "не удаляется %s и всё содержимое models/v2.",
            active_rows,
            LEGACY_ACTIVE_MODEL_FILENAME,
        )
    except Exception as exc:
        logger.warning("Не удалось прочитать ml_model_metrics: %s", exc)


def _iter_model_files(models_path: Path):
    if not models_path.exists():
        return
    for path in models_path.rglob("*"):
        if path.is_file() and path.suffix.lower() in MODEL_EXTENSIONS:
            yield path


def cleanup_legacy_models(models_dir: str, db_path: str = None, days: int = 30, keep_min: int = 3, dry_run: bool = True):
    """Ротация файлов моделей. dry_run=True ничего не удаляет."""
    models_path = Path(models_dir).resolve()
    if is_under_models_v2(models_path):
        logger.error("ОШИБКА БЕЗОПАСНОСТИ: очистка каталога models/v2 (%s) запрещена.", models_path)
        return 1
    if not models_path.exists():
        logger.info("Каталог %s не существует. Очистка не требуется.", models_path)
        return 0

    _log_metrics_schema(db_path)
    cutoff_time = time.time() - (days * 86400)
    all_files = list(_iter_model_files(models_path))
    if not all_files:
        logger.info("В каталоге %s нет файлов legacy-моделей.", models_path)
        return 0

    grouped = defaultdict(list)
    protected = []
    for model_file in all_files:
        if is_under_models_v2(model_file):
            protected.append((model_file, "Каталог models/v2 исключён из очистки"))
            continue
        if model_file.name == LEGACY_ACTIVE_MODEL_FILENAME:
            protected.append((model_file, "Активный артефакт legacy, который загружает приложение"))
            continue
        parts = model_file.stem.split("_")
        prefix = "_".join(parts[:2]) if len(parts) >= 2 else parts[0]
        grouped[prefix].append(model_file)

    to_delete = []
    to_keep = list(protected)

    for _prefix, files in grouped.items():
        files_sorted = sorted(files, key=lambda item: item.stat().st_mtime, reverse=True)
        for idx, model_file in enumerate(files_sorted):
            if idx < keep_min:
                to_keep.append((model_file, f"Входит в топ-{keep_min} свежих версий ({idx + 1}/{len(files_sorted)})"))
                continue
            age_days = (time.time() - model_file.stat().st_mtime) / 86400.0
            if model_file.stat().st_mtime < cutoff_time:
                to_delete.append((model_file, age_days))
            else:
                to_keep.append((model_file, f"Возраст {age_days:.1f} дн. <= {days} дн."))

    logger.info("--- Результаты аудита retention для %s (dry-run=%s) ---", models_path, dry_run)
    logger.info("Всего файлов: %s, сохраняется: %s, кандидатов на удаление: %s", len(all_files), len(to_keep), len(to_delete))
    for model_file, reason in to_keep:
        logger.info("  [СОХРАНЁН] %s — %s", model_file, reason)

    freed_bytes = 0
    for model_file, age_days in to_delete:
        size_kb = model_file.stat().st_size / 1024.0
        freed_bytes += model_file.stat().st_size
        if dry_run:
            logger.info("  [КАНДИДАТ (DRY-RUN)] %s (возраст %.1f дн., %.1f КБ)", model_file.name, age_days, size_kb)
        else:
            try:
                model_file.unlink()
                logger.info("  [УДАЛЁН] %s (возраст %.1f дн., %.1f КБ)", model_file.name, age_days, size_kb)
            except Exception as err:
                logger.error("  [ОШИБКА УДАЛЕНИЯ] %s: %s", model_file.name, err)

    logger.info("Освобождено места: %.2f МБ (dry-run=%s)", freed_bytes / (1024 * 1024), dry_run)
    if dry_run and to_delete:
        logger.info("Удаление не выполнено. Для реального удаления: CLEANUP_APPLY=1 или флаг --apply.")
    return 0


def resolve_dry_run(dry_run_flag: bool, apply_flag: bool) -> bool:
    """Dry-run по умолчанию. --dry-run запрещает удаление даже при CLEANUP_APPLY=1."""
    if dry_run_flag:
        return True
    apply_env = os.getenv("CLEANUP_APPLY", "").strip().lower() in {"1", "true", "yes"}
    if apply_flag or apply_env:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Безопасная очистка устаревших legacy ML моделей.")
    parser.add_argument("--models-dir", default="app/services/models", help="Каталог с legacy моделями")
    parser.add_argument("--db-path", default="data/pellets_data.db", help="Путь к SQLite базе")
    parser.add_argument("--days", type=int, default=30, help="Возраст файлов в днях для очистки")
    parser.add_argument("--keep-min", type=int, default=3, help="Минимум свежих версий каждого типа")
    parser.add_argument("--dry-run", action="store_true", help="Только показать кандидатов, ничего не удалять")
    parser.add_argument("--apply", action="store_true", help="Удалить кандидатов. По умолчанию dry-run.")
    args = parser.parse_args()

    dry_run = resolve_dry_run(args.dry_run, args.apply)
    if dry_run:
        logger.info("Режим dry-run: файлы не удаляются.")
    else:
        logger.info("Режим удаления включён (CLEANUP_APPLY или --apply).")

    return cleanup_legacy_models(
        models_dir=args.models_dir,
        db_path=args.db_path,
        days=args.days,
        keep_min=args.keep_min,
        dry_run=dry_run,
    )


if __name__ == "__main__":
    sys.exit(main())

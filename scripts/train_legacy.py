#!/usr/bin/env python3
"""CLI скрипт для автономного обучения legacy ML моделей вне веб-воркеров.

Использование:
    python scripts/train_legacy.py [--algorithm random_forest] [--db-path data/pellets_data.db]
"""
import argparse
import logging
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.services.ml_optimizer import PelletMLSystem

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_legacy")

ALGO_MAP = {
    "linear": "ridge",
    "ridge": "ridge",
    "random_forest": "random_forest",
    "gradient_boosting": "gradient_boosting",
    "xgboost": "xgboost",
    "auto": "auto",
}


def main():
    parser = argparse.ArgumentParser(description="Автономное обучение legacy ML-моделей Pellets Analyzer.")
    parser.add_argument("--db-path", default=os.path.join("data", "pellets_data.db"), help="Путь к SQLite базе данных")
    parser.add_argument("--models-dir", default=None, help="Каталог для сохранения pellet_models.joblib")
    parser.add_argument(
        "--algorithm",
        default="random_forest",
        choices=sorted(ALGO_MAP),
        help="Алгоритм регрессии",
    )
    args = parser.parse_args()

    db_path = args.db_path
    if not os.path.isabs(db_path):
        db_path = os.path.join(BASE_DIR, db_path)
    if not os.path.exists(db_path):
        logger.error("База данных не найдена: %s", db_path)
        return 1

    models_dir = args.models_dir
    if models_dir and not os.path.isabs(models_dir):
        models_dir = os.path.join(BASE_DIR, models_dir)

    logger.info("Инициализация PelletMLSystem для БД: %s", db_path)
    ml_system = PelletMLSystem(
        db_path=db_path,
        allow_training=True,
        allow_auto_train=False,
        models_dir=models_dir,
    )

    target_properties = list(ml_system.predictor.target_properties_mapping.keys())
    algorithm = ALGO_MAP[args.algorithm]
    logger.info("Запуск обучения для свойств: %s (алгоритм: %s)", target_properties, algorithm)

    result = ml_system.train_models(target_properties=target_properties, algorithm=algorithm)
    if result.get("success"):
        artifact = os.path.join(ml_system.predictor.models_dir, "pellet_models.joblib")
        logger.info("Обучение успешно завершено. Артефакт: %s", artifact)
        logger.info("Обучено моделей: %s", result.get("trained_count"))
        return 0

    logger.error("Ошибка при обучении: %s", result.get("error"))
    return 1


if __name__ == "__main__":
    sys.exit(main())

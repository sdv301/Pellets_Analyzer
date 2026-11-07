import os
import sqlite3
import time
import pytest
from pathlib import Path
from scripts.cleanup_models import cleanup_legacy_models, get_active_model_paths


def test_cleanup_models_protects_active_and_fresh(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    db_file = str(tmp_path / "test.db")

    # Создаем базу и таблицу ml_model_metrics
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE ml_model_metrics (
            id INTEGER PRIMARY KEY,
            model_path TEXT,
            scaler_path TEXT,
            is_active INTEGER
        )
    """)

    # Создаем тестовые файлы моделей (имитируем старые файлы 40 дней назад)
    old_time = time.time() - (40 * 86400)
    now_time = time.time()

    # 1. Активная модель (старая, но активная в БД) -> ДОЛЖНА БЫТЬ СОХРАНЕНА
    active_model = models_dir / "model_q_active.joblib"
    active_model.write_bytes(b"active model data")
    os.utime(active_model, (old_time, old_time))

    cur.execute("INSERT INTO ml_model_metrics (model_path, is_active) VALUES (?, 1)", (str(active_model),))
    conn.commit()
    conn.close()

    # 2. Неактивные старые модели (4 штуки)
    # 3 самых свежих из них должны остаться (keep_min=3), а 4-я старая должна удалиться
    f1 = models_dir / "model_q_v1.joblib"
    f1.write_bytes(b"data1")
    os.utime(f1, (old_time + 100, old_time + 100))

    f2 = models_dir / "model_q_v2.joblib"
    f2.write_bytes(b"data2")
    os.utime(f2, (old_time + 200, old_time + 200))

    f3 = models_dir / "model_q_v3.joblib"
    f3.write_bytes(b"data3")
    os.utime(f3, (old_time + 300, old_time + 300))

    f4 = models_dir / "model_q_v4_very_old.joblib"
    f4.write_bytes(b"data4")
    os.utime(f4, (old_time - 1000, old_time - 1000))

    # Сначала проверяем dry-run
    res_dry = cleanup_legacy_models(
        models_dir=str(models_dir),
        db_path=db_file,
        days=30,
        keep_min=3,
        dry_run=True
    )
    assert res_dry == 0
    assert f4.exists(), "В dry-run режиме файлы не должны удаляться"

    # Теперь запускаем реальную очистку
    res = cleanup_legacy_models(
        models_dir=str(models_dir),
        db_path=db_file,
        days=30,
        keep_min=3,
        dry_run=False
    )
    assert res == 0

    # Проверки:
    # Активная модель сохранена
    assert active_model.exists(), "Активная модель в БД должна быть защищена!"
    # Топ-3 свежих сохранены
    assert f1.exists()
    assert f2.exists()
    assert f3.exists()
    # 4-я устаревшая удалена
    assert not f4.exists(), "Старая неактивная модель сверх keep_min должна быть удалена"


def test_cleanup_models_strictly_forbids_v2_path(tmp_path):
    v2_dir = tmp_path / "models" / "v2"
    v2_dir.mkdir(parents=True)
    f = v2_dir / "model.joblib"
    f.write_bytes(b"v2 artifact")

    # Попытка запустить очистку на каталоге v2
    res = cleanup_legacy_models(models_dir=str(v2_dir), days=0, keep_min=0)
    assert res == 1, "Очистка в каталоге v2 должна завершаться с кодом ошибки!"
    assert f.exists(), "Файлы в v2 ни при каких условиях не должны удаляться!"

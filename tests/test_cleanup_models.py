import os
import sqlite3
import time
from pathlib import Path

from app.database.database import init_db
from scripts.cleanup_models import (
    LEGACY_ACTIVE_MODEL_FILENAME,
    cleanup_legacy_models,
    is_under_models_v2,
    main,
)


def _touch(path: Path, mtime: float, payload: bytes = b"model") -> None:
    path.write_bytes(payload)
    os.utime(path, (mtime, mtime))


def _real_db(tmp_path: Path) -> str:
    db_file = str(tmp_path / "pellets.db")
    init_db(db_file)
    conn = sqlite3.connect(db_file)
    cols = [row[1] for row in conn.execute("PRAGMA table_info(ml_model_metrics)")]
    assert "model_path" not in cols
    assert "scaler_path" not in cols
    assert "is_active" in cols
    conn.execute(
        """
        INSERT INTO ml_model_metrics (target_property, algorithm, r2_score, is_active)
        VALUES ('q', 'random_forest', 0.5, 1)
        """
    )
    conn.commit()
    conn.close()
    return db_file


def test_cleanup_uses_real_schema_and_protects_active_legacy_model(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    db_file = _real_db(tmp_path)
    old_time = time.time() - (40 * 86400)

    # Oldest file in the pellet_models* group. keep_min=3 would drop it
    # if protection depended on the missing model_path column.
    active_model = models_dir / LEGACY_ACTIVE_MODEL_FILENAME
    _touch(active_model, old_time - 5000, b"active legacy")
    for idx, delta in enumerate((100, 200, 300), start=1):
        _touch(models_dir / f"pellet_models_v{idx}.joblib", old_time + delta, f"v{idx}".encode())

    # A separate group with 4 stale files: only the oldest beyond keep_min goes.
    for idx, delta in enumerate((1000, 2000, 3000, 4000), start=1):
        _touch(models_dir / f"model_q_v{idx}.joblib", old_time + delta, f"q{idx}".encode())
    oldest_q = models_dir / "model_q_v1.joblib"

    dry = cleanup_legacy_models(
        models_dir=str(models_dir),
        db_path=db_file,
        days=30,
        keep_min=3,
        dry_run=True,
    )
    assert dry == 0
    assert active_model.exists()
    assert oldest_q.exists()

    res = cleanup_legacy_models(
        models_dir=str(models_dir),
        db_path=db_file,
        days=30,
        keep_min=3,
        dry_run=False,
    )
    assert res == 0
    assert active_model.exists(), "Активный legacy-артефакт pellet_models.joblib нельзя удалять"
    assert (models_dir / "pellet_models_v1.joblib").exists()
    assert (models_dir / "pellet_models_v2.joblib").exists()
    assert (models_dir / "pellet_models_v3.joblib").exists()
    assert (models_dir / "model_q_v2.joblib").exists()
    assert (models_dir / "model_q_v3.joblib").exists()
    assert (models_dir / "model_q_v4.joblib").exists()
    assert not oldest_q.exists(), "Старый неактивный файл сверх keep_min должен удаляться"


def test_cleanup_models_strictly_forbids_v2_path(tmp_path):
    v2_dir = tmp_path / "models" / "v2"
    v2_dir.mkdir(parents=True)
    artifact = v2_dir / "custom_old.joblib"
    _touch(artifact, time.time() - (400 * 86400), b"v2 artifact")
    legacy_named = v2_dir / LEGACY_ACTIVE_MODEL_FILENAME
    _touch(legacy_named, time.time() - (400 * 86400), b"v2 legacy name")

    res = cleanup_legacy_models(models_dir=str(v2_dir), days=0, keep_min=0, dry_run=False)
    assert res == 1
    assert artifact.exists()
    assert legacy_named.exists()
    assert is_under_models_v2(artifact)
    assert is_under_models_v2(v2_dir)


def test_cleanup_parent_tree_never_deletes_models_v2(tmp_path):
    root = tmp_path / "proj"
    legacy = root / "app" / "services" / "models"
    v2 = root / "models" / "v2"
    legacy.mkdir(parents=True)
    v2.mkdir(parents=True)
    stale = v2 / "custom_old.pkl"
    _touch(stale, time.time() - (400 * 86400), b"do not delete")
    active = legacy / LEGACY_ACTIVE_MODEL_FILENAME
    _touch(active, time.time() - (400 * 86400), b"active")

    res = cleanup_legacy_models(
        models_dir=str(root),
        days=1,
        keep_min=0,
        dry_run=False,
    )
    assert res == 0
    assert stale.exists()
    assert active.exists()


def test_cli_defaults_to_dry_run(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    stale = models_dir / "model_q_old.joblib"
    _touch(stale, time.time() - (40 * 86400))
    monkeypatch.delenv("CLEANUP_APPLY", raising=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "cleanup_models.py",
            "--models-dir",
            str(models_dir),
            "--db-path",
            str(tmp_path / "missing.db"),
            "--days",
            "30",
            "--keep-min",
            "0",
        ],
    )
    assert main() == 0
    assert stale.exists()


def test_cli_apply_env_deletes_only_unprotected(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    db_file = _real_db(tmp_path)
    old = time.time() - (40 * 86400)
    active = models_dir / LEGACY_ACTIVE_MODEL_FILENAME
    _touch(active, old, b"active")
    stale = models_dir / "model_q_old.joblib"
    _touch(stale, old, b"stale")
    monkeypatch.setenv("CLEANUP_APPLY", "1")
    monkeypatch.setattr(
        "sys.argv",
        [
            "cleanup_models.py",
            "--models-dir",
            str(models_dir),
            "--db-path",
            db_file,
            "--days",
            "30",
            "--keep-min",
            "0",
        ],
    )
    assert main() == 0
    assert active.exists()
    assert not stale.exists()


def test_explicit_dry_run_wins_over_apply_env(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    stale = models_dir / "model_q_old.joblib"
    _touch(stale, time.time() - (40 * 86400))
    monkeypatch.setenv("CLEANUP_APPLY", "1")
    monkeypatch.setattr(
        "sys.argv",
        [
            "cleanup_models.py",
            "--models-dir",
            str(models_dir),
            "--days",
            "30",
            "--keep-min",
            "0",
            "--dry-run",
        ],
    )
    assert main() == 0
    assert stale.exists()


def test_entrypoint_cleanup_dry_run_by_default():
    text = Path("entrypoint.sh").read_text(encoding="utf-8")
    assert "cleanup_models.py" in text
    assert "CLEANUP_APPLY" in text
    assert "--dry-run" in text
    assert "--apply" in text
    # Unconditional deletion (the previous entrypoint line) must not remain.
    assert "cleanup_models.py --models-dir /app/app/services/models --db-path /app/data/pellets_data.db --days 30 --keep-min 3 || true" not in text

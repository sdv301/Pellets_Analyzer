import subprocess
import sys
from pathlib import Path

import pandas as pd

from app.database.database import init_db, insert_data


ROOT = Path(__file__).resolve().parents[1]


def test_train_legacy_imports_pellet_ml_system():
    source = (ROOT / "scripts" / "train_legacy.py").read_text(encoding="utf-8")
    assert "AIMLSystem" not in source
    assert "PelletMLSystem" in source
    import scripts.train_legacy as train_legacy

    assert hasattr(train_legacy, "main")


def test_train_legacy_cli_trains_and_saves_model(tmp_path):
    db_path = tmp_path / "fixture.db"
    init_db(str(db_path))
    rows = []
    for idx in range(8):
        sawdust = 40 + idx
        straw = 100 - sawdust
        rows.append({
            "composition": f"{sawdust}% Опилки, {straw}% Солома",
            "q": 15.0 + idx * 0.35,
        })
    insert_data(str(db_path), "measured_parameters", pd.DataFrame(rows))
    models_dir = tmp_path / "models"

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "train_legacy.py"),
            "--db-path",
            str(db_path),
            "--algorithm",
            "linear",
            "--models-dir",
            str(models_dir),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    artifact = models_dir / "pellet_models.joblib"
    assert artifact.is_file()
    assert artifact.stat().st_size > 0
    assert "AIMLSystem" not in proc.stderr

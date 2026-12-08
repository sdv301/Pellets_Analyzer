import pandas as pd

from app.database.database import init_db, insert_data
from app.services.ml_optimizer import PelletMLSystem


def _system(tmp_path, rows=None) -> PelletMLSystem:
    db_path = tmp_path / "pellets.db"
    init_db(str(db_path))
    if rows is not None:
        insert_data(str(db_path), "measured_parameters", pd.DataFrame(rows))
    system = PelletMLSystem(
        db_path=str(db_path),
        allow_training=False,
        models_dir=str(tmp_path / "models"),
    )
    return system


def test_train_models_refuses_in_web_process(tmp_path):
    system = _system(tmp_path, rows=[{
        "composition": "60% Опилки, 40% Солома",
        "q": 18.0,
    }])
    called = []
    system.predictor.train = lambda *args, **kwargs: called.append(1) or {"success": True}
    result = system.train_models(target_properties=["q"], algorithm="ridge")
    assert called == []
    assert result["success"] is False
    assert "train_legacy.py" in result["error"]


def test_augment_database_writes_rows_without_training(tmp_path):
    system = _system(tmp_path, rows=[{
        "composition": "60% Опилки, 40% Солома",
        "q": 18.0,
        "density": 1000.0,
    }])
    called = []
    system.train_models = lambda *args, **kwargs: called.append(1) or {"success": True}
    result = system.augment_database(variations_count=1, confidence_interval=1.0)
    assert result["success"] is True
    assert called == []
    assert result["training_started"] is False
    assert "train_legacy.py" in result["cli_command"]
    assert "train_legacy.py" in result["message"]
    assert result["added_count"] == 1


def test_load_excel_writes_rows_without_training(tmp_path):
    system = _system(tmp_path)
    frame = pd.DataFrame([
        {"Составы": "70% Опилки, 30% Солома", "Q, МДж/кг": 17.5},
        {"Составы": "55% Опилки, 45% Картон", "Q, МДж/кг": 16.2},
    ])
    excel_path = tmp_path / "lab.xlsx"
    frame.to_excel(excel_path, index=False)
    called = []
    system.train_models = lambda *args, **kwargs: called.append(1) or {"success": True}
    result = system.load_excel_data(excel_path=str(excel_path))
    assert result["success"] is True, result
    assert called == []
    assert result["training_started"] is False
    assert "train_legacy.py" in result["message"]
    assert result["records_count"] == 2


def test_augment_route_does_not_train(admin_client, db_path, monkeypatch):
    import app.services.ml_optimizer as ml_optimizer

    insert_data(db_path, "measured_parameters", pd.DataFrame([{
        "composition": "60% Опилки, 40% Солома",
        "q": 18.0,
    }]))
    ml_optimizer._ml_system = None
    called = []

    def _refuse(self, *args, **kwargs):
        called.append(1)
        return {"success": False, "error": "train should not run"}

    monkeypatch.setattr(ml_optimizer.PelletMLSystem, "train_models", _refuse)
    try:
        response = admin_client.post(
            "/ml_augment_database",
            data={"variations_count": "1", "confidence_interval": "1"},
        )
        assert response.status_code == 200
        body = response.get_json()
        assert body["success"] is True
        assert called == []
        assert body["training_started"] is False
        assert "train_legacy.py" in body["message"]
    finally:
        ml_optimizer._ml_system = None

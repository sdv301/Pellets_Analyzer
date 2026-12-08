import json
import sqlite3

import pytest

from app.database.database import init_db
from app.services.recipe_schema import (
    RecipeError,
    migrate_saved_recipes,
    normalize_recipe,
    parse_stored_composition,
)


def test_normalize_drops_zeros_and_keeps_names():
    document = normalize_recipe({
        "recipe_name": "Смесь",
        "composition": {"Опилки": 70, "Картон": 30, "Солома": 0},
        "model_version": "v2",
        "target_property": "q",
    })
    assert document["schema_version"] == 1
    assert document["composition"] == {"Опилки": 70.0, "Картон": 30.0}
    assert document["components"][0] == {"name": "Опилки", "share_pct": 70.0}
    assert document["model_version"] == "v2"
    assert document["target_property"] == "q"


def test_normalize_converts_fraction_shares():
    document = normalize_recipe({"components": [
        {"name": "Опилки", "share_pct": 0.7},
        {"name": "Картон", "share_pct": 0.3},
    ]})
    assert document["composition"]["Опилки"] == 70.0
    assert document["composition"]["Картон"] == 30.0
    assert sum(document["composition"].values()) == 100.0


def test_normalize_rejects_bad_sum_and_unknown():
    with pytest.raises(RecipeError):
        normalize_recipe({"composition": {"Опилки": 80, "Картон": 80}})
    with pytest.raises(RecipeError):
        normalize_recipe(
            {"composition": {"Нет такого": 100}},
            known_names={"Опилки"},
        )


def test_legacy_flat_json_round_trip_and_migration(tmp_path):
    db_path = tmp_path / "recipes.db"
    init_db(str(db_path))
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        INSERT INTO saved_recipes (user_id, recipe_name, composition_json, notes)
        VALUES (1, 'Старый', ?, '')
        """,
        (json.dumps({"Опилки": 60, "Картон": 40}, ensure_ascii=False),),
    )
    conn.commit()
    updated = migrate_saved_recipes(conn)
    conn.commit()
    assert updated == 1
    raw = conn.execute("SELECT composition_json, schema_version FROM saved_recipes").fetchone()
    stored = json.loads(raw[0])
    assert stored["schema_version"] == 1
    assert raw[1] == 1
    loaded = parse_stored_composition(raw[0])
    assert loaded["composition"] == {"Опилки": 60.0, "Картон": 40.0}
    assert migrate_saved_recipes(conn) == 0
    conn.close()


def test_save_recipe_api_returns_schema(authed_client):
    response = authed_client.post("/api/ml/save_recipe", json={
        "composition": {"Опилки": 0.6, "Картон": 0.4},
        "recipe_name": "Доли 0-1",
        "target_property": "q",
    })
    assert response.status_code == 200
    body = response.get_json()
    assert body["schema_version"] == 1
    assert body["composition"]["Опилки"] == 60.0
    assert body["components"][0]["share_pct"] == 60.0
    listed = authed_client.get("/api/ml/saved_recipes").get_json()["recipes"][0]
    assert listed["composition"]["Картон"] == 40.0
    assert listed["schema_version"] == 1
    assert listed["model_version"]

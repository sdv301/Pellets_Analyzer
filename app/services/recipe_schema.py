"""Единая схема рецепта.

Доли всегда в процентах и в сумме дают 100. Старые записи, где
composition_json — плоский словарь {имя: число}, читаются как раньше.
Доли 0–1 (сумма около 1) переводятся в проценты.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = 1
SUM_TOLERANCE = 0.5


class RecipeError(ValueError):
    pass


def _as_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise RecipeError(f"Нечисловая доля для компонента {name}") from exc
    if math.isnan(number) or math.isinf(number):
        raise RecipeError(f"Недопустимая доля для компонента {name}")
    return number


def _pairs_from_payload(payload: Dict[str, Any]) -> List[tuple]:
    components = payload.get("components")
    if isinstance(components, list) and components:
        pairs = []
        for item in components:
            if not isinstance(item, dict):
                raise RecipeError("Элемент components должен быть объектом {name, share_pct}")
            name = item.get("name", item.get("component"))
            share = item.get("share_pct", item.get("percent", item.get("value")))
            pairs.append((name, share))
        return pairs
    composition = payload.get("composition", payload)
    if not isinstance(composition, dict) or not composition:
        raise RecipeError("Состав должен быть словарём долей или списком components")
    return list(composition.items())


def normalize_recipe(
    payload: Dict[str, Any],
    *,
    known_names: Optional[set] = None,
    model_version: Optional[str] = None,
    author_id: Optional[int] = None,
    max_name_len: int = 120,
) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise RecipeError("Рецепт должен быть объектом")
    pairs = _pairs_from_payload(payload)
    cleaned = []
    for raw_name, raw_share in pairs:
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise RecipeError("Имя компонента должно быть непустой строкой")
        name = " ".join(raw_name.strip().split())
        if any(ch in name for ch in ("\r", "\n", "\t", "\x00")):
            raise RecipeError("Некорректное имя компонента")
        if len(name) > max_name_len:
            raise RecipeError(f"Имя компонента длиннее {max_name_len} символов")
        share = _as_float(raw_share, name)
        if share < -1e-9 or share > 100:
            raise RecipeError(f"Доля {name} вне диапазона 0..100")
        if share > 0.05:
            cleaned.append((name, share))
    if not cleaned:
        raise RecipeError("В рецепте нет положительных долей")
    if len(cleaned) > 50:
        raise RecipeError("Слишком много компонентов")

    total = sum(share for _name, share in cleaned)
    # Доли 0–1: сумма около 1, ни одно значение не больше 1.
    if 0 < total <= 1.05 and max(share for _name, share in cleaned) <= 1:
        cleaned = [(name, share * 100.0) for name, share in cleaned]
        total = sum(share for _name, share in cleaned)
    if abs(total - 100.0) > SUM_TOLERANCE:
        raise RecipeError(f"Сумма долей должна быть 100% (±{SUM_TOLERANCE}), сейчас {total:.1f}%")

    merged: Dict[str, float] = {}
    for name, share in cleaned:
        if known_names is not None and name not in known_names:
            raise RecipeError(f"Неизвестный компонент: {name}")
        merged[name] = merged.get(name, 0.0) + share

    items = sorted(merged.items(), key=lambda item: (-item[1], item[0]))
    rounded = [(name, round(share, 2)) for name, share in items]
    drift = round(100.0 - sum(share for _name, share in rounded), 2)
    if rounded and drift:
        name, share = rounded[0]
        rounded[0] = (name, round(share + drift, 2))

    components = [{"name": name, "share_pct": share} for name, share in rounded if share > 0]
    composition = {item["name"]: item["share_pct"] for item in components}
    predictions = payload.get("predictions") if isinstance(payload.get("predictions"), dict) else {}
    lab_actuals = payload.get("lab_actuals") if isinstance(payload.get("lab_actuals"), dict) else {}
    residuals = payload.get("residuals") if isinstance(payload.get("residuals"), dict) else {}
    notes = payload.get("notes") if isinstance(payload.get("notes"), str) else ""
    target = payload.get("target_property")
    version = payload.get("model_version") or model_version
    return {
        "schema_version": SCHEMA_VERSION,
        "name": payload.get("recipe_name") or payload.get("name") or "",
        "notes": notes,
        "model_version": version,
        "target_property": target if isinstance(target, str) and target else None,
        "author_id": author_id if author_id is not None else payload.get("author_id"),
        "components": components,
        "composition": composition,
        "predictions": predictions,
        "lab_actuals": lab_actuals,
        "residuals": residuals,
    }


def parse_stored_composition(raw: str) -> Dict[str, Any]:
    """Читает и старый плоский словарь, и документ schema_version=1."""
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError:
        data = {}
    if isinstance(data, dict) and isinstance(data.get("components"), list):
        return normalize_recipe(data, known_names=None)
    if isinstance(data, dict):
        return normalize_recipe({"composition": data}, known_names=None)
    raise RecipeError("Не удалось прочитать состав рецепта")


def migrate_saved_recipes(conn) -> int:
    """Переписывает плоские composition_json в документ схемы 1. Возвращает число строк."""
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='saved_recipes'")
    if not cursor.fetchone():
        return 0
    cursor.execute("PRAGMA table_info(saved_recipes)")
    columns = {row[1] for row in cursor.fetchall()}
    if "schema_version" not in columns:
        cursor.execute("ALTER TABLE saved_recipes ADD COLUMN schema_version INTEGER DEFAULT 1")
    if "model_version" not in columns:
        cursor.execute("ALTER TABLE saved_recipes ADD COLUMN model_version TEXT")
    if "target_property" not in columns:
        cursor.execute("ALTER TABLE saved_recipes ADD COLUMN target_property TEXT")
    cursor.execute("SELECT id, composition_json, schema_version FROM saved_recipes")
    updated = 0
    for row_id, raw, schema_version in cursor.fetchall():
        try:
            data = json.loads(raw or "{}")
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("components"), list) and schema_version == SCHEMA_VERSION:
            continue
        try:
            document = parse_stored_composition(raw or "{}")
        except RecipeError:
            continue
        cursor.execute(
            """
            UPDATE saved_recipes
            SET composition_json = ?, schema_version = ?, model_version = COALESCE(model_version, ?)
            WHERE id = ?
            """,
            (
                json.dumps(document, ensure_ascii=False),
                SCHEMA_VERSION,
                document.get("model_version"),
                row_id,
            ),
        )
        updated += 1
    return updated

from app.routes.main import component_mention_counts


def test_dashboard_counts_real_component_names_not_prefixes():
    counts = component_mention_counts([
        "Опыт: 67.8% Опилки, 32.2% Картон",
        "УЧИТЕЛЬ: 90% Опилки, 10% Солома",
        "95% Опилки, 5% Картон",
        "10% картон",
        "20% Рисовая_шелуха",
    ])
    names = [name for name, _count in counts]
    assert names[0] == "Опилки"
    assert names.count("Картон") == 1
    assert "Солома" in names
    assert "Рисовая шелуха" in names
    assert all("_" not in name for name in names)
    assert "Опыт:" not in names
    assert "УЧИТЕЛЬ:" not in names
    assert "90%" not in names

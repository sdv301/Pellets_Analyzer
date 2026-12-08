import json
import re
import subprocess
from pathlib import Path


def _validate_function_source() -> str:
    html = Path("templates/ml_dashboard.html").read_text(encoding="utf-8")
    match = re.search(
        r"function validateImportedShare\(name, rawVal\) \{.*?\n    \}",
        html,
        re.S,
    )
    assert match, "validateImportedShare must live in ml_dashboard.html"
    return match.group(0)


def test_recipe_import_rejects_empty_cells():
    source = _validate_function_source()
    script = source + """
const cases = [
  ["Опилки", "", false],
  ["Опилки", "   ", false],
  ["Опилки", null, false],
  ["Опилки", undefined, false],
  ["Опилки", "0", true, 0],
  ["Опилки", "10.5", true, 10.5],
  ["Опилки", 0, true, 0],
  ["Опилки", "abc", false],
  ["Опилки", "1e999", false],
  ["Опилки", "-1", false],
];
const failures = [];
for (const [name, raw, ok, expected] of cases) {
  const result = validateImportedShare(name, raw);
  if (result.ok !== ok) {
    failures.push(`raw=${JSON.stringify(raw)} expected ok=${ok} got ${JSON.stringify(result)}`);
  } else if (ok && result.value !== expected) {
    failures.push(`raw=${JSON.stringify(raw)} value ${result.value} != ${expected}`);
  } else if (!ok && !result.error) {
    failures.push(`raw=${JSON.stringify(raw)} missing error`);
  }
}
if (failures.length) {
  console.error(failures.join("\\n"));
  process.exit(1);
}
"""
    proc = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_dashboard_mentions_cli_after_data_write():
    html = Path("templates/ml_dashboard.html").read_text(encoding="utf-8")
    assert html.count("train_legacy.py") >= 2
    assert "validateImportedShare" in html
    assert "title.textContent = r.recipe_name" in html
    assert "compDesc.textContent" in html

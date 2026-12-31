"""Architecture boundary tests enforcing PRD §9.2 dependency rules."""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path("src/t2s")


def _extract_imports(py_file: Path) -> set[str]:
    """Return all imported module names from a Python source file."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def _module_files(subpackage: str) -> list[Path]:
    """Return all Python files under src/t2s/<subpackage>."""
    target = SRC_ROOT / subpackage
    return sorted(target.rglob("*.py"))


def test_sql_module_does_not_depend_on_training_or_ml_frameworks() -> None:
    """PRD §9.2: Modul sql tidak bergantung pada modul training."""
    forbidden_prefixes = ("t2s.training", "torch", "unsloth", "trl", "peft", "vllm", "t2s.api")
    for py_file in _module_files("sql"):
        imports = _extract_imports(py_file)
        violations = [
            imp for imp in imports if any(imp.startswith(prefix) for prefix in forbidden_prefixes)
        ]
        assert not violations, f"Forbidden imports in {py_file}: {violations}"


def test_schema_module_does_not_depend_on_training_or_api() -> None:
    """Schema layer must stay decoupled from training and API layers."""
    forbidden_prefixes = ("t2s.training", "t2s.api")
    for py_file in _module_files("schema"):
        imports = _extract_imports(py_file)
        violations = [
            imp for imp in imports if any(imp.startswith(prefix) for prefix in forbidden_prefixes)
        ]
        assert not violations, f"Forbidden imports in {py_file}: {violations}"


def test_agent_module_does_not_depend_on_api() -> None:
    """PRD §9.2 dependency direction: api -> agent -> schema, sql."""
    for py_file in _module_files("agent"):
        imports = _extract_imports(py_file)
        violations = [imp for imp in imports if imp.startswith("t2s.api")]
        assert not violations, f"Forbidden imports in {py_file}: {violations}"


def test_colab_scripts_forbid_future_imports() -> None:
    """colab exec --env prepends `import os`, causing SyntaxError if __future__ imports exist."""
    for py_file in sorted(Path("scripts/colab").glob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        assert "from __future__ import" not in text, (
            f"{py_file} must not use `from __future__ import` because `colab exec --env` "
            "prepends environment assignments before line 1."
        )

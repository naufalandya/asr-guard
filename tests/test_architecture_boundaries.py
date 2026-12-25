"""AST-enforced Clean Architecture boundary tests for ASR-Guard."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "asr_guard"
STDLIB_ROOTS = frozenset(sys.stdlib_module_names) | {"__future__"}

FORBIDDEN_IO_STDLIB_ROOTS = frozenset(
    {
        "ctypes",
        "http",
        "io",
        "json",
        "multiprocessing",
        "os",
        "pathlib",
        "shutil",
        "socket",
        "sqlite3",
        "ssl",
        "subprocess",
        "sys",
        "tempfile",
        "urllib",
        "wave",
    }
)


def _collect_imports(py_file: Path) -> list[tuple[str, int]]:
    """Return `(module_name, relative_level)` for every import in `py_file`."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imported: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append((alias.name, 0))
        elif isinstance(node, ast.ImportFrom):
            imported.append((node.module or "", node.level))
    return imported


def test_domain_layer_has_zero_io_or_external_imports() -> None:
    domain_dir = SRC_ROOT / "domain"
    py_files = sorted(domain_dir.rglob("*.py"))
    assert py_files, "Expected Python modules in src/asr_guard/domain/"

    violations: list[str] = []
    for py_file in py_files:
        for mod, level in _collect_imports(py_file):
            if level > 1:
                violations.append(
                    f"{py_file.name}: relative import escapes domain/ (level={level}, module={mod!r})"
                )
                continue
            if level == 1:
                continue  # intra-domain relative import

            root = mod.split(".")[0]
            if root == "asr_guard":
                if not mod.startswith("asr_guard.domain"):
                    violations.append(
                        f"{py_file.name}: violates inward dependency rule: {mod!r}"
                    )
                continue

            if root in FORBIDDEN_IO_STDLIB_ROOTS:
                violations.append(f"{py_file.name}: forbidden I/O import {mod!r}")
            elif root not in STDLIB_ROOTS:
                violations.append(
                    f"{py_file.name}: third-party import {mod!r} is forbidden in domain/"
                )

    assert not violations, "Domain boundary violations:\n" + "\n".join(violations)


def test_application_layer_only_imports_domain_and_pure_stdlib() -> None:
    app_dir = SRC_ROOT / "application"
    py_files = sorted(app_dir.rglob("*.py"))
    assert py_files, "Expected Python modules in src/asr_guard/application/"

    violations: list[str] = []
    for py_file in py_files:
        for mod, level in _collect_imports(py_file):
            if level > 1:
                violations.append(
                    f"{py_file.name}: relative import escapes application/ (level={level}, module={mod!r})"
                )
                continue
            if level == 1:
                continue  # intra-application relative import

            root = mod.split(".")[0]
            if root == "asr_guard":
                if not mod.startswith(("asr_guard.domain", "asr_guard.application")):
                    violations.append(
                        f"{py_file.name}: violates Clean Architecture outer import: {mod!r}"
                    )
                continue

            if root in FORBIDDEN_IO_STDLIB_ROOTS:
                violations.append(
                    f"{py_file.name}: forbidden I/O or DSP stdlib import {mod!r}"
                )
            elif root not in STDLIB_ROOTS:
                violations.append(
                    f"{py_file.name}: third-party import {mod!r} is forbidden in application/"
                )

    assert not violations, "Application boundary violations:\n" + "\n".join(violations)

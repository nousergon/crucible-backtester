"""Coverage-scope guard (config#12954).

Pins three properties of how CI measures coverage, so they cannot silently
narrow:

1. CI measures the **entire repository source tree** (``--cov=.``), not one
   submodule, and every source module in the repo falls inside that scope.
2. Coverage configuration has **exactly one enforced floor**, and it is at
   least 74.
3. The coverage **omission list** matches the justified, existing list in
   ``pyproject.toml`` — tests + the virtualenv + sibling repos checked out for
   cross-repo parity tests. Nothing else may be dropped from measurement.

Rationale lives in ``pyproject.toml`` and the README's "How to run the test
suite" section.
"""

from __future__ import annotations

import fnmatch
import re
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_DIRS = (REPO_ROOT / ".github" / "workflows",)
PYPROJECT = REPO_ROOT / "pyproject.toml"
MIN_FLOOR = 74

# The justified omission list. Sibling-repo entries exist because CI checks
# out other repositories into this tree for parity tests; that is other
# repos' code, measured by their own suites (config-I7619).
EXPECTED_OMIT = [
    "tests/*",
    ".venv/*",
    "venv/*",
    ".executor-src/*",
    ".sf-defs/*",
]

# Directories that are never "source modules" of this repository.
NON_SOURCE_DIRS = {
    "tests",
    ".venv",
    "venv",
    "env",
    ".git",
    "node_modules",
    "__pycache__",
    "build",
    "dist",
    ".executor-src",
    ".sf-defs",
    ".github",
    "htmlcov",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
}


def _workflow_files() -> list[Path]:
    files: list[Path] = []
    for directory in WORKFLOW_DIRS:
        if directory.is_dir():
            files.extend(sorted(p for p in directory.rglob("*") if p.is_file()))
    assert files, "no CI workflow files found under .github/workflows"
    return files


def _workflow_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in _workflow_files())


def _cov_targets(text: str) -> list[str]:
    """Every ``--cov=X`` / ``--cov X`` target mentioned in CI."""
    targets = re.findall(r"--cov[= ]\s*([^\s'\"\\]+)", text)
    return [t.rstrip(",;") for t in targets]


def _assert_whole_tree_cov(text: str) -> None:
    """The single predicate behind the CI scope guard (reused by the sentinel test)."""
    targets = _cov_targets(text)
    assert targets, "CI does not pass --cov at all"
    assert "." in targets, f"CI coverage target must be '.', got {targets!r}"
    for target in targets:
        assert target == ".", (
            "CI --cov target must be the whole repository tree ('.'); "
            f"narrowing it to {target!r} puts source modules outside the measured scope"
        )


def _pyproject() -> dict:
    with PYPROJECT.open("rb") as handle:
        return tomllib.load(handle)


def _coverage_run() -> dict:
    return _pyproject().get("tool", {}).get("coverage", {}).get("run", {})


def _coverage_report() -> dict:
    return _pyproject().get("tool", {}).get("coverage", {}).get("report", {})


def _source_root() -> Path:
    sources = _coverage_run().get("source", ["."])
    assert isinstance(sources, list), f"coverage source must be a list, got {sources!r}"
    assert len(sources) == 1, f"expected a single coverage source root, got {sources!r}"
    root = (REPO_ROOT / sources[0]).resolve()
    assert root == REPO_ROOT, f"coverage source must be the repo root, got {root}"
    return root


def _source_modules() -> list[Path]:
    root = _source_root()
    modules: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).parts[:-1]
        if any(part in NON_SOURCE_DIRS for part in parts):
            continue
        modules.append(path.relative_to(root))
    return modules


def test_ci_measures_whole_repository_tree() -> None:
    _assert_whole_tree_cov(_workflow_text())


def test_coverage_source_is_repository_root() -> None:
    assert _source_root() == REPO_ROOT


def test_every_source_module_is_in_measured_scope() -> None:
    modules = _source_modules()
    assert modules, "no source modules discovered — coverage scope would be empty"
    root = _source_root()
    omitted = _coverage_run().get("omit", [])
    for module in modules:
        absolute = root / module
        assert absolute.is_file(), f"discovered source module disappeared: {module}"
        relative = module.as_posix()
        for pattern in omitted:
            assert not fnmatch.fnmatch(relative, pattern), (
                f"source module {relative} falls outside the measured scope via omit {pattern!r}"
            )


def test_exactly_one_enforced_floor_at_least_74() -> None:
    coverage_cfg = _pyproject()["tool"]["coverage"]
    floors = [level for level in ("run", "report") if "fail_under" in coverage_cfg.get(level, {})]
    assert floors, "no enforced coverage floor configured"
    assert floors == ["report"], f"expected exactly one enforced floor, found in {floors!r}"
    floor = _coverage_report()["fail_under"]
    assert isinstance(floor, int), f"fail_under must be an int, got {floor!r}"
    assert floor >= MIN_FLOOR, f"coverage floor {floor} is below the enforced minimum {MIN_FLOOR}"


def test_omissions_match_justified_list() -> None:
    assert _coverage_run().get("omit", []) == EXPECTED_OMIT, (
        "coverage omissions must match the justified existing list "
        f"{EXPECTED_OMIT!r}; changing it needs a justification in pyproject.toml"
    )


@pytest.mark.parametrize(
    "narrowed_target",
    ["analysis", "optimizer", "src/alpha_engine_backtester", "./optimizer"],
)
def test_narrowed_cov_target_would_fail_guard(narrowed_target: str) -> None:
    """A submodule-scoped CI invocation must be rejected by the scope guard."""
    synthetic = f"pytest tests/ -v --cov={narrowed_target}"
    with pytest.raises(AssertionError):
        _assert_whole_tree_cov(synthetic)

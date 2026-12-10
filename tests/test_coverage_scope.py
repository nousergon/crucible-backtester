"""Guard the coverage measurement scope.

CI must measure the whole repository source tree (``--cov=.``), there must be
exactly one enforced coverage floor (``[tool.coverage.report] fail_under`` in
pyproject.toml, at least ``MIN_FLOOR``), and the omit list must be exactly the
justified one. Narrowing ``--cov`` to a submodule, or omitting a source
module, makes these tests fail.
"""

from __future__ import annotations

import fnmatch
import re
import subprocess
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MIN_FLOOR = 74

# The justified omit list (see comments in pyproject.toml): tests are not
# source under measurement, venvs are third-party code, and the two sibling
# checkouts are other repos' code measured by other repos' suites.
EXPECTED_OMIT = {
    "tests/*",
    ".venv/*",
    "venv/*",
    ".executor-src/*",
    ".sf-defs/*",
}


def _pyproject() -> dict:
    return tomllib.loads((REPO / "pyproject.toml").read_text())


def _ci_pytest_lines() -> list[str]:
    text = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    lines = [
        ln.strip()
        for ln in text.splitlines()
        if "pytest" in ln and "--cov" in ln and not ln.strip().startswith("#")
    ]
    return lines


def test_ci_measures_entire_tree():
    lines = _ci_pytest_lines()
    assert lines, "no pytest --cov invocation found in .github/workflows/ci.yml"
    for ln in lines:
        targets = re.findall(r"--cov(?:=|\s+)(\S+)", ln)
        assert "." in targets, f"CI --cov must target '.', got {targets} in: {ln}"
        assert all(t == "." or t.startswith("-") for t in targets), (
            f"CI --cov narrowed to a submodule: {targets} in: {ln}"
        )


def test_coverage_source_is_whole_tree():
    run = _pyproject()["tool"]["coverage"]["run"]
    assert run["source"] == ["."]


def test_exactly_one_enforced_floor():
    cfg = _pyproject()["tool"]["coverage"]["report"]
    floor = cfg["fail_under"]
    assert floor >= MIN_FLOOR

    # No second floor anywhere: CLI flag in CI or other coverage config files.
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    for ln in ci.splitlines():
        if ln.strip().startswith("#"):
            continue
        assert "--cov-fail-under" not in ln, f"duplicate floor in CI: {ln}"
    for name in (".coveragerc", "setup.cfg", "tox.ini", "pytest.ini"):
        p = REPO / name
        if p.exists():
            assert not re.search(r"fail[_-]under", p.read_text()), (
                f"duplicate coverage floor in {name}"
            )


def test_omit_matches_justified_list():
    omit = _pyproject()["tool"]["coverage"]["run"]["omit"]
    assert set(omit) == EXPECTED_OMIT
    assert len(omit) == len(set(omit))


def test_no_source_module_outside_measured_scope():
    tracked = subprocess.run(
        ["git", "ls-files", "*.py"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert tracked, "git ls-files returned no python files"
    omit = _pyproject()["tool"]["coverage"]["run"]["omit"]
    # Tests are intentionally omitted; any other omitted tracked file is a gap.
    unmeasured = [
        f
        for f in tracked
        if not f.startswith("tests/")
        and any(fnmatch.fnmatch(f, pat) for pat in omit)
    ]
    assert not unmeasured, f"source modules outside coverage scope: {unmeasured}"

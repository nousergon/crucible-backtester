# provider-linkage-guard: asserts-absence -- this test lists provider credentials that must never be read.
"""Regression: no module in this repo reads a secret via ``os.environ.get``.

After the 2026-05-12 ``.env`` → SSM migration (PR 5 of the arc), every
secret-bearing call site routes through ``alpha_engine_lib.secrets.get_secret()``.
This test re-greps the codebase on every CI run so a future commit can't
silently re-introduce an ``os.environ.get("GMAIL_APP_PASSWORD")`` style read.

Non-secret env vars (``LANGCHAIN_PROJECT``, ``EMAIL_SENDER``, ``S3_BUCKET``,
``USE_REAL_ARCTICDB``, etc.) are allowed for now — they migrate to
alpha-engine-config YAML in PR 8 of the arc.
"""

from __future__ import annotations

import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent

_PINNED_SECRETS = frozenset(
    [
        "ANTHROPIC_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_API_KEY",
        "VOYAGE_API_KEY",
        "POLYGON_API_KEY",
        "FMP_API_KEY",
        "FINNHUB_API_KEY",
        "FRED_API_KEY",
        "GMAIL_APP_PASSWORD",
        "GITHUB_TOKEN",
        "RAG_DATABASE_URL",
        "EDGAR_IDENTITY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "EMAIL_SENDER",
        "EMAIL_RECIPIENTS",
    ]
)

_ENV_READ_RE = re.compile(
    r'os\.(?:environ\.get|getenv)\(\s*["\']([A-Z_][A-Z0-9_]*)["\']'
)


def _iter_python_files():
    for path in _REPO_ROOT.rglob("*.py"):
        parts = set(path.parts)
        if parts & {".venv", "build", "tests", "node_modules", "package"}:
            continue
        yield path


def test_no_secret_environ_reads():
    violations: list[tuple[Path, int, str]] = []
    for path in _iter_python_files():
        text = path.read_text()
        for lineno, line in enumerate(text.splitlines(), start=1):
            for match in _ENV_READ_RE.finditer(line):
                name = match.group(1)
                if name in _PINNED_SECRETS:
                    violations.append((path.relative_to(_REPO_ROOT), lineno, name))
    assert not violations, (
        "Found os.environ.get reads of pinned secrets — use "
        "`from alpha_engine_lib.secrets import get_secret` instead:\n"
        + "\n".join(f"  {p}:{ln}  {name}" for p, ln, name in violations)
    )


# Active (non-comment) shell statements that would re-introduce the deprecated
# .env plumbing into the spot launcher. #890 removed .env staging/fetch/source;
# this guard fails CI if any of them come back. Matches code lines only —
# comment lines (leading ``#``) are skipped so the historical rationale that
# still references ``.env`` stays documented without tripping the test.
_DOTENV_PLUMBING_RE = re.compile(
    r"(?:"
    r"cp\s+\S*backtester\.env"               # stage to / fetch from S3
    r"|source\s+\S*\.env\b"                   # source the .env on the spot
    r"|ENV_FILE="                             # resolve the launcher-side .env path
    r"|\]\s*&&\s*source\s+\S*\.env\b"         # `[ -f .env ] && source .env` fragment
    r")"
)


def test_spot_backtest_has_no_dotenv_plumbing():
    """#890: spot_backtest.sh must not stage, fetch, or source a .env file."""
    script = _REPO_ROOT / "infrastructure" / "spot_backtest.sh"
    assert script.exists(), f"spot_backtest.sh not found at {script}"
    offenders = [
        (lineno, line)
        for lineno, line in enumerate(script.read_text().splitlines(), start=1)
        if not line.lstrip().startswith("#") and _DOTENV_PLUMBING_RE.search(line)
    ]
    assert not offenders, (
        "spot_backtest.sh must not re-introduce .env plumbing after #890 "
        "(non-secret config → config.yaml, secrets → SSM get_secret()). "
        "Offending line(s):\n"
        + "\n".join(f"  {ln}: {line.strip()}" for ln, line in offenders)
    )

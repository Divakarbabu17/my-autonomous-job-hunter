"""Test isolation: every test session uses a throwaway data directory and database.

``app.core.config.settings`` and the SQLAlchemy engine are created at import time from
environment variables, so these must be set before any ``app`` module is imported. pytest
loads this file before collecting test modules. Environment variables take precedence over
``.env``, so a developer's real database (``./data``) is never touched by the suite.
"""

import os
import shutil
import tempfile
from pathlib import Path

_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix="job_hunter_tests_"))

os.environ["DATA_DIR"] = str(_TEST_DATA_DIR)
os.environ["DATABASE_URL"] = ""
# Tests that exercise Ollama failures should not sleep between connection retries.
os.environ["OLLAMA_RETRY_BACKOFF_SECONDS"] = "0"


def pytest_sessionfinish(session, exitstatus) -> None:
    from app.database.database import engine

    engine.dispose()
    shutil.rmtree(_TEST_DATA_DIR, ignore_errors=True)


def pytest_report_header(config) -> str:
    return f"isolated test data dir: {_TEST_DATA_DIR}"

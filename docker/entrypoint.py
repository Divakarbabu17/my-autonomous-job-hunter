"""Container entrypoint: seed the database volume once, then exec the service command.

On first start the named volume is empty. If the host's existing database is mounted at
``SEED_DATABASE_PATH`` (read-only), it is copied into the volume with SQLite's online
backup API, which produces a consistent copy even if the native app has the file open.
Once the volume holds a database, the seed is never applied again, so container data is
never overwritten. Written in Python rather than shell to avoid CRLF problems on Windows.
"""

import os
import sqlite3
import sys
from pathlib import Path


def seed_database() -> None:
    data_dir = Path(os.environ.get("DATA_DIR", "/app/data"))
    target = data_dir / "database" / "job_hunter.db"
    seed = Path(os.environ.get("SEED_DATABASE_PATH", "/seed/job_hunter.db"))
    enabled = os.environ.get("SEED_DATABASE", "true").lower() in {"1", "true", "yes"}

    target.parent.mkdir(parents=True, exist_ok=True)
    (data_dir / "logs").mkdir(parents=True, exist_ok=True)

    if target.exists():
        print(f"[entrypoint] Using existing database volume: {target}", flush=True)
        return
    if not enabled or not seed.is_file():
        reason = "seeding disabled" if not enabled else f"no seed database at {seed}"
        print(f"[entrypoint] Starting with a new empty database ({reason})", flush=True)
        return

    temporary = target.with_suffix(".seeding")
    source = sqlite3.connect(f"file:{seed}?mode=ro", uri=True)
    destination = sqlite3.connect(temporary)
    try:
        source.backup(destination)
    finally:
        destination.close()
        source.close()
    temporary.replace(target)  # atomic: a half-copied file is never seen as "existing"
    print(f"[entrypoint] Seeded database volume from {seed}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: entrypoint.py <command> [args...]")
    seed_database()
    os.execvp(sys.argv[1], sys.argv[1:])

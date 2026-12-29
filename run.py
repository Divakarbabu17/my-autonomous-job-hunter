import argparse
import subprocess
import sys

from app.core.config import settings
from app.core.logging import logger
from app.database.database import init_db


def run_api() -> None:
    import uvicorn

    init_db()
    logger.info("Starting API at http://%s:%s", settings.host, settings.api_port)
    uvicorn.run(
        "app.api.main:app",
        host=settings.host,
        port=settings.api_port,
        reload=False,
    )


def run_dashboard() -> None:
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app/dashboard/main.py",
        "--server.address",
        settings.host,
        "--server.port",
        str(settings.dashboard_port),
        "--server.headless",
        "true",
    ]
    logger.info("Starting dashboard at http://%s:%s", settings.host, settings.dashboard_port)
    subprocess.run(command, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous Job Hunter")
    parser.add_argument("component", choices=["api", "dashboard"], nargs="?", default="dashboard")
    args = parser.parse_args()

    if args.component == "api":
        run_api()
    else:
        run_dashboard()


if __name__ == "__main__":
    main()

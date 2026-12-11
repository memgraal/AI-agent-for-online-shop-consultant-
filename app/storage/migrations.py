"""Run Alembic migrations for the assistant runtime database."""

import asyncio
from pathlib import Path
import sys

import migrations

from alembic import command
from alembic.config import Config


def _upgrade_sync(database_url: str) -> None:
    config: Config = Config()
    config.set_main_option("script_location", str(Path(migrations.__file__).resolve().parent).replace("%", "%%"))
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    command.upgrade(config, "head")


async def upgrade_database(database_url: str) -> None:
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "app.storage.migrations",
        stdin=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        await process.communicate(database_url.encode())
    except asyncio.CancelledError:
        if process.returncode is None:
            process.kill()
            await process.wait()
        raise
    if process.returncode:
        raise RuntimeError(f"Alembic exited with status {process.returncode}")


if __name__ == "__main__":
    _upgrade_sync(sys.stdin.read())

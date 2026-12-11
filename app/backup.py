"""Create a private, complete snapshot of the configured AI runtime databases."""

import argparse
from datetime import UTC, datetime
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from sqlalchemy.engine import make_url

from app.config import settings


_CONNECTION_OPTIONS = {
    "sslmode": "PGSSLMODE",
    "sslrootcert": "PGSSLROOTCERT",
    "sslcert": "PGSSLCERT",
    "sslkey": "PGSSLKEY",
}


def _dump_database(dsn: str, archive: Path) -> None:
    url = make_url(dsn)
    if url.drivername != "postgresql+asyncpg" or not all(
        (url.host, url.database, url.username)
    ):
        raise ValueError(
            "AI runtime backup requires a PostgreSQL host, database and user."
        )
    if any(key not in _CONNECTION_OPTIONS for key in url.query):
        raise ValueError("Unsupported PostgreSQL option for AI runtime backup.")
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("PG")
    }
    environment.update(
        PGHOST=url.host or "",
        PGPORT=str(url.port or 5432),
        PGDATABASE=url.database or "",
        PGUSER=url.username or "",
        PGCONNECT_TIMEOUT="10",
    )
    for key, value in url.query.items():
        if not isinstance(value, str):
            raise ValueError("Repeated PostgreSQL option for AI runtime backup.")
        environment[_CONNECTION_OPTIONS[key]] = value
    with TemporaryDirectory() as secrets:
        password_file = Path(secrets) / "pgpass"
        password_file.touch(mode=0o600)
        values = (
            environment["PGHOST"],
            environment["PGPORT"],
            environment["PGDATABASE"],
            environment["PGUSER"],
            url.password or "",
        )
        if any("\n" in value or "\r" in value for value in values):
            raise ValueError("PostgreSQL backup connection contains a line break.")
        password_file.write_text(
            ":".join(
                value.replace("\\", "\\\\").replace(":", "\\:") for value in values
            )
            + "\n",
            encoding="utf-8",
        )
        environment["PGPASSFILE"] = str(password_file)
        subprocess.run(
            ["pg_dump", "--no-password", "--format=custom", "--file", str(archive)],
            env=environment,
            check=True,
            timeout=600,
        )


def backup(destination: Path, *, include_logs: bool = False) -> Path:
    databases = {
        shop.id: shop.agent_database_url.get_secret_value() for shop in settings.shops
    }
    if not databases and settings.database_url:
        databases = {"agent": settings.database_url}
    if not databases:
        raise ValueError("No AI runtime PostgreSQL databases configured.")
    destination = destination.resolve()
    destination.mkdir(parents=True, mode=0o700, exist_ok=True)
    if destination.stat().st_mode & 0o077:
        raise ValueError("Backup destination must be private (mode 0700).")
    started = datetime.now(UTC)
    with TemporaryDirectory(prefix=".ai-backup-", dir=destination) as staging:
        output = Path(staging) / "snapshot"
        output.mkdir(mode=0o700)
        for shop_id, dsn in databases.items():
            _dump_database(dsn, output / f"{shop_id}.dump")
        if include_logs and settings.log_file:
            log = Path(settings.log_file).expanduser()
            log_directory = output / "logs"
            log_directory.mkdir(mode=0o700)
            for candidate in [
                log,
                *(
                    log.with_name(f"{log.name}.{index}")
                    for index in range(1, settings.log_backup_count + 1)
                ),
            ]:
                if candidate.is_file():
                    shutil.copyfile(candidate, log_directory / candidate.name)
        hashes: dict[str, str] = {}
        for path in output.rglob("*"):
            if path.is_file():
                with path.open("rb") as stream:
                    hashes[path.relative_to(output).as_posix()] = file_digest(
                        stream, "sha256"
                    ).hexdigest()
        (output / "manifest.json").write_text(
            json.dumps(
                {
                    "started_at": started.isoformat(),
                    "finished_at": datetime.now(UTC).isoformat(),
                    "sha256": hashes,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return output.rename(destination / started.strftime("%Y%m%dT%H%M%S%fZ"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--include-logs", action="store_true")
    args = parser.parse_args()
    print(backup(args.destination, include_logs=args.include_logs))


if __name__ == "__main__":
    main()

"""Runtime settings: openEO connection and credentials, read from the environment.

Two ways to log in to openEO (Copernicus Data Space Ecosystem by default):

* Interactive (default): on the first run openEO prints a link for a one-time device login.
  The refresh token is cached, so later runs log in silently.
* Client credentials (servers, CI): set ``OPENEO_CLIENT_ID`` and ``OPENEO_CLIENT_SECRET``, or
  point ``OPENEO_CREDENTIALS_FILE`` (or ``--credentials``) at a file with the lines
  ``client id: ...`` and ``client secret: ...``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_BACKEND = "openeo.dataspace.copernicus.eu"
_CREDENTIAL_LINE = re.compile(r"\s*([A-Za-z_ ]+?)\s*[:=]\s*(\S+)\s*$")


@dataclass
class OpenEOSettings:
    """How to reach and authenticate with the openEO back-end."""

    backend_url: str = DEFAULT_BACKEND
    provider_id: str | None = None
    client_id: str | None = None
    client_secret: str | None = None
    credentials_file: Path | None = None

    @property
    def uses_client_credentials(self) -> bool:
        """True when a client id and secret are configured (no interactive login)."""
        return bool(self.client_id and self.client_secret)

    @property
    def auth_description(self) -> str:
        """One line describing the login method, for logs and the web UI."""
        if not self.uses_client_credentials:
            return "interactive OIDC login (token cached after the first login)"
        source = self.credentials_file or "environment variables"
        return f"client credentials ({source})"

    @classmethod
    def from_environment(cls, credentials_file: Path | None = None) -> OpenEOSettings:
        """Settings from ``OPENEO_*`` environment variables and an optional credentials file.

        Args:
            credentials_file: File with ``client id`` / ``client secret`` lines. Takes
                precedence over ``OPENEO_CREDENTIALS_FILE``.
        """
        settings = cls(
            backend_url=os.getenv("OPENEO_BACKEND_URL", DEFAULT_BACKEND),
            provider_id=os.getenv("OPENEO_PROVIDER_ID") or None,
            client_id=os.getenv("OPENEO_CLIENT_ID") or None,
            client_secret=os.getenv("OPENEO_CLIENT_SECRET") or None,
        )
        file_from_env = os.getenv("OPENEO_CREDENTIALS_FILE")
        path = credentials_file or (Path(file_from_env) if file_from_env else None)
        if path is not None:
            settings.client_id, settings.client_secret = read_credentials_file(path)
            settings.credentials_file = path
        return settings


@dataclass
class Settings:
    """Everything a run needs besides the analysis request itself."""

    openeo: OpenEOSettings = field(default_factory=OpenEOSettings)
    output_dir: Path = Path("outputs")


def read_credentials_file(path: Path) -> tuple[str, str]:
    """Read ``(client_id, client_secret)`` from a key/value text file.

    Accepted line formats: ``client id: abc``, ``client_secret = xyz``,
    ``OPENEO_CLIENT_ID=abc``. Keys are case-insensitive.

    Raises:
        ValueError: If either value is missing.
    """
    values = {}
    for line in Path(path).expanduser().read_text().splitlines():
        match = _CREDENTIAL_LINE.match(line)
        if match:
            key = match.group(1).lower().replace("_", " ").removeprefix("openeo ")
            values[key] = match.group(2)
    client_id, client_secret = values.get("client id"), values.get("client secret")
    if not (client_id and client_secret):
        raise ValueError(f"No 'client id' and 'client secret' lines found in {path}")
    return client_id, client_secret

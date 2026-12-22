"""Runtime configuration (env vars + optional YAML file)."""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

# All Sentinel-2 L2A spectral bands + scene classification layer (for cloud masking).
S2_BANDS = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", "B11", "B12",
]
S2_SCL = "SCL"


class OpenEOConfig(BaseModel):
    backend_url: str = "openeo.dataspace.copernicus.eu"
    collection: str = "SENTINEL2_L2A"
    # Auth: "oidc" (interactive device flow, token cached) or "client_credentials" (CI/servers)
    auth_method: str = "oidc"
    client_id: str | None = None
    client_secret: str | None = None
    # Optional file with "client id: ..." / "client secret: ..." lines (or KEY=VALUE).
    credentials_file: Path | None = None
    provider_id: str | None = None
    max_cloud_cover: float = 30.0
    # Mask snow (SCL 11) like clouds. Turn off for winter analysis: vehicles show up well on snow.
    mask_snow: bool = True
    # "sync" downloads directly (small AOIs), "batch" runs a batch job (large AOIs / long ranges)
    mode: str = "sync"


    def apply_credentials_file(self, path: Path) -> None:
        """Fill client_id / client_secret from a simple key/value text file."""
        vals: dict[str, str] = {}
        for line in Path(path).expanduser().read_text().splitlines():
            m = re.match(r"\s*([A-Za-z_ ]+?)\s*[:=]\s*(\S+)\s*$", line)
            if m:
                vals[m.group(1).lower().replace("_", " ").replace("openeo ", "")] = m.group(2)
        self.client_id = vals.get("client id", self.client_id)
        self.client_secret = vals.get("client secret", self.client_secret)
        if not (self.client_id and self.client_secret):
            raise ValueError(f"No 'client id' / 'client secret' found in {path}")
        self.credentials_file = Path(path)


class ModelConfig(BaseModel):
    # "baseline" (spectral indices, no training), "tessera", or "custom"
    name: str = "baseline"
    weights: Path | None = None
    device: str = "cpu"
    params: dict = Field(default_factory=dict)


class Settings(BaseModel):
    openeo: OpenEOConfig = Field(default_factory=OpenEOConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    bands: list[str] = Field(default_factory=lambda: list(S2_BANDS))
    output_dir: Path = Path("outputs")
    # "auto" (model decides), "split" (start vs end of window), or
    # "year_over_year" (window vs. same window one year earlier; removes seasonal effects)
    comparison: str = "auto"

    @classmethod
    def load(cls, path: Path | None = None) -> Settings:
        data: dict = {}
        if path:
            data = yaml.safe_load(Path(path).read_text()) or {}
        s = cls.model_validate(data)
        # Env vars override file (keeps secrets out of YAML).
        o = s.openeo
        o.backend_url = os.getenv("OPENEO_BACKEND_URL", o.backend_url)
        o.client_id = os.getenv("OPENEO_CLIENT_ID", o.client_id)
        o.client_secret = os.getenv("OPENEO_CLIENT_SECRET", o.client_secret)
        o.provider_id = os.getenv("OPENEO_PROVIDER_ID", o.provider_id)
        cred = os.getenv("OPENEO_CREDENTIALS_FILE") or o.credentials_file
        if cred:
            o.apply_credentials_file(Path(cred))
        if o.client_id and o.client_secret and not os.getenv("OPENEO_AUTH_METHOD"):
            o.auth_method = "client_credentials"
        o.auth_method = os.getenv("OPENEO_AUTH_METHOD", o.auth_method)
        return s

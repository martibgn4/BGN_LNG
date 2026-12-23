"""Spark Commodities: NWE basis curve and Spark30 Atlantic FFA curve histories.

Self-contained, same auth scheme as ``NWEBasisModel/src/nwebasis/data/spark_api.py``
and ``Utils/utils_spark.get_access_token``: the Authorization header is the bare
base64 of ``clientId:clientSecret`` (no ``Basic`` prefix), and the credentials
file is the desk's shared one, so keys rotate in one place.
"""

from __future__ import annotations

import json
import urllib.request
from base64 import b64encode
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin

import pandas as pd

from varengine.config import get

_TOKEN_URI = "/oauth/token/"
_JSON = "application/json"
_CREDENTIAL_HEADERS = ("clientId,clientSecret", "client_id,client_secret")


class SparkError(RuntimeError):
    pass


def _credentials(path: Path) -> tuple[str, str]:
    if not path.is_file():
        raise SparkError(f"Spark credentials not found at {path}")
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if lines[0].replace(" ", "") not in _CREDENTIAL_HEADERS:
        raise SparkError(f"{path} does not look like a Spark credentials file")
    client_id, client_secret = lines[1].split(",")
    return client_id, client_secret


def access_token(spark_cfg: dict) -> str:
    client_id, client_secret = _credentials(Path(get(spark_cfg, "credentials_path")))
    headers = {"Authorization": b64encode(f"{client_id}:{client_secret}".encode()).decode(),
               "Accept": _JSON, "Content-Type": _JSON}
    body = json.dumps({"grantType": "clientCredentials", "scopes": "read:access,read:prices"}).encode()
    request = urllib.request.Request(urljoin(get(spark_cfg, "api_base_url"), _TOKEN_URI),
                                     data=body, headers=headers)
    try:
        return json.loads(urllib.request.urlopen(request).read())["accessToken"]
    except HTTPError as exc:
        raise SparkError(f"Spark auth failed: HTTP {exc.code}") from exc


def _get(spark_cfg: dict, uri: str, token: str) -> dict:
    request = urllib.request.Request(urljoin(get(spark_cfg, "api_base_url"), uri),
                                     headers={"Authorization": f"Bearer {token}", "accept": _JSON})
    try:
        return json.loads(urllib.request.urlopen(request).read())
    except HTTPError as exc:
        raise SparkError(f"Spark GET {uri} failed: HTTP {exc.code}") from exc


def fetch_curve_history(curve_cfg: dict, spark_cfg: dict, token: str) -> pd.DataFrame:
    """Long frame [date, delivery_month, price], one row per release and delivery month."""
    contract = get(curve_cfg, "contract")
    price_key = get(curve_cfg, "price_key")
    query = f"?limit={get(spark_cfg, 'release_limit')}"
    if "vessel_type" in curve_cfg:
        query += f"&vessel-type={curve_cfg['vessel_type']}"
    releases = _get(spark_cfg, f"/v1.0/contracts/{contract}/price-releases/{query}", token)["data"]
    if not releases:
        raise SparkError(f"Spark contract {contract!r} returned no releases")
    rows = []
    for release in releases:
        for block in release["data"]:
            for point in block["dataPoints"]:
                if point["deliveryPeriod"].get("type") != "month":
                    continue
                derived = (point.get("derivedPrices") or {}).get(price_key) or {}
                if derived.get("spark") is None:
                    continue
                rows.append({"date": release["releaseDate"],
                             "delivery_month": point["deliveryPeriod"]["startAt"][:7],
                             "price": float(derived["spark"])})
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise SparkError(f"Spark contract {contract!r}: no {price_key} prices in any release")
    frame["date"] = pd.to_datetime(frame["date"]).dt.tz_localize(None).dt.normalize()
    return (frame.drop_duplicates(["date", "delivery_month"], keep="first")
            .sort_values(["date", "delivery_month"]).reset_index(drop=True))

"""Download an original Sentinel-2 Level-2A SAFE from Copernicus Data Space."""
from getpass import getpass
from pathlib import Path, PurePosixPath
import re
import tempfile
from urllib.parse import urljoin, urlparse
from uuid import UUID
from zipfile import ZipFile

import requests

HOST = "dataspace.copernicus.eu"
CATALOGUE = f"https://catalogue.{HOST}/odata/v1/Products"
TOKEN = f"https://identity.{HOST}/auth/realms/CDSE/protocol/openid-connect/token"


def download_msi_l2a(product, data):
    """Download and extract an exact SAFE, or return the verified local copy."""
    product = str(product)
    if not re.fullmatch(r"S2[A-Z]_MSIL2A_[A-Za-z0-9_]+\.SAFE", product):
        raise ValueError("Use a complete Sentinel-2 MSI Level-2A product name ending in .SAFE.")
    data = Path(data)
    safe = data / product
    if (safe / "MTD_MSIL2A.xml").is_file():
        return safe
    if safe.exists():
        raise FileExistsError(f"Incomplete SAFE already exists: {safe}")
    data.mkdir(parents=True, exist_ok=True)
    r = requests.get(CATALOGUE, params={"$filter": f"Name eq '{product}'", "$select": "Id,Name,Online"}, timeout=60)
    r.raise_for_status()
    matches = r.json()["value"]
    if len(matches) != 1 or matches[0]["Name"] != product:
        raise ValueError(f"Expected one exact Copernicus match for {product}; found {len(matches)}.")
    if matches[0].get("Online") is False:
        raise RuntimeError("This product is not online in Copernicus Data Space.")
    product_id = UUID(matches[0]["Id"])
    auth = requests.post(TOKEN, data={
        "client_id": "cdse-public", "grant_type": "password",
        "username": input("Copernicus account email: "), "password": getpass("Copernicus password: "),
    }, timeout=60, allow_redirects=False)
    if auth.status_code != 200:
        raise RuntimeError(f"Copernicus sign-in failed (HTTP {auth.status_code}).")
    headers = {"Authorization": "Bearer " + auth.json()["access_token"]}
    url = f"https://download.{HOST}/odata/v1/Products({product_id})/$value"
    with tempfile.TemporaryDirectory(dir=data, prefix=".sentinel2-") as tmp:
        tmp = Path(tmp)
        zip_path = tmp / "product.zip"
        for _ in range(8):
            host = urlparse(url)
            if host.scheme != "https" or not host.hostname:
                raise RuntimeError("Copernicus returned an invalid download redirect.")
            allowed = host.hostname == HOST or host.hostname.endswith("." + HOST)
            with requests.get(url, headers=headers if allowed else {}, stream=True, allow_redirects=False, timeout=(30, 180)) as stream:
                if stream.is_redirect:
                    url = urljoin(url, stream.headers["Location"])
                    continue
                stream.raise_for_status()
                with zip_path.open("wb") as out:
                    for chunk in stream.iter_content(chunk_size=1024 * 1024):
                        out.write(chunk)
                break
        else:
            raise RuntimeError("Copernicus download redirected too many times.")
        with ZipFile(zip_path) as archive:
            for name in archive.namelist():
                item = PurePosixPath(name)
                if ("\\" in name or ":" in name or item.is_absolute() or ".." in item.parts
                    or not item.parts or item.parts[0] != product):
                    raise ValueError(f"Unexpected path in the Copernicus ZIP: {name}")
            archive.extractall(tmp)
        extracted = tmp / product
        if not (extracted / "MTD_MSIL2A.xml").is_file():
            raise ValueError("The download is missing Sentinel-2 Level-2A metadata.")
        if safe.exists():
            raise FileExistsError(safe)
        extracted.rename(safe)
    return safe

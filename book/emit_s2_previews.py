"""Display one EMIT and Sentinel-2 RGB preview per catalog match."""

from functools import lru_cache
from io import BytesIO

import matplotlib.pyplot as plt
import requests
from PIL import Image


def show_pair_previews(pairs, bbox):
    """Render exact catalog thumbnails, without downloading full scenes."""

    @lru_cache(maxsize=80)
    def preview_url(sensor, product):
        if sensor == "EMIT":
            url = "https://cmr.earthdata.nasa.gov/search/granules.json"
            response = requests.get(url, params={"concept_id": product}, timeout=30)
            response.raise_for_status()
            links = response.json()["feed"]["entry"][0]["links"]
            return next(link["href"] for link in links if link["href"].endswith(".png"))
        date = product.split("_")[2][:8]
        date = f"{date[:4]}-{date[4:6]}-{date[6:]}"
        url = "https://earth-search.aws.element84.com/v1/search"
        response = requests.get(url, params={"collections": "sentinel-2-l2a",
            "bbox": ",".join(map(str, bbox)), "datetime": f"{date}T00:00:00Z/{date}T23:59:59Z",
            "limit": 100}, timeout=30)
        response.raise_for_status()
        return next(item["assets"]["thumbnail"]["href"] for item in response.json()["features"]
                    if item["properties"].get("s2:product_uri") == product)

    @lru_cache(maxsize=80)
    def preview_image(sensor, product):
        response = requests.get(preview_url(sensor, product), timeout=45)
        response.raise_for_status()
        with Image.open(BytesIO(response.content)) as image:
            return image.convert("RGB")

    if pairs:
        fig, axes = plt.subplots(len(pairs), 2, figsize=(10, 3.7 * len(pairs)), squeeze=False)
        for i, (pair_row, row_axes) in enumerate(zip(pairs, axes)):
            for j, (ax, sensor, key) in enumerate(zip(row_axes, ("EMIT", "Sentinel-2"),
                                                      ("emit_id", "s2_product"))):
                try:
                    ax.imshow(preview_image(sensor, pair_row[key]))
                except (requests.RequestException, KeyError, IndexError, StopIteration, OSError):
                    ax.text(.5, .5, "Exact public preview unavailable", ha="center", va="center")
                date = pair_row["emit_datetime" if j == 0 else "s2_datetime"][:10]
                ax.set_title(f"Pair {i} | {sensor} | {date} | gap {pair_row['time_gap_hours']:.1f} h")
                ax.axis("off")
        fig.tight_layout()
        plt.show()
    else:
        print("No matching pairs to preview.")

"""Draw 21 Western European cropland sites to add to the four original Italian sites.

Points are drawn uniformly (area-weighted) from rectangles chosen to lie inside a
single country, so no reverse geocoding is needed. A point is kept only if both
Open-Meteo products used by the soil case return soil moisture there (i.e. it is
on land), it is at least MIN_KM from every site already selected, and it lies on
an agricultural field: ESA WorldCover 2021 (10 m) class 40 (cropland) at the point
and at least MIN_CROPLAND of a ~1 km x 1 km square around it is cropland.

From the repository root (standard library only; needs internet access):
    python -m experiments.select_soil_sites

Writes experiments/soil_sites25.json ({key: [name, latitude, longitude]}, the input
of soil_moisture.py --sites-file) and experiments/soil_sites25_info.json (country,
origin and WorldCover class and cropland share of every site).
"""
import json
import math
import random
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

SEED = 2026
N_NEW = 21
MIN_KM = 75.0
MIN_CROPLAND = 0.5
OUT = Path(__file__).with_name("soil_sites25.json")

PAPER = {
    "A": ("42dot9415_11dot985", 42.9415, 11.985),
    "B": ("44dot7153_7dot7105", 44.7153, 7.7105),
    "C": ("45dot2835_8dot287", 45.2835, 8.287),
    "D": ("46dot245002_11dot164803", 46.245002, 11.164803),
}

# (country, lat_min, lat_max, lon_min, lon_max): each box lies inside one country.
BOXES = [
    ("PT", 37.2, 41.8, -8.8, -7.4),
    ("ES", 37.0, 42.3, -6.0, 0.0),
    ("ES", 42.3, 43.4, -8.9, -2.0),
    ("ES", 40.6, 42.3, 0.5, 3.0),
    ("ES", 36.3, 37.0, -6.0, -2.0),
    ("FR", 43.6, 49.3, -1.0, 6.0),
    ("FR", 47.3, 48.6, -4.5, -1.0),
    ("FR", 43.3, 44.0, 3.0, 7.0),
    ("GB", 50.8, 54.5, -3.0, 0.3),
    ("GB", 55.5, 57.5, -5.0, -2.5),
    ("IE", 51.8, 53.9, -9.8, -6.4),
    ("IT", 38.5, 45.2, 8.0, 16.5),
    ("IT", 45.2, 45.5, 8.0, 13.4),
    ("BE", 50.2, 51.2, 3.0, 5.8),
    ("NL", 51.6, 53.2, 4.5, 6.7),
    ("CH", 46.4, 47.4, 6.8, 9.4),
]
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"


def box_area(box):
    _, la0, la1, lo0, lo1 = box
    return (lo1 - lo0) * (math.sin(math.radians(la1)) - math.sin(math.radians(la0)))


def draw(rng):
    box = rng.choices(BOXES, weights=[box_area(b) for b in BOXES])[0]
    country, la0, la1, lo0, lo1 = box
    # Uniform on the sphere within the box.
    lat = math.degrees(math.asin(rng.uniform(math.sin(math.radians(la0)), math.sin(math.radians(la1)))))
    return country, round(lat, 4), round(rng.uniform(lo0, lo1), 4)


def km(a, b):
    (la1, lo1), (la2, lo2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    h = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(h))


from experiments import worldcover  # noqa: E402


def fetch_json(url, tries=6):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                return json.load(response)
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def has_soil(lat, lon):
    for model in ("era5_land", "ecmwf_ifs"):
        query = dict(latitude=lat, longitude=lon, start_date="2021-06-01", end_date="2021-06-01",
                     hourly="soil_moisture_0_to_7cm", models=model, timezone="UTC")
        values = fetch_json(ARCHIVE + "?" + urlencode(query))["hourly"]["soil_moisture_0_to_7cm"]
        if not values or any(v is None for v in values):
            return False
        time.sleep(0.5)
    return True


def main():
    rng = random.Random(SEED)
    sites = {k: list(v) for k, v in PAPER.items()}
    info = {k: dict(country="IT", origin="paper") for k in PAPER}
    for k, (_, lat, lon) in PAPER.items():
        centre, share = worldcover.cropland_share(lat, lon)
        info[k].update(worldcover_class=centre, cropland_share_1km=round(share, 3))
    keys = [chr(c) for c in range(ord("E"), ord("E") + N_NEW)]
    tried = 0
    for key in keys:
        while True:
            tried += 1
            country, lat, lon = draw(rng)
            if any(km((lat, lon), (s[1], s[2])) < MIN_KM for s in sites.values()):
                continue
            centre, share = worldcover.cropland_share(lat, lon)
            if centre != worldcover.CROPLAND or share < MIN_CROPLAND:
                print(f"  reject (not cropland: class {centre}, {share:.0%} cropland): {lat}, {lon}")
                continue
            if not has_soil(lat, lon):
                print(f"  reject (no land soil moisture): {lat}, {lon}")
                continue
            name = f"{lat}_{lon}".replace(".", "dot").replace("-", "m")
            sites[key] = [name, lat, lon]
            info[key] = dict(country=country, origin="random", worldcover_class=centre,
                             cropland_share_1km=round(share, 3))
            print(f"{key}: {country} {lat}, {lon} (cropland {share:.0%})")
            break
    OUT.write_text(json.dumps(sites, indent=2) + "\n", encoding="utf-8")
    OUT.with_name("soil_sites25_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{len(sites)} sites ({tried} draws) -> {OUT}")


if __name__ == "__main__":
    main()

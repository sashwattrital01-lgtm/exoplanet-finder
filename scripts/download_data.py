from __future__ import annotations

import argparse
import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

import lightkurve as lk

HOSTS = [
    "Kepler-10",
    "Kepler-22",
    "Kepler-1649",
]
CONTROLS = [
    "KIC 757450",
    "KIC 10264660",
    "KIC 6032981",
]


def download_catalog(hosts: list[str], raw_dir: Path) -> list[dict]:
    names = ",".join("'" + name.replace("'", "''") + "'" for name in hosts)
    query = (
        "select pl_name,hostname,pl_orbper,pl_trandep,pl_trandur,pl_tranmid "
        "from ps where hostname in (" + names + ")"
    )
    url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?" + urllib.parse.urlencode(
        {"query": query, "format": "csv"}
    )
    raw_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = raw_dir / "confirmed_hosts.csv"
    urllib.request.urlretrieve(url, catalog_path)
    with catalog_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return rows


def download_lightcurves(targets: list[str], raw_dir: Path) -> list[Path]:
    downloaded: list[Path] = []
    for target in targets:
        try:
            search = lk.search_lightcurve(target, mission="Kepler", author="Kepler")
            if len(search) == 0:
                print(f"SKIP no Kepler data: {target}")
                continue
            lc = search[:1].download(download_dir=str(raw_dir))
            lc = lc.remove_nans().normalize()
            lc = lc[(lc.flux > 0)].remove_outliers(sigma=5)
            lc = lc.flatten(window_length=401, return_trend=False)
            path = raw_dir / (target.replace(" ", "_").replace("-", "_") + ".npz")
            table = lc.to_pandas().reset_index()
            table = table.rename(columns={table.columns[0]: "time"})
            if "flux" not in table.columns:
                table = table.rename(columns={table.columns[1]: "flux"})
            table[["time", "flux"]].to_csv(path.with_suffix(".csv"), index=False)
            downloaded.append(path.with_suffix(".csv"))
            print(f"OK {target}: {len(lc)} cadences")
        except Exception as exc:
            print(f"SKIP {target}: {exc}")
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    catalog = download_catalog(HOSTS, args.raw_dir)
    (args.raw_dir / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    downloaded = download_lightcurves(HOSTS + CONTROLS, args.raw_dir)
    print(json.dumps({"catalog_rows": len(catalog), "lightcurves": len(downloaded)}, indent=2))


if __name__ == "__main__":
    main()

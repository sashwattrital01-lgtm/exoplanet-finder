"""Download the real Kepler target sample and one long-cadence quarter per star.

Catalog labels come from the NASA Exoplanet Archive:
- ``host``: a KOI with disposition CONFIRMED (a validated Kepler planet).
- ``false_positive``: a KOI with disposition FALSE POSITIVE (a transit-like
  signal that was vetted as not planetary).
- ``quiet``: a Kepler field star in the DR25 stellar table that has no KOI at
  all in the cumulative table (no selected planet association).

The three groups are chosen with identical brightness/period/depth windows where
applicable.  Light curves are downloaded from MAST through lightkurve, cleaned
(NaNs removed, median-normalised, 10-sigma outliers clipped, 401-cadence
Savitzky-Golay flattening) and written as compact CSV files under data/raw/lc/.
Raw FITS products stay in the gitignored data/raw/mast/ cache.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import lightkurve as lk
import pandas as pd

# Some astroquery/lightkurve helpers close Python's ``sys.stdout`` while they
# download.  Keep private handles to the original streams so progress logging
# never crashes the run after the real work is done.
_STDOUT = sys.__stdout__
_STDERR = sys.__stderr__


def log(message: str) -> None:
    stream = _STDERR
    if stream is None or stream.closed:
        stream = _STDOUT
    if stream is not None and not stream.closed:
        try:
            stream.write(message + "\n")
            stream.flush()
        except (ValueError, OSError):
            pass


TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
N_HOSTS = 24
N_FP = 12
N_QUIET = 12
TARGET_QUARTER = 6
N_QUIET_POOL = 60
PERIOD_RANGE = (1.0, 8.0)
DEPTH_PPM = (800.0, 30000.0)
FP_DEPTH_PPM = (3000.0, 30000.0)
KEPMAG_RANGE = (11.5, 14.5)
QUIET_KEPMAG = (13.2, 14.5)
QUIET_TEFF = (5200, 6200)
QUIET_LOGG = (4.1, 4.6)

QUERIES = {
    # Hosts: the 24 deepest unique confirmed KOIs in the window (detectable transits).
    "confirmed": (
        "select kepid,kepoi_name,kepler_name,koi_disposition,koi_period,koi_depth,"
        "koi_kepmag,koi_time0bk from cumulative where koi_disposition='CONFIRMED' "
        f"and koi_period between {PERIOD_RANGE[0]} and {PERIOD_RANGE[1]} "
        f"and koi_depth between {DEPTH_PPM[0]} and {DEPTH_PPM[1]} "
        f"and koi_kepmag between {KEPMAG_RANGE[0]} and {KEPMAG_RANGE[1]} "
        "order by koi_depth desc,kepid asc"
    ),
    # False positives: first 12 unique KOIs by kepid in a depth range comparable to
    # the host sample, avoiding a trivially separate "all FPs are the deepest" set.
    "false_positive": (
        "select kepid,kepoi_name,koi_disposition,koi_period,koi_depth,koi_kepmag,"
        "koi_time0bk from cumulative where koi_disposition='FALSE POSITIVE' "
        f"and koi_period between {PERIOD_RANGE[0]} and {PERIOD_RANGE[1]} "
        f"and koi_depth between {FP_DEPTH_PPM[0]} and {FP_DEPTH_PPM[1]} "
        f"and koi_kepmag between {KEPMAG_RANGE[0]} and {KEPMAG_RANGE[1]} "
        "order by kepid asc"
    ),
    # Quiet stars: brightness window matched to the host/FP range, not the brighter
    # 12.5-13.5 window, to reduce a brightness/noise shortcut for the CNN.
    "quiet": (
        "select top 400 kepid,kepmag,teff,logg from keplerstellar "
        f"where kepmag between {QUIET_KEPMAG[0]} and {QUIET_KEPMAG[1]} "
        f"and teff between {QUIET_TEFF[0]} and {QUIET_TEFF[1]} "
        f"and logg between {QUIET_LOGG[0]} and {QUIET_LOGG[1]} "
        "and kepid not in (select kepid from cumulative) order by kepid,teff,logg"
    ),
}


def tap(query: str) -> list[dict[str, str]]:
    url = TAP_URL + "?" + urllib.parse.urlencode({"query": query, "format": "csv"})
    request = urllib.request.Request(url, headers={"User-Agent": "exoplanet-finder/0.2"})
    with urllib.request.urlopen(request, timeout=180) as response:
        text = response.read().decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def _target_from_row(row: dict, group: str, rank: int) -> dict:
    if group == "host":
        base = {
            "label": 1,
            "disposition": "CONFIRMED",
            "koi_name": row["kepoi_name"],
            "kepler_name": row.get("kepler_name", "") or "",
            "period_days": float(row["koi_period"]),
            "depth_ppm": float(row["koi_depth"]),
            "kepmag": float(row["koi_kepmag"]),
            "teff": "",
            "logg": "",
        }
    elif group == "false_positive":
        base = {
            "label": 0,
            "disposition": "FALSE POSITIVE",
            "koi_name": row["kepoi_name"],
            "kepler_name": "",
            "period_days": float(row["koi_period"]),
            "depth_ppm": float(row["koi_depth"]),
            "kepmag": float(row["koi_kepmag"]),
            "teff": "",
            "logg": "",
        }
    else:
        base = {
            "label": 0,
            "disposition": "NO_KOI",
            "koi_name": "",
            "kepler_name": "",
            "period_days": "",
            "depth_ppm": "",
            "kepmag": float(row["kepmag"]),
            "teff": float(row["teff"]),
            "logg": float(row["logg"]),
        }
    kepid = int(row["kepid"])
    return {
        "kepid": kepid,
        "group": group,
        **base,
        "selection_rank": rank,
        "target": f"KIC {kepid}",
        "split": "",
    }


def select_targets() -> tuple[list[dict], list[dict], list[dict], dict]:
    """Return host targets, false-positive targets, the full quiet-star pool, and raw rows.

    The quiet pool is tried in order until ``N_QUIET`` stars yield a usable
    full-quarter long-cadence light curve.  Two of the first twelve quiet
    candidates (KIC 10000766 and KIC 10001276) only have short/partial Kepler
    products, so the overflow pool lets the downloader finish with exactly
    twelve quiet stars without hand-picking replacements.
    """
    raw = {name: tap(query) for name, query in QUERIES.items()}

    def unique_by_kepid(rows: list[dict]) -> list[dict]:
        seen: dict[int, dict] = {}
        for row in rows:
            kepid = int(row["kepid"])
            if kepid not in seen:
                seen[kepid] = row
        return list(seen.values())

    # Host rows arrive sorted by depth descending, so the first row per KIC is
    # the deepest KOI for that star.  FP and quiet rows arrive sorted by kepid,
    # so deduping keeps the first catalog entry for each star deterministically.
    hosts = unique_by_kepid(raw["confirmed"])
    fps = unique_by_kepid(raw["false_positive"])
    quiet = unique_by_kepid(raw["quiet"])

    host_kepids = {int(r["kepid"]) for r in hosts}
    fps = [r for r in fps if int(r["kepid"]) not in host_kepids]
    if len(hosts) < N_HOSTS or len(fps) < N_FP or len(quiet) < N_QUIET:
        raise RuntimeError(
            f"Insufficient catalog candidates: hosts={len(hosts)}, fp={len(fps)}, quiet={len(quiet)}"
        )

    host_targets = [_target_from_row(r, "host", i) for i, r in enumerate(hosts[:N_HOSTS], start=1)]
    fp_targets = [
        _target_from_row(r, "false_positive", i) for i, r in enumerate(fps[:N_FP], start=1)
    ]
    quiet_pool = [
        _target_from_row(r, "quiet", i)
        for i, r in enumerate(quiet[: min(len(quiet), N_QUIET_POOL)], start=1)
    ]
    return host_targets, fp_targets, quiet_pool, raw


def quarter_number(mission: str) -> int | None:
    match = re.search(r"Quarter\s+(\d+)", str(mission))
    return int(match.group(1)) if match else None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(target: dict, raw_dir: Path, mast_dir: Path) -> dict:
    kepid = target["kepid"]
    csv_path = raw_dir / "lc" / f"kic_{kepid:09d}.csv"
    if csv_path.exists() and csv_path.stat().st_size > 1000:
        frame = pd.read_csv(csv_path)
        return {
            **target,
            "quarter": None,
            "product_filename": "cached",
            "cadences": int(len(frame)),
            "time_start": float(frame["time"].min()),
            "time_end": float(frame["time"].max()),
            "csv_sha256": sha256_file(csv_path),
            "fits_sha256": "",
            "status": "cached",
        }

    errors: list[str] = []
    for attempt in range(2):
        try:
            search = lk.search_lightcurve(
                f"KIC {kepid}", mission="Kepler", author="Kepler", exptime=1800
            )
            if len(search) == 0:
                raise RuntimeError("no long-cadence Kepler products")
            table = search.table
            missions = [str(m) for m in table["mission"]]
            quarters = [quarter_number(m) for m in missions]
            rows = [
                (abs(q - TARGET_QUARTER), i, q)
                for i, q in enumerate(quarters)
                if q is not None and 2 <= q <= 15
            ]
            if not rows:
                raise RuntimeError("no full-quarter long-cadence product")
            rows.sort()
            last_error: Exception | None = None
            for _, index, quarter in rows[:3]:
                try:
                    lc = search[index].download(download_dir=str(mast_dir))
                    if lc is None:
                        continue
                    lc = lc.remove_nans().normalize()
                    lc = lc.remove_outliers(sigma=10)
                    lc = lc.flatten(window_length=401, return_trend=False)
                    lc = lc.remove_nans()
                    if len(lc) < 2500:
                        raise RuntimeError(f"only {len(lc)} cadences in Quarter {quarter}")
                    frame = lc.to_pandas().reset_index()
                    frame = frame.rename(columns={frame.columns[0]: "time"})
                    if "flux" not in frame.columns:
                        raise RuntimeError(f"unexpected columns: {list(frame.columns)}")
                    frame = frame[["time", "flux"]].dropna()
                    csv_path.parent.mkdir(parents=True, exist_ok=True)
                    frame.to_csv(csv_path, index=False)
                    fits_name = str(table["productFilename"][index])
                    fits_path = mast_dir / fits_name
                    return {
                        **target,
                        "quarter": int(quarter),
                        "product_filename": fits_name,
                        "cadences": int(len(frame)),
                        "time_start": float(frame["time"].min()),
                        "time_end": float(frame["time"].max()),
                        "csv_sha256": sha256_file(csv_path),
                        "fits_sha256": sha256_file(fits_path) if fits_path.exists() else "",
                        "status": "downloaded",
                    }
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    errors.append(f"Q{quarter}: {type(exc).__name__}: {exc}")
            raise RuntimeError(str(last_error) if last_error else "download failed")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"attempt {attempt + 1}: {type(exc).__name__}: {exc}")
            time.sleep(2 + attempt * 3)
    return {**target, "status": "failed", "error": " | ".join(errors), "csv_sha256": ""}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    raw_dir: Path = args.raw_dir
    mast_dir = raw_dir / "mast"
    (raw_dir / "lc").mkdir(parents=True, exist_ok=True)
    mast_dir.mkdir(parents=True, exist_ok=True)

    host_targets, fp_targets, quiet_pool, raw = select_targets()
    initial = host_targets + fp_targets + quiet_pool[:N_QUIET]
    (raw_dir / "catalog_raw.json").write_text(
        json.dumps({"queries": QUERIES, "raw_rows": raw}, indent=2),
        encoding="utf-8",
    )
    log(
        f"Selected {len(initial)} initial targets: {len(host_targets)} hosts, "
        f"{len(fp_targets)} false positives, {N_QUIET} quiet stars "
        f"(quiet overflow pool: {len(quiet_pool)} candidates)"
    )

    results: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, t, raw_dir, mast_dir): t for t in initial}
        for future in as_completed(futures):
            row = future.result()
            results[row["kepid"]] = row
            log(
                f"{row['status']:10s} {row['target']:16s} {row['group']:14s} "
                f"Q={row.get('quarter')} n={row.get('cadences')} {row.get('error', '')[:160]}"
            )

    failed_attempts: list[dict] = [
        {
            "kepid": r["kepid"],
            "target": r["target"],
            "group": r["group"],
            "error": r.get("error", ""),
        }
        for r in results.values()
        if r["status"] == "failed"
    ]
    # Replace failed quiet stars with the next quiet candidates in the pool.
    for candidate in quiet_pool[N_QUIET:]:
        quiet_ok = sum(
            1 for r in results.values() if r["group"] == "quiet" and r["status"] != "failed"
        )
        if quiet_ok >= N_QUIET:
            break
        if candidate["kepid"] in results:
            continue
        row = download_one(candidate, raw_dir, mast_dir)
        results[row["kepid"]] = row
        log(
            f"{row['status']:10s} {row['target']:16s} {row['group']:14s} "
            f"Q={row.get('quarter')} n={row.get('cadences')} {row.get('error', '')[:160]} (fallback)"
        )
        if row["status"] == "failed":
            failed_attempts.append(
                {
                    "kepid": row["kepid"],
                    "target": row["target"],
                    "group": row["group"],
                    "error": row.get("error", ""),
                }
            )

    available = [r for r in results.values() if r["status"] != "failed"]
    group_order = {"host": 0, "false_positive": 1, "quiet": 2}
    available.sort(key=lambda r: (group_order[r["group"]], r["kepid"]))
    hosts = [r for r in available if r["group"] == "host"]
    fps = [r for r in available if r["group"] == "false_positive"]
    quiet = [r for r in available if r["group"] == "quiet"][:N_QUIET]

    if len(hosts) != N_HOSTS or len(fps) != N_FP or len(quiet) != N_QUIET:
        log(
            f"Incomplete sample: hosts={len(hosts)}/{N_HOSTS}, fp={len(fps)}/{N_FP}, "
            f"quiet={len(quiet)}/{N_QUIET}"
        )
        raise SystemExit(1)

    final = hosts + fps + quiet
    for rank, row in enumerate(hosts, start=1):
        row["selection_rank"] = rank
    for rank, row in enumerate(fps, start=1):
        row["selection_rank"] = rank
    for rank, row in enumerate(quiet, start=1):
        row["selection_rank"] = rank

    catalog_fields = [
        "kepid",
        "group",
        "label",
        "disposition",
        "koi_name",
        "kepler_name",
        "period_days",
        "depth_ppm",
        "kepmag",
        "teff",
        "logg",
        "selection_rank",
        "target",
        "split",
    ]
    with (raw_dir / "catalog.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=catalog_fields)
        writer.writeheader()
        for row in final:
            writer.writerow({key: row.get(key, "") for key in catalog_fields})

    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "source": "NASA Exoplanet Archive TAP (cumulative, keplerstellar) and MAST/Kepler long-cadence light curves via lightkurve",
        "license": "Public-domain US government NASA/MAST data; see NASA and MAST terms",
        "selection": {
            "hosts": N_HOSTS,
            "false_positives": N_FP,
            "quiet_stars": N_QUIET,
            "host_period_depth_kepmag": {
                "period_days": list(PERIOD_RANGE),
                "depth_ppm": list(DEPTH_PPM),
                "kepmag": list(KEPMAG_RANGE),
            },
            "false_positive_period_depth_kepmag": {
                "period_days": list(PERIOD_RANGE),
                "depth_ppm": list(FP_DEPTH_PPM),
                "kepmag": list(KEPMAG_RANGE),
            },
            "quiet_kepmag": list(QUIET_KEPMAG),
            "quiet_teff": list(QUIET_TEFF),
            "quiet_logg": list(QUIET_LOGG),
            "target_quarter": TARGET_QUARTER,
            "host_rule": "query sorted by koi_depth desc, kepid asc; first row per kepid; first 24 unique hosts",
            "false_positive_rule": "query sorted by kepid asc; first row per kepid; first 12 unique false-positive KOIs not already hosts",
            "quiet_rule": "keplerstellar rows sorted by kepid, teff, logg; first row per kepid; first 12 unique quiet stars",
            "quiet_fallback": "first 12 quiet candidates by kepid plus next pool candidates until 12 full-quarter light curves are available",
            "fallback_order": [c["kepid"] for c in quiet_pool[N_QUIET:]],
        },
        "cleaning": "lightkurve remove_nans, normalize, remove_outliers(sigma=10), flatten(window_length=401), drop NaNs, save time+flux",
        "targets": [
            {key: value for key, value in row.items() if key not in ("error",)} for row in final
        ],
        "failed_attempts": failed_attempts,
        "failed": 0,
        "available": len(final),
    }
    (raw_dir / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    log(
        f"Done: {len(final)} target light curves available "
        f"({len(hosts)} hosts, {len(fps)} false positives, {len(quiet)} quiet); "
        f"failed attempts={len(failed_attempts)}"
    )


if __name__ == "__main__":
    main()

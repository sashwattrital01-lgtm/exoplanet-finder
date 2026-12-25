# Data card

## Sources

- NASA Exoplanet Archive, `ps` confirmed-planet table, for confirmed Kepler planet-host names and catalog parameters.
- NASA/MAST Kepler light curves retrieved through `lightkurve` and the MAST/Kepler archive.
- US Government public materials. Neither source contains a separate MIT data license; credit NASA and MAST and follow applicable NASA and MAST terms.

## Selection

The retained snapshot includes 3 named confirmed Kepler hosts (Kepler-10, Kepler-22 and Kepler-1649) and 3 named KIC controls (KIC 757450, KIC 6032981 and KIC 10264660). Downloads that fail or return no usable light curve are skipped.

Control targets are stars selected from Kepler KIC identifiers and labeled 0 because they are absent from the confirmed-planet subset. This is a negative-catalog rule, not proof that no planet exists.

## Processing

Light curves are stitched from up to two Kepler search results, stitched, normalized, outlier filtered at 5 sigma, detrended with a 401-cadence Savitzky-Golay flattening window, and binned by linear interpolation into 8-day, 512-sample windows.

## Reproducibility

`scripts/download_data.py` rebuilds raw CSVs. `scripts/build_features.py` rebuilds `data/processed/windows.npz` and `metadata.json`. Raw FITS and MAST caches are gitignored. Source URLs and checksums are recorded in a manifest only after the download script writes one.

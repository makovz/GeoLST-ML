<p align="center"><img src="logo1.png" alt="GeoLST-ML logo" width="360"></p>

# GeoLST-ML

**Landsat land surface temperature downscaling to 10 m in Google Earth Engine.**

GeoLST-ML is a Google Earth Engine application that downscales Landsat 8/9 land surface temperature (LST) from 30 m to 10 m for any area a user draws. It trains a machine-learning model inside that area, relating the Landsat thermal field to Sentinel-2, terrain and land-cover predictors, and applies the model on the 10 m Sentinel-2 grid. Everything runs in the browser: no installation, no data download, and no local computing infrastructure.

- **Hosted application:** https://lstmodel-508311.projects.earthengine.app/view/geolstml
- **Source code:** [`GeoLST-ML.js`](GeoLST-ML.js) (application version 1.5)
- **User guide:** [`docs/user_guide.md`](docs/user_guide.md)

## How it works

1. **Area and period.** The user draws a rectangle or polygon, or supplies an Earth Engine `FeatureCollection`, and sets a range of years and a seasonal window.
2. **Scene selection.** Either a cloud-masked median composite over the window (default), or the single Landsat and Sentinel-2 scenes closest to a target date. In single-scene mode the app reports the dates, offsets and cloud cover of the scenes used.
3. **Predictors.** Up to 26 predictors are available: Sentinel-2 bands (B2, B3, B4, B8, B11, B12), spectral indices (NDVI, EVI, NDBI, MNDWI, BSI, NDTI, NMDI, albedo), SRTM terrain (elevation, slope, northness, eastness), Dynamic World probabilities (trees, built, bare), distances to green space and water, and GLCM textures (dissimilarity, contrast, variance). The default set has 14 predictors, without textures, which are the slowest to compute.
4. **Local training.** 1,000 points are drawn on the 30 m Landsat grid, stratified into five temperature classes, and used to train a random forest (150 trees, default) or gradient tree boosting (150 trees, shrinkage 0.05, least-absolute-deviation loss). The output panel reports accuracy on a held-out 30 % of the sample, against the Landsat field, alongside DisTrad and TsHARP baselines and predictor importance. The model used for the map is then refit on all samples.
5. **10 m prediction and calibration.** The model is applied to the 10 m predictor stack. Optional quantile calibration (on by default) maps the prediction onto the Landsat temperature distribution through a 51-point percentile transfer function.
6. **Outputs.** Swipe-map comparison of the 30 m and 10 m fields, a distribution-comparison chart, GeoTIFF downloads (Landsat 30 m, raw 10 m, calibrated 10 m), and an optional comparison against a user-supplied airborne or UAV thermal raster.

## Two ways to use it

| | Hosted application | Script in your own Earth Engine project |
|---|---|---|
| Start | Open the link above | Paste `GeoLST-ML.js` into a new script at https://code.earthengine.google.com |
| Requirements | A web browser | A Google Earth Engine account and a registered Cloud project (free for noncommercial use) |
| Area per run | Up to 5 km² | Configurable (`CONFIG.MAX_ROI_AREA_KM2`) |
| Compute | Shared allowance of the hosting project | Your own project's allowance |
| Exports | GeoTIFF download links | Download links, plus export to Drive or assets if you add it |

The hosted application is meant for exploring the tool. For operational work, larger areas or batch processing, run the script in your own project.

## Compute cost

Since April 2026, noncommercial Earth Engine projects have a monthly compute allowance: 150 EECU-hours in the Community tier, 1,000 in the Contributor tier, and more in the Partner tier, by application ([Earth Engine noncommercial tiers](https://developers.google.com/earth-engine/guides/noncommercial_tiers)). An application's usage is charged to its hosting project.

As a guide, one complete session over 5 km², with the default predictors and model and a median composite over three summers, consumed about **380 EECU-seconds**, measured with the Earth Engine profiler. That is roughly 1,400 sessions a month on the Community tier. Most of the cost scales with the number of 10 m pixels, so a 25 km² area should cost about five times as much (an estimate, not a measurement). Panning, zooming, downloads and texture predictors add to these figures, and longer compositing windows (more scenes) cost more.

## Notes and limitations

- The accuracy shown in the app compares the model with the **Landsat field at 30 m**. It does not measure accuracy at 10 m; that needs independent fine-resolution thermal data, which the external-validation panel accepts.
- The downscaled field is on the Landsat LST scale. Values within a single 30 m Landsat pixel cannot be recovered beyond what the 10 m predictors explain, so fine-scale thermal contrast is typically compressed.
- Inputs are Landsat 8/9 Collection 2 Level-2, Sentinel-2 SR Harmonized, Dynamic World V1 and SRTM. The tool works wherever these archives have coverage.

## Citation

GeoLST-ML is described and validated against airborne land surface temperature in:

Vizzari, M., Bonafoni, S., 2026. GeoLST-ML: A Wide-Area Airborne-Validated Open Earth Engine Tool for 10 m Landsat LST Downscaling. SSRN preprint (manuscript submitted for publication). https://doi.org/10.2139/ssrn.7843618

The paper validates release [v1.5](https://github.com/makovz/GeoLST-ML/releases/tag/v1.5). Later commits on `main` change only documentation and code comments, not the computation. To cite the software itself, see [`CITATION.cff`](CITATION.cff).

## Author

Marco Vizzari, University of Perugia.

## Licence

Released under the [MIT License](LICENSE).

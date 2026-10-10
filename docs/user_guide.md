# GeoLST-ML user guide

This guide walks through the GeoLST-ML interface for a first-time user. For an overview of the method, see the [README](../README.md).

## 1. Access

- **Hosted application:** open https://lstmodel-508311.projects.earthengine.app/view/geolstml in any modern browser. Runs are limited to 5 km².
- **Your own Earth Engine project:** open https://code.earthengine.google.com, create a new script, paste the contents of [`GeoLST-ML.js`](../GeoLST-ML.js) and click **Run**. You need an Earth Engine account and a registered Cloud project (free for noncommercial use). The computation is charged to your project, and the area cap can be changed (Section 5).

The interface has three columns: a **control panel** on the left, a **split map** in the centre, and an **output panel** on the right. Both side panels scroll vertically. Work down the control panel from the top and read the results down the output panel.

## 2. Step by step

### Step 1 — Define the study area
Click **Draw Rectangle** or **Draw Polygon** and sketch the area on the map; **Delete Area** clears it. The panel reports the area as you draw and refuses areas above the limit. To use a saved boundary instead, paste the ID of an Earth Engine `FeatureCollection` into the box labelled *Or Select Existing GEE Asset (FeatureCollection)*.

### Step 2 — Set the analysis parameters
Enter the **Start Year** and **End Year** and the **Start Month/Day** and **End Month/Day**. Together these set the years and the seasonal window from which imagery is drawn. Under **Scene selection**, choose one of:

- **Median composite (date range)** — the default. A cloud-masked median over the whole window: robust to cloud and noise, but it blends acquisitions from different dates.
- **Single closest scene** — for Landsat and Sentinel-2 separately, the scene nearest a **Target date** (`YYYY-MM-DD`), with cloud cover breaking ties. The panel shows the date of each scene used, its offset from the target and its cloud cover, so you can see how far apart the optical and thermal acquisitions are.

### Step 3 — Select predictors and the model
Tick or untick predictors in the checklist. The panel shows whether the selection is the **DEFAULT** set (14 predictors) or a **CUSTOM** one, and **Reset to default configuration** restores the default. The texture predictors are the slowest to compute: leaving them off speeds up a run, at a possible cost in 10 m detail. Under the model selector, choose **Random Forest** (the default) or **Gradient Tree Boost**.

The relationship between temperature and its predictors varies from place to place, so the best predictor set is site-dependent. The default is a sensible starting point, not a fixed recipe.

### Step 4 — Train and downscale
1. Click **Run Analysis & Validation**. The app samples 1,000 points on the 30 m Landsat grid, stratified by temperature, trains the selected model, shows the Landsat LST on the left map and the 30 m prediction on the right, and fills the output panel with accuracy figures and predictor importance.
2. Click **Generate 10m ML Trend** to apply the model at 10 m. Keep **Apply Quantile Calibration to the ML output** ticked (the default) to map the prediction onto the Landsat temperature distribution. The 10 m field appears on the right map and a distribution chart is added to the output panel. This is the most computationally demanding step.

### Step 5 — Compare with independent thermal data (optional)
If you have an airborne or UAV thermal raster of the same area as an Earth Engine image asset, enter its **Asset ID** and **Band Name** under *External Data Validation* and click **Run Validation**. The app averages the raster to the 10 m grid and reports RMSE, MAE, bias and R² against the downscaled product, with a scatter plot. The raster must be in °C and must be readable from the project running the app.

### Step 6 — Download
Under *Generate Browser Links*, the buttons **LST 30m**, **LST ML 10m** and **LST ML 10m QC** create GeoTIFF download links for the Landsat field, the raw 10 m prediction and the calibrated 10 m prediction, in the native projection of the area.

## 3. Reading the output panel

**Model performance.** RMSE, MAE, bias, NRMSE and R² for two classical baselines and the selected model:

- *DisTrad* — linear regression of LST on NDVI;
- *TsHARP* — linear regression of LST on fractional vegetation cover;
- *Random Forest* or *Gradient Boost* — the selected model.

The figures are computed on a 30 % test subset of the sampled points, against the **Landsat field at 30 m**. They show how well the model reproduces the coarse field it was trained on. They are not a measure of accuracy at 10 m, which can only be assessed against independent fine-resolution data (Step 5).

**Predictor importance.** A bar chart ranking the predictors for the fitted model, scaled to the most important one (100).

**Distribution comparison.** Relative-frequency curves of the Landsat field and of the raw and calibrated 10 m predictions, showing how calibration reshapes the output toward the Landsat distribution.

**Map layers.** The right map's *Layers* control also holds the 30 m prediction error (Landsat minus prediction), hidden by default.

## 4. Practical guidance

- **Scene choice matters most for single dates.** For a specific event, use single-scene mode and check the reported offsets: a large gap between the Sentinel-2 and Landsat dates weakens the relationship the model learns.
- **Calibration** is recommended. It brings the output's range closer to the Landsat field and generally improves agreement.
- **Random forest** is a safe default. Gradient tree boosting is available for comparison.
- **Interpretation.** In heterogeneous urban areas, the 10 m product places hot and cool features well but compresses their temperature contrast. Use it to locate and rank relative hot spots rather than to read absolute temperatures at a specific address.

## 5. Running in your own project

Running the script in your own Earth Engine project lets you:

- raise or remove the area limit by editing `CONFIG.MAX_ROI_AREA_KM2` near the start of Section 2 of the script;
- run on your own compute allowance (see *Compute cost* in the [README](../README.md); a 25 km² session costs roughly 0.5 EECU-hours in the default configuration);
- add `Export.image.toDrive` or `Export.image.toAsset` calls for the output images, or loop over a `FeatureCollection` for batch processing.

If the header logo fails to load in your project, delete or comment out the logo block at the start of *Section 4: UI assembly*.

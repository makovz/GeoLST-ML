// =================================================================================
// GeoLST-ML: A Google Earth Engine App for Landsat LST downscaling using Sentinel 2
//
// Author: Marco Vizzari
// Last Updated: 2026-10-10
//
// Description: This app trains a random forest or gradient tree boosting model,
// inside the user's area only, to predict Landsat Land Surface Temperature (LST)
// at 30 m from Sentinel-2, terrain, land-cover and texture predictors, and applies
// it to the same predictors at 10 m. Includes optional quantile calibration and
// validation against a user-supplied thermal raster.
//
// UPDATES (v1.5):
// - Fix: the model accuracy shown in the output panel is now computed with the
//   classifier trained on the 70 % split (holdoutClassifier) and scored on the
//   30 % it never saw. It previously used the classifier refit on all samples,
//   which overstated accuracy. The map and importance chart still use the refit model.
// - Logo embedded as a data URL in a ui.Label instead of an Earth Engine asset:
//   works in any project without asset sharing, and costs no EE compute per load.
// - Default analysis period changed to 2024-2026.
//
// UPDATES (v2):
// - Fix: training now samples at the native Landsat 30m grid without reprojecting
//   S2 features. Features are kept at their native 10m resolution; GEE reprojects
//   them to the sampling scale at query time (see the note in the training section).
//   The old approach (reproject featureStack to 30m before sampling) degraded S2
//   spatial information and made training/inference inconsistent.
// - Fix: lstClasses (stratification bands) derived directly from lstComposite,
//   not from the (now removed) reprojected featureStack.
// - Fix: pred30m for residual map derived by reprojecting featureStack10m to 30m
//   at query time, keeping the same RF model used for 10m inference.
// - Removed Neighborhood Mean NDVI and Radius Slider.
// - Added raw Sentinel-2 10m bands (B2, B3, B4, B8) as selectable features.
// =================================================================================

// =================================================================================
// SECTION 1: GLOBAL DECLARATIONS (UI WIDGETS & CONSTANTS)
// All UI components and constants are declared here to ensure global scope.
// =================================================================================

ui.root.clear();

// --- 1.1 Layout Panels ---

// Left Panel: Controls & Inputs
var mainPanel = ui.Panel({
  layout: ui.Panel.Layout.flow('vertical', true),
  style: { width: '360px', padding: '10px' }
});
// Right Panel: Outputs, Charts, Downloads
var outputPanel = ui.Panel({
  layout: ui.Panel.Layout.flow('vertical', true),
  style: { width: '380px', padding: '10px', border: '1px solid #ddd' }
});
// Center Panel: Maps
var leftMap = ui.Map();
var rightMap = ui.Map();
var splitPanel = ui.SplitPanel({
  firstPanel: leftMap,
  secondPanel: rightMap,
  wipe: true,
  style: { stretch: 'both' }
});
// Add panels to root in order: Left -> Center -> Right
ui.root.add(mainPanel);
ui.root.add(splitPanel);
ui.root.add(outputPanel);
// Map settings
leftMap.setControlVisibility({ layerList: true, zoomControl: true, mapTypeControl: true, scaleControl: true, fullscreenControl: false });
rightMap.setControlVisibility({ layerList: true, zoomControl: true, mapTypeControl: true, scaleControl: true, fullscreenControl: false });
var linker = ui.Map.Linker([leftMap, rightMap]);
// --- 1.2 Global Sub-Panels (Placeholders) ---
var resultsPanel = ui.Panel();
var residualResultsPanel = ui.Panel({ style: { margin: '0', padding: '5px', border: '1px dashed #eee' } });
var distributionPanel = ui.Panel({ style: { margin: '0', padding: '5px', border: '1px dashed #eee' } });
var downloadPanel = ui.Panel();
var residualPanel = ui.Panel();
var featurePanel = ui.Panel({ layout: ui.Panel.Layout.flow('horizontal', true) });

// Initialize Output Panel Header & Sub-section Titles
outputPanel.add(ui.Label({ value: 'Analysis Results & Outputs', style: { fontWeight: 'bold', fontSize: '16px', color: 'black', margin: '10px 5px 15px 5px' } }));

// Helper function to create a section separator
function addSectionHeader(title) {
  outputPanel.add(ui.Label(title, { fontWeight: 'bold', fontSize: '14px', color: '#555', margin: '15px 5px 0 5px', stretch: 'horizontal' }));
  outputPanel.add(ui.Panel({ style: { height: '2px', backgroundColor: '#eee', margin: '0 5px 5px 5px', stretch: 'horizontal' } }));
}

// 1. RF Results Section
addSectionHeader('1. ML Model Performance');
outputPanel.add(resultsPanel);

// 2. Residuals & Validation Section
addSectionHeader('2. Residuals & Validation');
outputPanel.add(residualResultsPanel);
outputPanel.add(distributionPanel);
// 3. Downloads Section
addSectionHeader('3. Download Links');
outputPanel.add(downloadPanel);


// --- 1.3 Drawing Tools & ROI Layer ---
// Pattern: store the drawn geometry in a plain JS variable (drawnGeometry).
// This avoids the GEE "object not in API" error that occurs when calling
// .geometries() on a GeometryLayer reference or on drawingTools.layers().get(n).
var drawingTools = leftMap.drawingTools();
drawingTools.setShown(false);
drawingTools.layers().reset();  // clear any pre-existing layers

var drawnGeometry = null;  // client-side JS variable — updated by onDraw callback

var roiLayer = ui.Map.GeometryLayer({ name: 'ROI', color: 'red' });
drawingTools.layers().add(roiLayer);

// Live area feedback right after drawing. This is a courtesy heads-up only -
// the hard gate lives in startAnalysis() (also covers asset-based ROIs, which
// never pass through this callback).
var roiAreaLabel = ui.Label('', { fontSize: '11px', margin: '4px 0 8px 0' });

function updateRoiAreaLabel(geom) {
  roiAreaLabel.setValue('Calculating area...').style().set({ color: '#444', fontWeight: 'normal' });
  geom.area({ maxError: 100 }).divide(1e6).evaluate(function (areaKm2, err) {
    if (err) {
      roiAreaLabel.setValue('Could not compute ROI area.').style().set({ color: 'red', fontWeight: 'normal' });
      return;
    }
    var text = 'ROI area: ' + areaKm2.toFixed(2) + ' km²';
    if (areaKm2 > CONFIG.MAX_ROI_AREA_KM2) {
      roiAreaLabel.setValue(text + ' — exceeds the ' + CONFIG.MAX_ROI_AREA_KM2 + ' km² limit. Draw a smaller area.')
        .style().set({ color: 'red', fontWeight: 'bold' });
    } else {
      roiAreaLabel.setValue(text + ' (limit ' + CONFIG.MAX_ROI_AREA_KM2 + ' km²)')
        .style().set({ color: '#1a7f37', fontWeight: 'normal' });
    }
  });
}

// Idle-state text for roiAreaLabel. References CONFIG, so this must only be
// called once CONFIG is assigned (Section 2) - safe from clearRoi() (only
// ever runs via user interaction, after the whole script has executed) and
// from the one-off call in Section 4 UI assembly, but NOT safe to call at
// widget-creation time up here in Section 1.
function resetRoiAreaLabel() {
  roiAreaLabel.setValue('Maximum area size: ' + CONFIG.MAX_ROI_AREA_KM2 + ' km²')
    .style().set({ color: 'gray', fontWeight: 'normal' });
}

function clearRoi() {
  drawnGeometry = null;
  drawingTools.layers().reset();
  // Recreate roiLayer rather than re-adding the same object: a GeometryLayer
  // can keep its previously drawn geometry internally even after being
  // detached/reattached via layers().reset()/add(), so the old shape can
  // reappear. A fresh layer sidesteps that without calling .geometries()
  // directly on a layer reference (see comment above - that throws).
  roiLayer = ui.Map.GeometryLayer({ name: 'ROI', color: 'red' });
  drawingTools.layers().add(roiLayer);
  // The ROI outline and any analysis layers (Observed LST, Predicted LST,
  // Residuals) live on leftMap/rightMap.layers(), a separate registry from
  // drawingTools.layers() - clear those too so a stale outline/result from a
  // previous run doesn't linger after deleting or redrawing the ROI.
  leftMap.layers().reset();
  rightMap.layers().reset();
  resetRoiAreaLabel();
}

function drawShape(shape) {
  clearRoi();
  drawingTools.setShape(shape);
  drawingTools.draw();
}

drawingTools.onDraw(function (geometry) {
  drawnGeometry = geometry;   // save the ee.Geometry object drawn by the user
  drawingTools.setShape(null);
  updateRoiAreaLabel(geometry);
});
var drawRectangleButton = ui.Button({
  label: 'Draw Rectangle',
  onClick: function () { drawShape('rectangle'); },
  style: { stretch: 'horizontal' }
});
var drawPolygonButton = ui.Button({
  label: 'Draw Polygon',
  onClick: function () { drawShape('polygon'); },
  style: { stretch: 'horizontal' }
});
var clearButton = ui.Button({
  label: 'Delete Area',
  onClick: clearRoi,
  style: { stretch: 'horizontal' }
});

// Asset Textbox per ROI
var assetTextbox = ui.Textbox({
  placeholder: 'users/username/my_asset_roi',
  style: { width: '95%' }
});

// --- 1.4 Input Widgets (Analysis Parameters) ---
var startYearTextbox = ui.Textbox({ value: '2024', style: { width: '60px' } });
var endYearTextbox = ui.Textbox({ value: '2026', style: { width: '60px' } });

var summerStartMonthTextbox = ui.Textbox({ value: '6', style: { width: '30px' } });
var startDayTextbox = ui.Textbox({ value: '1', style: { width: '30px' } });

// --- Scene selection mode ---
// SINGLE reproduces the scene selection used in the published validation: the
// acquisition closest in time to a target date, rather than a median composite.
var sceneModeSelect = ui.Select({
  items: [
    { label: 'Median composite (date range)', value: 'MEDIAN' },
    { label: 'Single closest scene (validated)', value: 'SINGLE' }
  ],
  value: 'MEDIAN',
  style: { width: '95%' }
});
var targetDateTextbox = ui.Textbox({ placeholder: 'YYYY-MM-DD', value: '', style: { width: '110px' } });
// Two single-line labels rather than one multi-line label, so the user always
// sees which acquisition was actually used for each sensor.
var sceneInfoS2 = ui.Label('', { fontSize: '11px', color: '#444' });
var sceneInfoLS = ui.Label('', { fontSize: '11px', color: '#444' });

var summerEndMonthTextbox = ui.Textbox({ value: '8', style: { width: '30px' } });
var endDayTextbox = ui.Textbox({ value: '31', style: { width: '30px' } });

// DELETED: radiusTextbox (Removed per request)

// --- 1.5 Feature Selection Checkboxes ---
// UPDATED: Added Raw 10m Bands (B2, B3, B4, B8), Removed 'Neigh NDVI'
var PREDICTOR_FEATURES = {
  'Blue (B2)': { band: 'B2' },
  'Green (B3)': { band: 'B3' },
  'Red (B4)': { band: 'B4' },
  'NIR (B8)': { band: 'B8' },
  'NDVI': { band: 'NDVI' }, 'EVI': { band: 'EVI' }, 'NDBI': { band: 'NDBI' },
  'MNDWI': { band: 'MNDWI' }, 'BSI': { band: 'BSI' }, 'Albedo': { band: 'Albedo' },
  // 'Neigh NDVI': {band: 'neighborhoodMeanNDVI'}, // REMOVED
  'Elevation': { band: 'elevation' },
  'Slope': { band: 'slope' }, 'Northness': { band: 'aspect_cos' }, 'Eastness': { band: 'aspect_sin' },
  'Dist to UGS': { band: 'distToUGS' }, 'Dist to Water': { band: 'distToWater' },
  // --- added in v3 to complete the validated predictor set ---
  'SWIR1 (B11)': { band: 'B11' }, 'SWIR2 (B12)': { band: 'B12' },
  'NDTI': { band: 'NDTI' }, 'NMDI': { band: 'NMDI' },
  'DW Trees': { band: 'trees' }, 'DW Built': { band: 'built' }, 'DW Bare': { band: 'bare' },
  'Tex Dissimilarity': { band: 'Texture_Dissimilarity' },
  'Tex Contrast': { band: 'Texture_Contrast' },
  'Tex Variance': { band: 'Texture_Variance' }
};

// The default 14 predictors. Reduced from a 40-predictor stack using
// local-RF importance on the Landsat target and correlation pruning
// (|r| > 0.90, one representative per cluster); because RF importance was
// used, the set may suit RF better than GTB. Texture bands are
// excluded by default since GLCM computation is the slowest step in the
// pipeline - enable them for potentially higher 10m accuracy. Users may
// depart from this set freely - the app reports when they have.
var DEFAULT_SET = ['B8', 'B11', 'B12', 'NDVI', 'NDBI', 'NDTI', 'NMDI',
  'elevation', 'slope', 'aspect_cos', 'aspect_sin',
  'trees', 'built', 'bare'];

var REVERSE_FEATURES_MAP = {};
for (var key in PREDICTOR_FEATURES) {
  REVERSE_FEATURES_MAP[PREDICTOR_FEATURES[key].band] = key;
}

var featureCheckboxes = {};
for (var key in PREDICTOR_FEATURES) {
  // B2, B3, B4, B8 default to true, others generally true
  var isDefault = DEFAULT_SET.indexOf(PREDICTOR_FEATURES[key].band) >= 0;
  var checkbox = ui.Checkbox({
    label: key, value: isDefault,
    style: { width: '115px', fontSize: '12px' }
  });
  checkbox.onChange(function () { updateConfigLabel(); });
  featureCheckboxes[key] = checkbox;
}

// Reports whether the current selection still matches the default setup.
var configLabel = ui.Label('', { fontSize: '11px', margin: '4px 0' });
function updateConfigLabel() {
  var sel = [];
  for (var k in featureCheckboxes) {
    if (featureCheckboxes[k].getValue()) sel.push(PREDICTOR_FEATURES[k].band);
  }
  var same = sel.length === DEFAULT_SET.length &&
    DEFAULT_SET.every(function (b) { return sel.indexOf(b) >= 0; });
  if (same) {
    configLabel.setValue('Configuration: DEFAULT (' + sel.length + ' predictors)')
      .style().set('color', '#1a7f37');
  } else {
    configLabel.setValue('Configuration: CUSTOM (' + sel.length + ' predictors)')
      .style().set('color', '#b35c00');
  }
}
var resetFeaturesButton = ui.Button({
  label: 'Reset to default configuration',
  style: { stretch: 'horizontal', fontSize: '11px' },
  onClick: function () {
    for (var k in featureCheckboxes) {
      featureCheckboxes[k].setValue(DEFAULT_SET.indexOf(PREDICTOR_FEATURES[k].band) >= 0);
    }
    updateConfigLabel();
  }
});

// --- 1.6 Quantile Calibration (QC) Widget ---
// Residual correction (IDW / Kriging / Gaussian) was removed in v3: it degrades
// structural similarity in the companion studies and was never part of the
// validated configuration. Quantile calibration replaces it, mirroring apply_qc()
// in py_scripts/other_scripts/LST_GEE_validation.py.
var qcCheckbox = ui.Checkbox({
  label: 'Apply Quantile Calibration to the ML output',
  value: true,
  style: { fontSize: '12px' }
});
// Local status label for the "Generate 10m ML Trend" step - a shared global
// status panel proved unreliable given GEE's lazy evaluation (messages could
// arrive out of order or never get a terminal "done" state).
var trendStatusLabel = ui.Label('', { fontSize: '11px', margin: '4px 0' });



// --- 1.7 Download Status Labels ---
var lbl30m = ui.Label('', { fontSize: '11px', color: 'gray', margin: '0 0 0 15px' });
var lblTrend = ui.Label('', { fontSize: '11px', color: 'gray', margin: '0 0 0 15px' });
var lblRes = ui.Label('', { fontSize: '11px', color: 'gray', margin: '0 0 0 15px' });
var lblFinal = ui.Label('', { fontSize: '11px', color: 'gray', margin: '0 0 0 15px' });

// --- 1.8 External Data Validation Widgets ---
var uavAssetTextbox = ui.Textbox({ placeholder: 'users/username/asset_name', style: { width: '95%' } });
var uavBandTextbox = ui.Textbox({ placeholder: 'Band Name', value: 'b1', style: { width: '60px' } });
var uavButton = ui.Button({ label: 'Run Validation', style: { stretch: 'horizontal', color: 'darkred', fontWeight: 'bold' } });
// Local status label for this step, for the same reason as trendStatusLabel above.
var uavStatusLabel = ui.Label('', { fontSize: '11px', margin: '4px 0' });
var uavPanel = ui.Panel({
  style: { border: '1px solid #ffcccc', padding: '5px', margin: '15px 0', backgroundColor: '#fffafa' }
});
uavPanel.add(ui.Label('4. External Data Validation (Optional)', { fontWeight: 'bold', fontSize: '16px' }));
uavPanel.add(ui.Label('Enter Thermal Raster Asset ID:', { fontSize: '12px' }));
uavPanel.add(uavAssetTextbox);
uavPanel.add(ui.Panel([ui.Label('Band Name:'), uavBandTextbox], ui.Panel.Layout.flow('horizontal')));
uavPanel.add(uavButton);
uavPanel.add(uavStatusLabel);

// --- 1.9 Model Selection Widget ---
var modelSelect = ui.Select({
  items: [
    { label: 'Random Forest', value: 'RF' },
    { label: 'Gradient Tree Boost', value: 'GTB' }
  ],
  value: 'RF', // Default
  style: { width: '95%' }
});

// =================================================================================
// SECTION 2: CONFIGURATION & CORE PROCESSING VARIABLES
// =================================================================================
var globalDifferenceMap, globalTrainedModel, rfPredictorBands, globalS2Composite, globalSubROI, globalFeatureStack10m;
var globalPredicted10m, globalPredictedQC10m, globalOutputLST, globalLst30m;
var globalTestingSet, globalPred30m, globalResidualsPreview30m, globalCrs;

var CONFIG = {
  LST_SCALE: 30, S2_SCALE: 10, CLOUD_COVER_THRESHOLD: 20,
  NDVI_UGS_THRESHOLD: 0.4, WATER_MNDWI_THRESHOLD: 0,
  // Caps per-run compute (RF/GTB training, GLCM textures, stratified sampling,
  // percentile/histogram reducers) which all run under the App owner's EE quota
  // regardless of who clicks the button - see project notes on Apps quota isolation.
  MAX_ROI_AREA_KM2: 5
};
var landsat8_C2L2 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2');
var landsat9_C2L2 = ee.ImageCollection('LANDSAT/LC09/C02/T1_L2');
var sentinel2_L2A = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED');
var dem = ee.Image("USGS/SRTMGL1_003").select('elevation');
// --- Helper Functions ---
function maskL8L9Clouds(image) {
  var qa = image.select('QA_PIXEL');
  var mask = qa.bitwiseAnd(1 << 3).eq(0).and(qa.bitwiseAnd(1 << 4).eq(0)).and(qa.bitwiseAnd(1 << 2).eq(0));
  return image.updateMask(mask).select("SR_B.*", "ST_B.*").copyProperties(image, ["system:time_start"]);
}

function maskS2Clouds(image) {
  var qa = image.select('QA60');
  var scl = image.select('SCL');
  var mask = qa.bitwiseAnd(1 << 10).eq(0).and(qa.bitwiseAnd(1 << 11).eq(0)).and(scl.neq(3)).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10));
  return image.updateMask(mask).select('B.*').copyProperties(image, ['system:time_start']);
}

/**
 * Scene closest in time to targetDate, cloud cover breaking ties.
 * Mirrors get_closest_image() in LST_GEE_validation.py: in a GEE sort chain the
 * LAST sort is primary, so time distance dominates and cloud is the tie-break.
 * The cloud property differs by collection - Landsat exposes CLOUD_COVER,
 * Sentinel-2 CLOUDY_PIXEL_PERCENTAGE - so it is passed in rather than hardcoded.
 * (The Python helper sorts both on CLOUD_COVER, which is inert for S2; exact
 * date ties are effectively impossible, so results are unaffected.)
 */
function getClosestImage(collection, targetDate, cloudProp) {
  var withDist = collection.map(function (img) {
    return img.set('time_abs',
      ee.Date(img.get('system:time_start')).difference(targetDate, 'day').abs());
  });
  return ee.Image(withDist.sort(cloudProp).sort('time_abs').first());
}

function calculateS2Indices(image) {
  image = image.addBands(image.select('B.*').multiply(0.0001), null, true);
  var ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI');
  var ndbi = image.normalizedDifference(['B11', 'B8']).rename('NDBI');
  var mndwi = image.normalizedDifference(['B3', 'B11']).rename('MNDWI');
  var bsi = image.expression('((SWIR1 + RED) - (NIR + BLUE)) / ((SWIR1 + RED) + (NIR + BLUE))', { 'SWIR1': image.select('B11'), 'RED': image.select('B4'), 'NIR': image.select('B8'), 'BLUE': image.select('B2') }).rename('BSI');
  var evi = image.expression('2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))', { 'NIR': image.select('B8'), 'RED': image.select('B4'), 'BLUE': image.select('B2') }).rename('EVI');
  var albedo = image.expression('(0.2266 * BLUE) + (0.1236 * GREEN) + (0.1573 * RED) + (0.3417 * NIR) + (0.1170 * SWIR1) + (0.0338 * SWIR2)',
    {
      'BLUE': image.select('B2'),
      'GREEN': image.select('B3'),
      'RED': image.select('B4'),
      'NIR': image.select('B8'),
      'SWIR1': image.select('B11'),
      'SWIR2': image.select('B12')
    }
  ).rename('Albedo');
  // NDTI / NMDI - part of the validated 17-predictor set.
  var ndti = image.normalizedDifference(['B11', 'B12']).rename('NDTI');
  // NMDI denominator is guarded: B11-B12 can drive it through zero over water.
  var nmdiNum = image.select('B8').subtract(image.select('B11').subtract(image.select('B12')));
  var nmdiDen = image.select('B8').add(image.select('B11').subtract(image.select('B12')));
  var nmdi = nmdiNum.divide(nmdiDen.where(nmdiDen.abs().lt(0.005), 0.005)).rename('NMDI');
  return image.addBands([ndvi, ndbi, mndwi, bsi, evi, albedo, ndti, nmdi]);
}

function getLST(image) {
  var lstCelsius = image.select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15).rename('LST');
  return image.addBands(lstCelsius);
}

// --- Map Setup ---
leftMap.centerObject(ee.Geometry.Point(12.3889, 43.1122), 14);
var VisParams = { min: 30, max: 50, palette: ['cyan', 'green', 'yellow', 'red', 'brown'] };
var ResVisParams = { min: -3, max: 3, palette: ['#0000FF', '#7878FF', '#FFFFFF', '#FF7878', '#FF0000'] };
// --- Legend Functions ---
function createLstLegend(visParams) {
  var legend = ui.Panel({ style: { position: 'bottom-left', padding: '8px 15px', border: '1px solid grey' } });
  legend.add(ui.Label({ value: 'LST (°C)', style: { fontWeight: 'bold', fontSize: '14px', margin: '0 0 8px 0' } }));
  var makeRow = function (palColor, label) {
    var colorBox = ui.Label({ style: { backgroundColor: palColor, padding: '8px', margin: '0 0 4px 0' } });
    var description = ui.Label({ value: label, style: { margin: '0 0 4px 6px' } });
    return ui.Panel({ widgets: [colorBox, description], layout: ui.Panel.Layout.flow('horizontal') });
  };

  var palette = visParams.palette;
  var labels = ['≥ ' + visParams.max, ' ' + (visParams.min + (visParams.max - visParams.min) * 0.75).toFixed(1), ' ' + (visParams.min + (visParams.max - visParams.min) * 0.5).toFixed(1), ' ' + (visParams.min + (visParams.max - visParams.min) * 0.25).toFixed(1), '≤ ' + visParams.min];
  for (var i = 0; i < labels.length; i++) { legend.add(makeRow(palette[palette.length - 1 - i], labels[i])); }
  leftMap.add(legend);
}

function createResLegend(visParams) {
  var legend = ui.Panel({ style: { position: 'bottom-right', padding: '8px 15px', border: '1px solid grey' } });
  legend.add(ui.Label({ value: 'Residuals (°C)', style: { fontWeight: 'bold', fontSize: '14px', margin: '0 0 8px 0' } }));
  var makeRow = function (palColor, label) {
    var colorBox = ui.Label({ style: { backgroundColor: palColor, padding: '8px', margin: '0 0 4px 0' } });
    var description = ui.Label({ value: label, style: { margin: '0 0 4px 6px' } });
    return ui.Panel({ widgets: [colorBox, description], layout: ui.Panel.Layout.flow('horizontal') });
  };

  var palette = visParams.palette;
  var labels = ['≥ ' + visParams.max, ' ' + (visParams.min + (visParams.max - visParams.min) * 0.75).toFixed(1), ' ' + (visParams.min + (visParams.max - visParams.min) * 0.5).toFixed(1), ' ' + (visParams.min + (visParams.max - visParams.min) * 0.25).toFixed(1), '≤ ' + visParams.min];
  for (var i = 0; i < labels.length; i++) { legend.add(makeRow(palette[palette.length - 1 - i], labels[i])); }
  rightMap.add(legend);
}

createLstLegend(VisParams);
createResLegend(ResVisParams);

// =================================================================================
// SECTION 3: LOGIC FUNCTIONS (Analysis, Trend, Residuals)
// =================================================================================

function resetDownloadLabels() {
  // MODIFICA: Reset a stringa vuota
  [lbl30m, lblTrend, lblRes, lblFinal].forEach(function (l) { l.setValue('').setUrl(null).style().set({ color: 'gray', textDecoration: 'none' }); });
}

/**
 * Generates a detailed timestamp string: YYYY_MM_DD_HHmm
 * This ensures unique filenames even when running multiple tasks per day.
 */
function getTimestamp() {
  var now = new Date();
  var year = now.getFullYear();
  var month = ('0' + (now.getMonth() + 1)).slice(-2);
  var day = ('0' + now.getDate()).slice(-2);
  var hours = ('0' + now.getHours()).slice(-2);
  var minutes = ('0' + now.getMinutes()).slice(-2);

  return year + '_' + month + '_' + day + '_' + hours + minutes;
}

// --- Updated Link Generation with Timestamp ---
function generateLink(image, name, scale, labelWidget) {
  if (!image) {
    labelWidget.setValue('Error: Layer not generated yet').style().set({ color: 'red', fontWeight: 'bold' });
    return;
  }

  // Create name with spaces removed and timestamp added
  var baseName = name.replace(/[ +]/g, '_');
  var fullName = baseName + '_' + getTimestamp();

  labelWidget.setValue('Generating ' + name + ' link...').style().set('color', 'orange');

  image.clip(globalSubROI).getDownloadURL({
    name: fullName,
    scale: scale,
    region: globalSubROI,
    crs: globalCrs // Using our string variable from before
  }, function (url, err) {
    if (err) labelWidget.setValue('Error: ' + err).style().set('color', 'red');
    else {
      labelWidget.setValue('Click Here: ' + name).setUrl(url);
      labelWidget.style().set({ color: 'blue', fontWeight: 'bold', textDecoration: 'underline' });
    }
  });
}

// --- Updated Asset Export with Timestamp ---
// Disabled: asset export writes into the App owner's GEE account, which has
// no meaning for other visitors of a shared web app (they can't see/manage
// the resulting asset, and it burns the owner's quota on their behalf).
// function exportToAsset(image, name, scale) {
//   if (!image) {
//     downloadPanel.add(ui.Label('Error: Layer not generated yet - run the required step first.', { color: 'red', fontWeight: 'bold', fontSize: '11px' }));
//     return;
//   }
//
//   var baseName = name.replace(/[ +]/g, '_');
//   var fullName = baseName + '_' + getTimestamp();
//
//   downloadPanel.add(ui.Label('Task Created: ' + fullName + '. Check "Tasks" tab', { color: 'black', fontSize: '11px' }));
//
//   Export.image.toAsset({
//     image: image.clip(globalSubROI),
//     description: 'Export_' + fullName,
//     assetId: fullName,
//     region: globalSubROI,
//     scale: scale,
//     crs: globalCrs,
//     maxPixels: 1e13
//   });
// }


// Global Validation Function (ROBUST VERSION)
var validateModel = function (testingData, predBand, name, targetBand) {
  var validData = testingData.filter(ee.Filter.notNull([targetBand, predBand]));
  var n = validData.size();

  var val = validData.map(function (f) {
    var act = ee.Number(f.get(targetBand)), pred = ee.Number(f.get(predBand));
    var diff = pred.subtract(act);
    return f.set({ 'sq_err': diff.pow(2), 'abs_err': diff.abs(), 'diff': diff });
  });
  var r_mse = ee.Reducer.mean().setOutputs(['mse']), r_mae = ee.Reducer.mean().setOutputs(['mae']);
  var r_bias = ee.Reducer.mean().setOutputs(['bias']), r_ssRes = ee.Reducer.sum().setOutputs(['ssRes']);
  var combined = r_mse.combine({ reducer2: r_mae, sharedInputs: false }).combine({ reducer2: r_bias, sharedInputs: false }).combine({ reducer2: r_ssRes, sharedInputs: false });
  var stats = val.reduceColumns({ reducer: combined, selectors: ['sq_err', 'abs_err', 'diff', 'sq_err'] });

  var mse = ee.Number(ee.Algorithms.If(n.gt(0), stats.get('mse'), 0));
  var mae = ee.Number(ee.Algorithms.If(n.gt(0), stats.get('mae'), 0));
  var bias = ee.Number(ee.Algorithms.If(n.gt(0), stats.get('bias'), 0));
  var ssRes = ee.Number(ee.Algorithms.If(n.gt(0), stats.get('ssRes'), 0));
  var rmse = mse.sqrt();

  var obsStats = validData.reduceColumns({ reducer: ee.Reducer.variance(), selectors: [targetBand] });
  var varObs = ee.Number(ee.Algorithms.If(n.gt(1), obsStats.get('variance'), 0));
  var sdObs = varObs.sqrt();
  var ssTot = varObs.multiply(n.subtract(1));

  var r2 = ee.Algorithms.If(ssTot.gt(0), ee.Number(1).subtract(ssRes.divide(ssTot)), 0);
  var nrmse = ee.Algorithms.If(sdObs.gt(0), rmse.divide(sdObs), 0);
  return {
    name: name, rmse: rmse, mae: mae,
    bias: bias, r2: ee.Number(r2),
    nrmse: ee.Number(nrmse),
    count: n
  };
};

// --- 3.1 Start Analysis ---
var startAnalysis = function () {

  var subROI;
  var assetId = assetTextbox.getValue();

  if (assetId) {
    subROI = ee.FeatureCollection(assetId).geometry();
  } else {
    subROI = drawnGeometry;  // set by onDraw callback — plain JS variable, no API call
  }

  if (!subROI) {
    roiAreaLabel.setValue('ERROR: Draw ROI or Enter Asset ID!').style().set({ color: 'red', fontWeight: 'bold' });
    return;
  }

  // Gate on area before any heavy compute starts (see CONFIG.MAX_ROI_AREA_KM2).
  // maxError: 100m is plenty tight for a threshold check and keeps this cheap.
  subROI.area({ maxError: 100 }).divide(1e6).evaluate(function (areaKm2, err) {
    if (err) {
      roiAreaLabel.setValue('Error checking ROI area: ' + err).style().set({ color: 'red', fontWeight: 'bold' });
      return;
    }
    if (areaKm2 > CONFIG.MAX_ROI_AREA_KM2) {
      roiAreaLabel.setValue(
        'ROI is ' + areaKm2.toFixed(1) + ' km² — over the ' + CONFIG.MAX_ROI_AREA_KM2 +
        ' km² limit for this app. Draw a smaller area or use a smaller asset.'
      ).style().set({ color: 'red', fontWeight: 'bold' });
      return;
    }
    runAnalysis(subROI);
  });
};

var runAnalysis = function (subROI) {
  leftMap.layers().reset();
  rightMap.layers().reset();
  roiLayer.setShown(false);

  // Se è una geometria complessa da asset, non usiamo outline semplice o lo gestiamo diversamente
  // Per semplicità qui visualizziamo sempre il layer ROI
  var outline = ee.Image().byte().paint({ featureCollection: ee.FeatureCollection(subROI), color: 1, width: 3 });
  leftMap.addLayer(outline, { palette: '#FF0000' }, 'ROI Outline');
  // centerObject()'s auto-fit-to-bounds silently no-ops in this split-map
  // setup - fetch the centroid coordinates explicitly and call setCenter()
  // instead, which is a guaranteed viewport change. rightMap follows via
  // the linker. Zoom 14 comfortably frames the CONFIG.MAX_ROI_AREA_KM2 cap.
  subROI.centroid({ maxError: 100 }).coordinates().evaluate(function (coords, err) {
    if (err || !coords) return;
    leftMap.setCenter(coords[0], coords[1], 14);
  });

  resultsPanel.clear();
  residualResultsPanel.clear();
  distributionPanel.clear();  // stale from a previous ML Trend run - now out of date

  var startYear = parseInt(startYearTextbox.getValue()), endYear = parseInt(endYearTextbox.getValue());
  var summerStartMonth = parseInt(summerStartMonthTextbox.getValue());
  var startDay = parseInt(startDayTextbox.getValue());

  var summerEndMonth = parseInt(summerEndMonthTextbox.getValue());
  var endDay = parseInt(endDayTextbox.getValue());

  // DELETED: DENSITY_KERNEL_RADIUS logic

  rfPredictorBands = [];
  for (var key in featureCheckboxes) {
    if (featureCheckboxes[key].getValue()) rfPredictorBands.push(PREDICTOR_FEATURES[key].band);
  }

  // UPDATED: Removed 'neighborhoodMeanNDVI' from concatenation
  // We keep 'NDVI' in the list to calculate because it is needed for calcFVC later, regardless of whether it's selected as a predictor
  var bandsToCalculate = (['NDVI']).concat(rfPredictorBands).filter(function (item, pos) { return (['NDVI']).concat(rfPredictorBands).indexOf(item) == pos; });
  var targetBand = 'LST';

  var startDoyDate = ee.Date.fromYMD(2001, summerStartMonth, startDay);
  var endDoyDate = ee.Date.fromYMD(2001, summerEndMonth, endDay);
  var startDoy = startDoyDate.getRelative('day', 'year').add(1);
  var endDoy = endDoyDate.getRelative('day', 'year').add(1);
  // Filter: Years Range AND Day-Of-Year Range
  var dateFilter = ee.Filter.and(
    ee.Filter.calendarRange(startYear, endYear, 'year'),
    ee.Filter.dayOfYear(startDoy, endDoy)
  );
  var s2Filtered = sentinel2_L2A.filterBounds(subROI).filter(dateFilter)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', CONFIG.CLOUD_COVER_THRESHOLD))
    .map(maskS2Clouds).map(calculateS2Indices);
  var lsFiltered = landsat8_C2L2.merge(landsat9_C2L2).filterBounds(subROI).filter(dateFilter)
    .filter(ee.Filter.lt('CLOUD_COVER_LAND', CONFIG.CLOUD_COVER_THRESHOLD))
    .map(maskL8L9Clouds).map(getLST);

  var s2Composite, lstComposite;
  var rawTargetDate = targetDateTextbox.getValue();
  var wantSingle = (sceneModeSelect.getValue() === 'SINGLE');
  var useSingle = wantSingle && rawTargetDate && rawTargetDate.length > 0;

  if (wantSingle && !useSingle) {
    sceneInfoS2.setValue('Single-scene mode needs a target date (YYYY-MM-DD).').style().set('color', '#b35c00');
    sceneInfoLS.setValue('Falling back to median composite.').style().set('color', '#b35c00');
  }

  if (useSingle) {
    var targetDate = ee.Date(rawTargetDate);
    var s2Scene = getClosestImage(s2Filtered, targetDate, 'CLOUDY_PIXEL_PERCENTAGE');
    var lsScene = getClosestImage(lsFiltered, targetDate, 'CLOUD_COVER');
    s2Composite = s2Scene;
    lstComposite = lsScene;
    // The user must be told which scenes were actually used: after cloud
    // filtering the nearest available acquisition can be far from the request.
    sceneInfoS2.setValue('Resolving selected scenes...').style().set('color', '#444');
    sceneInfoLS.setValue('');
    ee.Dictionary({
      s2: s2Scene.date().format('YYYY-MM-dd'),
      ls: lsScene.date().format('YYYY-MM-dd'),
      s2Off: s2Scene.date().difference(targetDate, 'day').round(),
      lsOff: lsScene.date().difference(targetDate, 'day').round(),
      s2Cld: s2Scene.get('CLOUDY_PIXEL_PERCENTAGE'),
      lsCld: lsScene.get('CLOUD_COVER')
    }).evaluate(function (v, e) {
      if (e || !v) { sceneInfoS2.setValue('Could not resolve scene dates.').style().set('color', 'red'); return; }
      var s2c = (v.s2Cld === null || v.s2Cld === undefined) ? 'n/a' : Number(v.s2Cld).toFixed(1) + '%';
      var lsc = (v.lsCld === null || v.lsCld === undefined) ? 'n/a' : Number(v.lsCld).toFixed(1) + '%';
      sceneInfoS2.setValue('Sentinel-2 scene: ' + v.s2 + '  (' + v.s2Off + ' d from target, cloud ' + s2c + ')')
        .style().set('color', '#1a7f37');
      sceneInfoLS.setValue('Landsat scene: ' + v.ls + '  (' + v.lsOff + ' d from target, cloud ' + lsc + ')')
        .style().set('color', '#1a7f37');
    });
  } else {
    s2Composite = s2Filtered.median();
    lstComposite = lsFiltered.median();
    if (!wantSingle) {
      sceneInfoS2.setValue('Median composite over the selected date range.').style().set('color', '#444');
      sceneInfoLS.setValue('');
    }
  }
  var allFeatures = {
    'NDVI': s2Composite.select('NDVI'), 'NDBI': s2Composite.select('NDBI'), 'MNDWI': s2Composite.select('MNDWI'),
    'BSI': s2Composite.select('BSI'), 'EVI': s2Composite.select('EVI'), 'Albedo': s2Composite.select('Albedo'),
    'elevation': dem.clip(subROI), 'slope': ee.Terrain.slope(dem.clip(subROI)),
    'aspect_rad': ee.Terrain.aspect(dem.clip(subROI)).multiply(Math.PI / 180),
  };

  // UPDATED: Added raw Sentinel-2 10m bands to feature dictionary
  allFeatures['B2'] = s2Composite.select('B2');
  allFeatures['B3'] = s2Composite.select('B3');
  allFeatures['B4'] = s2Composite.select('B4');
  allFeatures['B8'] = s2Composite.select('B8');
  allFeatures['B11'] = s2Composite.select('B11');
  allFeatures['B12'] = s2Composite.select('B12');
  allFeatures['NDTI'] = s2Composite.select('NDTI');
  allFeatures['NMDI'] = s2Composite.select('NMDI');

  // Dynamic World class probabilities over the same window as the optical input.
  var dwCol = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
    .filterBounds(subROI).filter(dateFilter);
  var dwBands = ['trees', 'built', 'bare'];
  var dwImg = ee.Image(ee.Algorithms.If(
    dwCol.size().gt(0),
    dwCol.select(dwBands).mean(),
    ee.Image.constant([0, 0, 0]).rename(dwBands)));
  allFeatures['trees'] = dwImg.select('trees');
  allFeatures['built'] = dwImg.select('built');
  allFeatures['bare'] = dwImg.select('bare');

  // GLCM textures on a contrast-stretched greyscale composite, 7x7 window.
  // Ported from LST_GEE_validation.py so band values match the validation.
  var gray = s2Composite.expression('(0.3*NIR)+(0.59*R)+(0.11*G)', {
    'NIR': s2Composite.select('B8'),
    'R': s2Composite.select('B4'),
    'G': s2Composite.select('B3')
  }).rename('gray');
  var grayPerc = gray.reduceRegion({
    reducer: ee.Reducer.percentile([5, 95]),
    geometry: subROI, scale: 50, maxPixels: 1e9
  });
  var glcm = gray.unitScale(ee.Number(grayPerc.get('gray_p5')),
    ee.Number(grayPerc.get('gray_p95')))
    .multiply(255).toInt().glcmTexture({ size: 3 });
  allFeatures['Texture_Variance'] = glcm.select('gray_var');
  allFeatures['Texture_Contrast'] = glcm.select('gray_contrast');
  allFeatures['Texture_Dissimilarity'] = glcm.select('gray_diss');

  allFeatures.aspect_cos = allFeatures.aspect_rad.cos();
  allFeatures.aspect_sin = allFeatures.aspect_rad.sin();
  allFeatures.ugsMask = allFeatures.NDVI.gte(CONFIG.NDVI_UGS_THRESHOLD);
  allFeatures.waterMask = allFeatures.MNDWI.gte(CONFIG.WATER_MNDWI_THRESHOLD);

  // DELETED: Neighborhood NDVI calculation
  // allFeatures.neighborhoodMeanNDVI = allFeatures.NDVI.reduceNeighborhood({ reducer: ee.Reducer.mean(), kernel: ee.Kernel.circle(DENSITY_KERNEL_RADIUS, 'meters') });

  allFeatures.distToUGS = allFeatures.ugsMask.unmask(0).distance(ee.Kernel.euclidean(2000, 'meters'));
  allFeatures.distToWater = allFeatures.waterMask.unmask(0).distance(ee.Kernel.euclidean(2000, 'meters'));
  var featureList = [];
  bandsToCalculate.forEach(function (b) { if (allFeatures[b]) featureList.push(allFeatures[b].rename(b)); });

  // v2 FIX: keep S2 features at native 10m — do NOT reproject to 30m before sampling.
  // GEE computes the stack at the scale passed to stratifiedSample()
  // (CONFIG.LST_SCALE = 30m) from reduced-resolution versions of its inputs, which
  // approximates the mean of the 10m predictors over each Landsat pixel at lower
  // cost than an explicit average.
  // The old `reproject({scale:30})` call degraded S2 spatial information and made
  // training resolution inconsistent with 10m inference.
  var featureStack10m = ee.Image.cat(featureList).select(bandsToCalculate);
  globalFeatureStack10m = featureStack10m;

  // Training stack: S2 features (10m native) + LST target (30m).
  // No explicit reproject — GEE samples everything at CONFIG.LST_SCALE below.
  var featureStack = featureStack10m.addBands(lstComposite.select('LST'));

  leftMap.addLayer(lstComposite.select('LST').clip(subROI), VisParams, 'Observed LST (30m)');

  // Stratification classes derived directly from the 30m LST composite (not from
  // a previously reprojected stack). Sampled at CONFIG.LST_SCALE → Landsat grid.
  var lstClasses = lstComposite.select('LST')
    .where(lstComposite.select('LST').lt(25), 0)
    .where(lstComposite.select('LST').gte(25).and(lstComposite.select('LST').lt(30)), 1)
    .where(lstComposite.select('LST').gte(30).and(lstComposite.select('LST').lt(35)), 2)
    .where(lstComposite.select('LST').gte(35).and(lstComposite.select('LST').lt(40)), 3)
    .where(lstComposite.select('LST').gte(40), 4)
    .toInt()
    .rename('LST_class');
  var featureStackForSampling = featureStack.addBands(lstClasses);
  var trainingData = featureStackForSampling.stratifiedSample({
    numPoints: 1000,
    classBand: 'LST_class',
    region: subROI,
    scale: CONFIG.LST_SCALE,   // samples placed on the 30m Landsat grid
    seed: 12345,
    dropNulls: true,
    tileScale: 4,
    geometries: true
  });
  var trainingDataWithRandom = trainingData.randomColumn('random', 12345);
  var trainingSet = trainingDataWithRandom.filter(ee.Filter.lt('random', 0.7));
  var testingSet = trainingDataWithRandom.filter(ee.Filter.gte('random', 0.7));

  //var rfClassifier = ee.Classifier.smileRandomForest({numberOfTrees: 100, seed: 12345}).setOutputMode('REGRESSION').train({features: trainingSet, classProperty: targetBand, inputProperties: rfPredictorBands});
  //var rfMetrics = validateModel(testingSet.classify(holdoutClassifier), 'classification', 'Random Forest', targetBand);

  // RF or GTB selection
  var selectedModelType = modelSelect.getValue();
  var rawClassifier;

  if (selectedModelType === 'GTB') {
    // Configurazione Gradient Tree Boost
    // Hyperparameters match LST_GEE_validation.py so the published RF-vs-GTB
    // comparison describes this app. Do not change without re-validating.
    rawClassifier = ee.Classifier.smileGradientTreeBoost({
      numberOfTrees: 150,
      shrinkage: 0.05,
      samplingRate: 0.7,
      maxNodes: 256,
      loss: 'LeastAbsoluteDeviation',
      seed: 12345
    }).setOutputMode('REGRESSION');
  } else {
    // Configurazione Random Forest (Default)
    rawClassifier = ee.Classifier.smileRandomForest({
      numberOfTrees: 150,
      seed: 12345
    }).setOutputMode('REGRESSION');
  }

  // Two fits, deliberately. The 70/30 split yields an honest held-out accuracy
  // to show the user; the deployed model is refit on all samples, matching
  // LST_GEE_validation.py (which trains on the full stratified sample).
  // Serving the 70% model would give the user a weaker product than published.
  var holdoutClassifier = rawClassifier.train({
    features: trainingSet,
    classProperty: targetBand,
    inputProperties: rfPredictorBands
  });
  var rfClassifier = rawClassifier.train({
    features: trainingDataWithRandom,
    classProperty: targetBand,
    inputProperties: rfPredictorBands
  });

  // Accuracy is reported on the held-out 30%, never on the refit model.
  var modelName = (selectedModelType === 'GTB') ? 'Gradient Boost' : 'Random Forest';
  var rfMetrics = validateModel(testingSet.classify(holdoutClassifier), 'classification', modelName, targetBand);
  // ------------------------------------------------

  var createSimpleLinearModel = function (xVar, name) {
    var fit = trainingSet.reduceColumns({ reducer: ee.Reducer.linearFit(), selectors: [xVar, targetBand] });
    var val = testingSet.map(function (f) { return f.set(xVar + '_p', ee.Number(f.get(xVar)).multiply(ee.Number(fit.get('scale'))).add(ee.Number(fit.get('offset')))); });
    return validateModel(val, xVar + '_p', name, targetBand);
  };
  var distradMetrics = createSimpleLinearModel('NDVI', 'DisTrad');
  var ndviRange = trainingSet.reduceColumns({ reducer: ee.Reducer.minMax(), selectors: ['NDVI'] });
  var calcFVC = function (f) {
    return f.set('FVC', (ee.Number(f.get('NDVI')).subtract(ndviRange.get('min'))).divide(ee.Number(ndviRange.get('max')).subtract(ndviRange.get('min'))).clamp(0, 1).pow(2));
  };
  trainingSet = trainingSet.map(calcFVC); testingSet = testingSet.map(calcFVC);
  var tsharpMetrics = createSimpleLinearModel('FVC', 'TsHARP');

  // Display Results
  resultsPanel.clear();
  resultsPanel.add(ui.Label('Model Performance:', { fontWeight: 'bold', margin: '10px 0' }));
  [distradMetrics, tsharpMetrics, rfMetrics].forEach(function (m) {
    resultsPanel.add(ui.Label(m.name + ':', { fontWeight: 'bold', fontSize: '13px' }));
    var label = ui.Label('Calculating...'); resultsPanel.add(label);
    ee.List([m.rmse, m.mae, m.r2, m.bias, m.nrmse]).evaluate(function (v, e) {
      if (e) label.setValue('Error: ' + e).style().set('color', 'red');
      else label.setValue(' RMSE: ' + v[0].toFixed(3) + ' °C\n MAE:  ' + v[1].toFixed(3) + ' °C\n Bias: ' + v[3].toFixed(3) + ' °C\n NRMSE: ' + v[4].toFixed(3) + '\n R²:   ' + v[2].toFixed(3)).style().set({ whiteSpace: 'pre', fontFamily: 'monospace', fontSize: '12px' });

    });
  });

  // Feature Importance
  resultsPanel.add(ui.Label('ML Feature Importance:', { fontWeight: 'bold' }));
  ee.Dictionary(rfClassifier.explain().get('importance')).evaluate(function (imp) {
    if (!imp) return;
    var arr = []; for (var k in imp) arr.push({ n: REVERSE_FEATURES_MAP[k] || k, v: imp[k] });
    arr.sort(function (a, b) { return b.v - a.v; });
    var max = arr[0].v;
    var labels = arr.map(function (i) { return i.n }), values = arr.map(function (i) { return (i.v / max) * 100 });
    resultsPanel.add(ui.Chart.array.values(values, 0, labels).setChartType('ColumnChart').setOptions({ legend: { position: 'none' }, hAxis: { slantedText: true } }));
  });
  // Global Assignments for Next Steps
  globalTrainedModel = rfClassifier;
  globalS2Composite = s2Composite;

  //Extract the CRS definition as a string
  s2Composite.projection().crs().evaluate(function (crsText) { globalCrs = crsText; });

  globalSubROI = subROI;
  globalLst30m = lstComposite.select('LST');
  globalTestingSet = testingSet;
  // v2 FIX: apply the trained model to the 10m feature stack reprojected to 30m
  // so that pred30m and the observed LST are on the same grid for residual computation.
  // This is distinct from the 10m inference (globalPredicted10m) which runs on the
  // native 10m stack — the model is the same, only the input resolution differs.
  var pred30m = featureStack10m.select(rfPredictorBands)
    .reproject({ crs: lstComposite.projection().crs(), scale: CONFIG.LST_SCALE })
    .classify(rfClassifier)
    .rename('Predicted_LST');
  globalPred30m = pred30m;
  globalDifferenceMap = lstComposite.select('LST').subtract(pred30m).rename('Residuals');

  rightMap.addLayer(pred30m.clip(subROI), VisParams, 'Predicted LST (30m)');
  rightMap.addLayer(globalDifferenceMap.clip(subROI), ResVisParams, 'Prediction Error (30m)', false);

  resetDownloadLabels();
  // MODIFICA RICHIESTA: Rimossa la scritta "Analysis Complete."
};
// --- 3.2 Process Steps (Trend, Residuals, Correction) ---


// --- VERSIONE OTTIMIZZATA: Non ricalcola se esiste già ---

/**
 * Quantile calibration (QC): maps the prediction onto the Landsat LST
 * distribution through a 51-point percentile transfer function. Mirrors
 * apply_qc() in py_scripts/other_scripts/LST_GEE_validation.py so the published
 * validation figures describe what this application produces.
 *
 * Asynchronous by necessity: ee.Image.interpolate() needs the percentile values
 * client-side, and an Earth Engine app cannot use the blocking getInfo() the
 * Python version relies on. The calibrated image arrives via callback.
 */
var applyQC = function (predRaw, lst30m, region, callback) {
  var pcts = ee.List.sequence(0, 100, 2);          // p0, p2, ... p100
  var samples = predRaw.rename('pred')
    .addBands(lst30m.rename('LST'))
    .sample({
      region: region, scale: CONFIG.LST_SCALE, numPixels: 3000,
      seed: 12345, geometries: false
    });

  ee.Dictionary({
    pred: samples.reduceColumns(ee.Reducer.percentile(pcts), ['pred']),
    lst: samples.reduceColumns(ee.Reducer.percentile(pcts), ['LST'])
  }).evaluate(function (res, err) {
    if (err || !res) {
      callback(predRaw, false);
      return;
    }
    // Percentile keys sort lexically (p10 before p2), so step numerically rather
    // than iterating the returned dictionary.
    var xs = [], ys = [], prevX = null;
    for (var p = 0; p <= 100; p += 2) {
      var x = res.pred['p' + p], y = res.lst['p' + p];
      if (x === null || y === null || x === undefined || y === undefined) continue;
      // interpolate() requires strictly increasing x. Tree ensembles tie at the
      // mode of their output distribution, so duplicates must be dropped.
      if (prevX === null || x > prevX) { xs.push(x); ys.push(y); prevX = x; }
    }
    if (xs.length < 2) {
      callback(predRaw, false);
      return;
    }
    callback(predRaw.interpolate(xs, ys, 'clamp'), true);
  });
};

var generateRfTrend = function () {
  if (!globalTrainedModel) {
    trendStatusLabel.setValue('Error: Run Analysis first!').style().set({ color: 'red', fontWeight: 'bold' });
    return;
  }
  trendStatusLabel.setValue('Generating 10m ML Trend...').style().set({ color: '#444', fontWeight: 'normal' });
  var raw = globalFeatureStack10m.select(rfPredictorBands)
    .classify(globalTrainedModel).rename('LST_ML_Trend_10m');
  globalPredicted10m = raw;
  globalOutputLST = raw;          // fallback until QC resolves
  globalPredictedQC10m = null;
  rightMap.addLayer(raw.clip(globalSubROI), VisParams, '1. ML Trend (10m, raw)');

  if (!qcCheckbox.getValue()) {
    trendStatusLabel.setValue('10m ML Trend generated (QC disabled).').style().set({ color: '#1a7f37', fontWeight: 'bold' });
    resetDownloadLabels(); compareDistributions(); return;
  }

  trendStatusLabel.setValue('Applying quantile calibration...').style().set({ color: '#444', fontWeight: 'normal' });
  applyQC(raw, globalLst30m, globalSubROI, function (qcImg, applied) {
    if (!applied) {
      trendStatusLabel.setValue('10m ML Trend generated (QC unavailable).').style().set({ color: '#b35c00', fontWeight: 'bold' });
      resetDownloadLabels(); compareDistributions(); return;
    }
    globalPredictedQC10m = qcImg.rename('LST_ML_Trend_10m_QC');
    globalOutputLST = globalPredictedQC10m;
    rightMap.addLayer(globalPredictedQC10m.clip(globalSubROI), VisParams, '2. ML Trend (10m, QC)');
    trendStatusLabel.setValue('10m ML Trend generated and quantile-calibrated.').style().set({ color: '#1a7f37', fontWeight: 'bold' });
    resetDownloadLabels();
    compareDistributions();
  });
};

/**
 * Overlaid density histograms comparing the observed Landsat LST distribution
 * against the ML raw and (if available) QC-corrected outputs over globalSubROI.
 * Counts are normalised to relative frequency per distribution so the 30m
 * observed grid (fewer pixels) and 10m ML grids (9x more pixels) are shape-
 * comparable rather than count-comparable. Bin edges are shared across all
 * three histograms (same min/max/steps), so array lengths line up without
 * extra alignment logic.
 *
 * The bin range is data-driven (1st/99th percentile across all distributions
 * being compared, floored/ceiled to whole degrees) rather than a fixed
 * 15-55 degC span, so the chart fills its width instead of leaving the axis
 * mostly empty for ROIs with a narrower LST range. The 1-99 percentile (not
 * true min/max) keeps a handful of extreme outlier pixels (e.g. a single hot
 * roof) from stretching the axis. Bucket count is fixed (BUCKETS); bin width
 * adapts to the data range. All of this stays inside one lazy ee graph
 * resolved by the single dict.evaluate() call below - no extra round trip.
 */
var compareDistributions = function () {
  if (!globalLst30m || !globalPredicted10m || !globalSubROI) return;

  distributionPanel.clear();
  distributionPanel.add(ui.Label('Distribution Comparison', { fontWeight: 'bold', fontSize: '13px', margin: '10px 0 0 0' }));
  distributionPanel.add(ui.Label('Calculating...', { fontSize: '11px', color: 'gray' }));

  var BUCKETS = 30;
  var percentileRange = function (img, scale) {
    return img.rename('val').reduceRegion({
      reducer: ee.Reducer.percentile([1, 99]), geometry: globalSubROI, scale: scale,
      maxPixels: 1e9, tileScale: 4
    });
  };
  var rangeLST = percentileRange(globalLst30m, CONFIG.LST_SCALE);
  var rangeRaw = percentileRange(globalPredicted10m, CONFIG.S2_SCALE);
  var mins = [rangeLST.get('val_p1'), rangeRaw.get('val_p1')];
  var maxs = [rangeLST.get('val_p99'), rangeRaw.get('val_p99')];
  if (globalPredictedQC10m) {
    var rangeQC = percentileRange(globalPredictedQC10m, CONFIG.S2_SCALE);
    mins.push(rangeQC.get('val_p1'));
    maxs.push(rangeQC.get('val_p99'));
  }
  var overallMin = ee.Number(mins.reduce(function (a, b) { return ee.Number(a).min(b); })).floor();
  var overallMax = ee.Number(maxs.reduce(function (a, b) { return ee.Number(a).max(b); })).ceil();
  overallMax = overallMax.max(overallMin.add(1));  // guard against a degenerate zero-width range
  var histReducer = ee.Reducer.fixedHistogram(overallMin, overallMax, BUCKETS);

  var histLST = globalLst30m.rename('val').reduceRegion({
    reducer: histReducer, geometry: globalSubROI, scale: CONFIG.LST_SCALE,
    maxPixels: 1e9, tileScale: 4
  }).get('val');
  var histRaw = globalPredicted10m.rename('val').reduceRegion({
    reducer: histReducer, geometry: globalSubROI, scale: CONFIG.S2_SCALE,
    maxPixels: 1e9, tileScale: 4
  }).get('val');

  var dict = ee.Dictionary({ lst: histLST, raw: histRaw });
  if (globalPredictedQC10m) {
    dict = dict.set('qc', globalPredictedQC10m.rename('val').reduceRegion({
      reducer: histReducer, geometry: globalSubROI, scale: CONFIG.S2_SCALE,
      maxPixels: 1e9, tileScale: 4
    }).get('val'));
  }

  dict.evaluate(function (res, err) {
    if (err || !res || !res.lst || !res.raw) {
      distributionPanel.clear();
      distributionPanel.add(ui.Label('Distribution comparison unavailable.', { color: 'orange', fontSize: '11px' }));
      return;
    }
    var relFreq = function (histArr) {
      var counts = histArr.map(function (pair) { return pair[1]; });
      var total = counts.reduce(function (a, b) { return a + b; }, 0);
      return counts.map(function (c) { return total > 0 ? c / total : 0; });
    };
    var binWidth = res.lst.length > 1 ? (res.lst[1][0] - res.lst[0][0]) : 1;
    var binCenters = res.lst.map(function (pair) { return pair[0] + binWidth / 2; });
    var relLST = relFreq(res.lst);
    var relRaw = relFreq(res.raw);
    var relQC = res.qc ? relFreq(res.qc) : null;

    var seriesNames = ['Landsat LST (30m)', 'ML Raw (10m)'];
    if (relQC) seriesNames.push('ML QC (10m)');
    var dataRows = binCenters.map(function (x, i) {
      var row = [relLST[i], relRaw[i]];
      if (relQC) row.push(relQC[i]);
      return row;
    });

    distributionPanel.clear();
    distributionPanel.add(ui.Label('Distribution Comparison', { fontWeight: 'bold', fontSize: '13px', margin: '10px 0 0 0' }));
    var chart = ui.Chart.array.values(dataRows, 0, binCenters)
      .setChartType('LineChart')
      .setSeriesNames(seriesNames)
      .setOptions({
        title: 'LST Distribution Comparison',
        hAxis: { title: 'LST (°C)' },
        vAxis: { title: 'Relative Frequency' },
        pointSize: 0,
        lineWidth: 2,
        curveType: 'function',
        colors: relQC ? ['#1a73e8', '#e67c00', '#1a7f37'] : ['#1a73e8', '#e67c00']
      });
    distributionPanel.add(chart);
  });
};

// --- NEW UAV FUNCTION ---
var runUavValidation = function () {
  var assetId = uavAssetTextbox.getValue();
  var bandName = uavBandTextbox.getValue();

  if (!globalOutputLST) {
    uavStatusLabel.setValue('Error: Genera prima il "Final LST 10m"!').style().set({ color: 'red', fontWeight: 'bold' });
    return;
  }
  if (!assetId) {
    uavStatusLabel.setValue('Error: Inserisci un Asset ID valido.').style().set({ color: 'red', fontWeight: 'bold' });
    return;
  }

  uavStatusLabel.setValue('Validation in progress...').style().set({ color: 'purple', fontWeight: 'normal' });
  // 1. Carica l'immagine UAV
  var uavRaw = ee.Image(assetId).select([bandName], ['LST_UAV']);
  // Abbassiamo la risoluzione del drone per matchare la griglia Sentinel-2 (10m)
  var uavAggregated = uavRaw.reduceResolution({
    reducer: ee.Reducer.mean(),
    maxPixels: 65535
  }).reproject({
    crs: globalOutputLST.projection(),
    scale: 10
  });
  // 3. Prepara lo stack per il confronto
  var validationStack = globalOutputLST.select(0).rename('LST_Final_10m')
    .addBands(uavAggregated)
    .updateMask(uavAggregated.mask().and(globalOutputLST.mask()));
  // 4. Campionamento
  var uavGeometry = uavRaw.geometry();
  var sample = validationStack.sample({
    region: uavGeometry,
    scale: 10,
    numPixels: 5000,
    geometries: false
  });
  // 5. Calcolo Metriche
  var validated = validateModel(sample, 'LST_Final_10m', 'UAV Validation', 'LST_UAV');
  // 6. Output Risultati
  residualResultsPanel.add(ui.Label('--- UAV VALIDATION RESULTS ---', { fontWeight: 'bold', color: 'darkred', margin: '15px 0 5px 0' }));
  var label = ui.Label('Calculating UAV stats...');
  residualResultsPanel.add(label);

  ee.List([validated.rmse, validated.mae, validated.r2, validated.bias]).evaluate(function (v, e) {
    if (e) label.setValue('Error: ' + e);
    else {
      label.setValue(
        '  RMSE: ' + v[0].toFixed(3) + ' °C\n' +
        '  MAE:  ' + v[1].toFixed(3) + ' °C\n' +

        '  Bias: ' + v[3].toFixed(3) + ' °C\n' +
        '  R²:   ' + v[2].toFixed(3)
      ).style().set({ whiteSpace: 'pre', fontFamily: 'monospace', fontSize: '12px', color: 'darkred' });
    }
    uavStatusLabel.setValue('Validation complete.').style().set({ color: '#1a7f37', fontWeight: 'bold' });
  });
  // 7. Aggiungi layer alla mappa
  rightMap.centerObject(uavGeometry, 16);
  rightMap.addLayer(uavRaw, VisParams, 'UAV Raw LST (Native Res)');
  rightMap.addLayer(uavAggregated, VisParams, 'UAV Aggregated (10m)');

  // 8. Scatter Plot
  var chart = ui.Chart.feature.byFeature(sample, 'LST_UAV', ['LST_Final_10m'])
    .setChartType('ScatterChart')
    .setOptions({
      title: 'Satellite Downscaled (10m) vs UAV (Aggregated)',
      hAxis: { title: 'UAV LST (°C)' },
      vAxis: { title: 'Downscaled LST (°C)' },
      pointSize: 2,
      trendlines: {
        0: { showR2: true, visibleInLegend: true }
      }
    });
  residualResultsPanel.add(chart);
};
uavButton.onClick(runUavValidation);
// =================================================================================
// SECTION 4: UI ASSEMBLY (Add widgets to panels)
// =================================================================================

// Logo embedded as a data URL: ui.Label accepts only gstatic.com or data: image
// URLs, and an embedded image needs no Earth Engine asset or compute. The label
// draws the image at its native pixel size, so it is stored at 280x137, the
// size it occupies in the panel.
var LOGO_DATA_URL = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAARgAAACJCAMAAADAHdfsAAADAFBMVEX7+/tRlscyVpTqhSwsSokzaKZMh7rody42d7PlaCuXtETNNivHKSeIq0hpmUnt6uhupcrVRyw5icLZVys5grtNeKxMZplIjMLy59XiWCvneRfqhklckkhmm8WQt8/tlkx5o0n3t1DY5e3cZCqMqsjM2uX5xFSyxtXmeEfytnLw2c7vljbtt43KyauzxbTtp2/0ynDzqEyYtDjwyKzDGhhsiLCpxZLrx43VV007lcvHJhzVSBqous3pt7DlaBjXd2/K17RQiTrnlmt3s9Dz1rWovLbw0o/M1dY3YpxwlbpDXJHsycW8FxfiakWIqTj30nbZVhvbiIXbg3K31eaau5UkO3rQNht6pDvaZU/I1ZHOR0TEy9WvzOJGa6KZuGqhu0/iim9Qo9LzpzgaNHZ3pGjqqY4mQX3qghvPaGdkeqXaypdQikOivpFWkTuXwtseRYqHmLdsmzv2tzaUt7uuxW0ZPIHY4rviTCbjl4uhvHTkWRtUkb6Fq2QtXaHt8d7147rZ5MralJDCHCWTpry9IyneYhvOpZHkqaVbcp2Wx+HPlm67GCGirMPUuaWowVvNeTD70U6vBAqteFMWLWthdJ3fd1fZspXUqKONiYm70LTHXWLgW0HbnKAcZKYbVJvaklK7iWnYhTW9ai2Bj664MDe90Hu40Je90defwobCP0aMrYWSnsDcfoDUon6WYD6OUCnu3+F7vuF9o71qm2HifXbzkBlAfS5AT4M7fDT7zT4eZJ+nnJoAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABDI6dlAAABAHRSTlP//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////wAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA6zGddgAAFwlJREFUeNrtnYlbE8nWhzudnQQ6ISvBJBgSE0LGAAHZwiIw7CCIIAOioiPq6OAyesdlHNfZl3vvrPe7+/Lt+77+c985p6o73dlgfHyeexPyU5vuriJQr6dOnaquqhaEmmqqqaaaaqqppjKSYlOb8Xj89aNHj74GemtycuKx/8AziYei0Wgo9DoTkHnrrd6OjiOH2zp6Jw4qnUjcEQwGHQAmmn09iwaDFsPBHD7ceeFCZ9vEQaSi0wUJTDY+FZFUSX7/48kOANPZ3n75cvvBYhMLIRVd0BGKRUpk8U8ebtdf1usDgXDmoGBZcfh0AMYRj5TP559ItwcCZnOgOXUQsJwJ+kCOXZlKZCUeCoXi2ThrlEYnT0CzpPjdibQ+oNeb9VWPZiXoRixneKu0EgqipwH3m83G41NIZpJc72FolbjdpJrNYDXmqq5QkqPR5zM5VpipnHE4glCnHA4HgTka30QwvUcITGe7XnG8mWaoUMPNyeqtRTqwFh2zlpUQ+Rk6gEKsaZIk/+PeI4c7EQz63s5eVql6zcPmYeulKuWC5uILMUTAAk2FKxpXt9fCBJlMOBxu72znaKS0ddj6IFGNRhPTARcHudxdnQ+oUC0iOvGCzBOdneF2EBz07WlyL8nmYau1dajquMTR6VItWtHpsLkmgevVhYq12v42PaqdDjyUSVmtVte9KuMStfjcZC4Rh0IFTUbHXU6hiEyYHQLDY1ihkolh61JCqiYuQeASYv63UcctxkdgiMtmse9JKRZjxjaJKtHYg9al9erpXEo+i8lEBLAroLgX6CgxLtn/+7CozYRRevjbrG9uNqfx3pDLteSqFhccMQGXFeZd8kRWtBkXpj4tZgbpcFipTxDlUSCTdC0NOpPVwyWG5uJ26yiS4QedL4jpUz9LCv4PP1UKm0Pkh86A2UwHc7PVbLWmiMxgdZCRTBaLCd2uw+0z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';
mainPanel.add(ui.Label({
  value: 'GeoLST-ML',
  imageUrl: LOGO_DATA_URL,
  style: { width: '280px', height: '137px', padding: '0', margin: '10px 0 10px 10px' }
}));

mainPanel.add(ui.Label({ value: 'Landsat LST Downscaler - Ver 1.5', style: { fontWeight: 'bold', fontSize: '20px', margin: '10px 0 10px 0' } }));
mainPanel.add(ui.Label({ value: 'This app trains machine learning and geostatistic models to downscale Landstat Land Surface Temperature (LST) using Sentinel 2, morphology, and distance data.', style: { fontSize: '12px' } }));
mainPanel.add(ui.Label({ value: '1. Define Study Area', style: { fontWeight: 'bold', fontSize: '16px', margin: '15px 0 5px 0' } }));
mainPanel.add(ui.Panel([drawRectangleButton, drawPolygonButton, clearButton], ui.Panel.Layout.flow('horizontal', true)));
mainPanel.add(roiAreaLabel);
resetRoiAreaLabel();  // idle-state default text; CONFIG is assigned by now (Section 2 already ran)
// MODIFICA RICHIESTA: Aggiunta UI Asset
mainPanel.add(ui.Label('Or Select Existing GEE Asset (FeatureCollection):', { fontSize: '12px', margin: '5px 0' }));
mainPanel.add(assetTextbox);

mainPanel.add(ui.Label({ value: '2. Set Analysis Parameters', style: { fontWeight: 'bold', fontSize: '16px', margin: '15px 0 5px 0' } }));
mainPanel.add(ui.Panel([ui.Label('Start Year:'), startYearTextbox, ui.Label('End Year:'), endYearTextbox], ui.Panel.Layout.flow('horizontal')));

mainPanel.add(ui.Panel([
  ui.Label('Start Month/Day:'),
  summerStartMonthTextbox,
  ui.Label('/'),
  startDayTextbox
], ui.Panel.Layout.flow('horizontal')));
mainPanel.add(ui.Panel([
  ui.Label('End Month/Day:'),
  summerEndMonthTextbox,
  ui.Label('/'),
  endDayTextbox
], ui.Panel.Layout.flow('horizontal')));

// DELETED: Neighborhood Radius UI row

mainPanel.add(ui.Label('Scene selection:', { fontSize: '12px', margin: '8px 0 2px 0' }));
mainPanel.add(sceneModeSelect);
mainPanel.add(ui.Panel([ui.Label('Target date:', { fontSize: '12px' }), targetDateTextbox],
  ui.Panel.Layout.flow('horizontal')));
mainPanel.add(sceneInfoS2);
mainPanel.add(sceneInfoLS);

mainPanel.add(ui.Label({ value: 'Select Predictor Features:', style: { fontWeight: 'normal', fontSize: '14px', margin: '15px 5 20px 10' } }));
mainPanel.add(featurePanel);
for (var key in featureCheckboxes) { featurePanel.add(featureCheckboxes[key]); }
mainPanel.add(ui.Label('Textural predictors (Tex) may improve 10m accuracy, but require more processing effort.',
  { fontSize: '11px', color: '#666', margin: '2px 0 4px 0' }));
mainPanel.add(configLabel);
mainPanel.add(resetFeaturesButton);
updateConfigLabel();

/*
mainPanel.add(ui.Label('3. Analysis and RF Downscaling', {fontWeight: 'bold', fontSize: '16px', margin: '15px 0 5px 0'}));
var runButton = ui.Button({ label: 'Run Analysis & Validation', style: { stretch: 'horizontal' }, onClick: startAnalysis });
mainPanel.add(runButton);
*/

mainPanel.add(ui.Label('3. Analysis and ML Downscaling', { fontWeight: 'bold', fontSize: '16px', margin: '15px 0 5px 0' }));

// Aggiungi il selettore del modello
mainPanel.add(ui.Label('Select Machine Learning Model:'));
mainPanel.add(modelSelect);

mainPanel.add(ui.Label('Main Analysis and Downscaling Steps:', { fontWeight: 'bold', fontSize: '13px', margin: '10px 0 5px 0' }));

var runButton = ui.Button({ label: 'Run Analysis & Validation', style: { stretch: 'horizontal', fontWeight: 'bold', color: 'darkgreen' }, onClick: startAnalysis });
mainPanel.add(runButton);

var rfTrendButton = ui.Button({
  label: 'Generate 10m ML Trend',
  onClick: generateRfTrend,
  style: { stretch: 'horizontal', fontWeight: 'bold', color: 'darkgreen' }
});
mainPanel.add(rfTrendButton);

mainPanel.add(residualPanel);
residualPanel.add(qcCheckbox);
residualPanel.add(ui.Label('Note: Generating 10m ML Trend may take long time, be patient!',
  { fontSize: '11px', color: 'red' }));
residualPanel.add(trendStatusLabel);

mainPanel.add(uavPanel);

// --- Section 5: Download (Optimized Layout) ---
mainPanel.add(ui.Label('5. Download', { fontWeight: 'bold', fontSize: '16px', margin: '15px 0 5px 0' }));

mainPanel.add(ui.Label('Note: 10m links are generated on the right panel',
  { fontSize: '11px', color: 'red', margin: '0 0 5px 10px' }));

// Shared style for compact buttons
var buttonStyle = { fontSize: '10px', margin: '4px', padding: '0' };

// 6.1 Browser Links Section
mainPanel.add(ui.Label('Generate Browser Links:', { fontSize: '12px', fontWeight: 'bold', margin: '5px 0 2px 0' }));
var dlButtonsPanel = ui.Panel({
  layout: ui.Panel.Layout.flow('horizontal', true),
  style: { margin: '0', padding: '0' } // Removes panel padding
});
mainPanel.add(dlButtonsPanel);

// Row 1 Buttons
dlButtonsPanel.add(ui.Button({ label: 'LST 30m', style: buttonStyle, onClick: function () { generateLink(globalLst30m, 'LST 30m', 30, lbl30m); } }));
dlButtonsPanel.add(ui.Button({ label: 'LST ML 10m', style: buttonStyle, onClick: function () { generateLink(globalPredicted10m, 'LST ML 10m', 10, lblTrend); } }));
dlButtonsPanel.add(ui.Button({ label: 'LST ML 10m QC', style: buttonStyle, onClick: function () { generateLink(globalPredictedQC10m, 'LST ML 10m QC', 10, lblFinal); } }));

// 6.2 GEE Assets Section
// Disabled: exports into the App owner's GEE account, which makes no sense
// for other visitors of a shared web app (see exportToAsset() above).
// mainPanel.add(ui.Label('Generate GEE Tasks (To Asset):', { fontSize: '12px', fontWeight: 'bold', margin: '10px 0 2px 0' }));
// var assetButtonsPanel = ui.Panel({ layout: ui.Panel.Layout.flow('horizontal', true), style: { margin: '0', padding: '0' } });
// mainPanel.add(assetButtonsPanel);
//
// // Row 2 Buttons (with darkgreen color)
// var assetButtonStyle = { fontSize: '10px', margin: '4px', padding: '0', color: 'darkgreen' };
//
// assetButtonsPanel.add(ui.Button({ label: 'LST 30m', style: assetButtonStyle, onClick: function () { exportToAsset(globalLst30m, 'LST 30m', 30); } }));
// assetButtonsPanel.add(ui.Button({ label: 'LST ML 10m', style: assetButtonStyle, onClick: function () { exportToAsset(globalPredicted10m, 'LST ML 10m', 10); } }));
// assetButtonsPanel.add(ui.Button({ label: 'LST ML 10m QC', style: assetButtonStyle, onClick: function () { exportToAsset(globalPredictedQC10m, 'LST ML 10m QC', 10); } }));

// Re-add labels to the output panel as per original logic
downloadPanel.add(lbl30m);
downloadPanel.add(lblTrend);
downloadPanel.add(lblRes);
downloadPanel.add(lblFinal);
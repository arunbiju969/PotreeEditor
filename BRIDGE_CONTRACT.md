# Python ↔ Browser Bridge Contract

_Mechanically generated 2026-12-05 from the current sources (P2#15). This is
the authoritative inventory of the cross-language surface: `app_window.py`
drives the viewport through `ViewerBridge.run_js` (viewer_bridge.py), and
`web/app.js` talks back through `postJSON`/`fetch` to the HTTP bridge._

## 1. HTTP endpoints (server.py)

| Kind | Paths |
|---|---|
| GET API (token-gated) | /api/status, /api/crowns |
| POST API (token-gated) | /api/select_polygon, /api/select_box, /api/pick_point, /api/stage_edit, /api/remove_staged_edit, /api/clear_staged_edits, /api/edit, /api/save_las, /api/get_all_points, /api/get_tree, /api/segment_tree, /api/event |
| Static mounts | / (index.html, token injected), /web/, /build/, /libs/, /resources/, /src/, /clouds/<alias>/ |

Auth: every `/api/*` call needs the `X-PotreeEdit-Token` header (injected
into index.html as `window.__POTREEEDIT_TOKEN__`); Origin/Host must be
loopback; file mounts are realpath-contained. Unknown POST → 404 JSON.

## 2. Python → JS (`window.*` targets called from app_window.py)

56 targets, all defined in web/app.js:

- `addStagedVisualPolygon`
- `applyTreeFilter`
- `clearAllStagedVisuals`
- `clearCrownPolygons`
- `clearSelection`
- `clearTrunkCylinder`
- `closeTreeOverlay`
- `crownTopDownView`
- `getRenderSettings`
- `hideTreeOverlay`
- `invalidateTreeCache`
- `listLayers`
- `loadCrownPolygonsFromServer`
- `loadPointCloudUrl`
- `openCrownMap`
- `reloadCurrentPointCloud`
- `removeLayer`
- `removeStagedVisualPolygon`
- `resetTreeFilter`
- `segmentTreeById`
- `setActiveLayer`
- `setActiveTool`
- `setAllLayersVisibility`
- `setBackground`
- `setColorAttribute`
- `setCrownPolygonsStyle`
- `setEDLEnabled`
- `setEDLOpacity`
- `setEDLRadius`
- `setEDLStrength`
- `setFullNeighbors`
- `setHighlightVisibility`
- `setLayerVisible`
- `setMinNodeSize`
- `setPointBudget`
- `setPointCloudVisibility`
- `setPointShape`
- `setPointSize`
- `setPointSizeType`
- `setRenderMode`
- `setSelectionVisibility`
- `setSplatQuality`
- `setStagedAllVisibility`
- `setStagedItemVisibility`
- `setTreeBBox`
- `setTreeColorMode`
- `setTreeFilterMode`
- `setTreeFilterSelection`
- `setTreePointSize`
- `showMainCloudContext`
- `showTreeOverlayContext`
- `showTrunkCircles`
- `showTrunkCylinder`
- `updateIndexingStatus`
- `viewAllPoints`
- `viewTreeById`

## 3. JS exports NOT called from Python (internal or dead surface)

25 exports. Internal-only ones are fine; the rest are candidates
for removal when app.js is next touched:

- `activeLayerName`
- `clearPickedPointHighlight`
- `clearTreeMeasure`
- `clearTrunkCircles`
- `currentTreeViewItc`
- `getIntersectionAt`
- `getRenderMode`
- `getStandTrees`
- `highlightPickedPoint`
- `isFullNeighbors`
- `isTreeFilterMode`
- `loadStagedVisuals`
- `prefetchTree`
- `refreshCrownMap`
- `setCrownPolygons`
- `setCrownPolygonsVisibility`
- `setLayerColorAttribute`
- `setLayerPointSize`
- `setTreeMeasure`
- `showToast`
- `toggleCrownMap`
- `toggleTreeFilterId`
- `treeBBoxEnabled`
- `viewer`
- `zoomToStagedEdit`

## 4. Top-level JS functions (not window.* exports)

67: `applyColorAttribute`, `applyMaterialSettings`, `bridgeHeaders`, `clearMeasure`, `clearPickedPointHighlight`, `clearSelection`, `createBasemapSource`, `createMeasureBadge`, `createMeasureMarker`, `crownColorForTreeId`, `crownElevationForRecord`, `disposeCrownPolygonsGroup`, `disposeGeometryNodes`, `disposeObject3D`, `elevationColorLUT`, `ensureCrownMapInitialized`, `extractAttr`, `finishPolygonSelection`, `fitCrownMapExtent`, `formatClassName`, `getAvailableAttributes`, `getClassificationColor`, `getIntersectionAt`, `getNeighborTreeColor`, `getPointShapeEnum`, `getPointSizeTypeEnum`, `getStandTreeList`, `getTreePointSize`, `handleMeasureClick`, `handleSelectionResult`, `hideTreeContext`, `highlightPickedPoint`, `hslToRgb`, `layerByName`, `layerInfo`, `layerNameFromUrl`, `layerStyle`, `listLayers`, `makeTextSprite`, `pickPointAt` …

## 5. Rules for new bridge calls

1. **Never interpolate untrusted strings** into `runJavaScript` — use
   `json.dumps(...)` for values (see the staged-edit sites).
2. Every new `/api/*` endpoint must be token-gated and listed in §1.
3. New `window.*` exports must be added to §2 or §3 here (regenerate with
   the script in docs/ or keep the lists honest by review).
4. Binary tree responses keep exact `Content-Length` (HTTP/1.1 keep-alive)
   and the wire format documented in `server.py::_send_tree_binary`.

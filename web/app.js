import * as THREE from '/libs/three.js/build/three.module.js';
import { Line2 } from '/libs/three.js/lines/Line2.js';
import { LineGeometry } from '/libs/three.js/lines/LineGeometry.js';
import { LineMaterial } from '/libs/three.js/lines/LineMaterial.js';

// Global state
let currentPointCloud = null;
let activeTool = 'nav'; // 'nav', 'polygon', 'box', 'inspect'
let activeSelectionMesh = null;
let currentSelectionStats = null;

// Layer registry.
//
// Potree has no separate layer manager: viewer.scene.pointclouds IS the list (Scene.js
// addPointCloud pushes, sidebar.js walks it for one row per cloud, and deleting a cloud
// is a splice plus a remove from the three.js graph).  Per-layer state lives on the
// cloud itself -- pc.visible for the eye, pc.material.activeAttributeName and
// pointSize for appearance -- so a layer is a cloud plus its own material, not a
// parallel data structure.  Names are the key, the way LoadProject.js reuses clouds by
// name, which means removing a layer can never shift another layer's identity.
//
// "Active" is the one thing potree never had: its picking code reaches for
// scene.pointclouds[0] (viewer.js), while our edits, picks and saves go through the
// layer the user selected.
let activeLayerName = null;

function uniqueLayerName(base) {
    const taken = new Set(viewer.scene.pointclouds.map(pc => pc.name));
    const stem = base || ('cloud_' + (viewer.scene.pointclouds.length + 1));
    let name = stem;
    for (let i = 2; taken.has(name); i++) name = stem + '_' + i;
    return name;
}

// Name a layer after the thing the user actually opened.  Potree's own name comes from
// the cloud's metadata, and the converter writes that generically, so the URL wins:
// for a converted cloud it is the folder (the entry file is dropped), for COPC/LAS it is
// the file name with its extension removed.  This is the key the layer rows carry, so it
// stays put even when another layer is removed.
function layerNameFromUrl(url) {
    // Strip the query before decoding, then treat everything else as path: these URLs
    // never carry a fragment, and the folder names do contain '#' (clipped_Area#1_...),
    // so splitting on '#' before decoding would truncate the real name.
    const decoded = decodeURIComponent(String(url || '').split('?')[0]);
    const parts = decoded.split('/').filter(Boolean);
    let base = parts.pop() || '';
    if (/^(metadata\.json|cloud\.js)$/i.test(base)) base = parts.pop() || '';
    return base.replace(/\.copc\.laz$/i, '')
               .replace(/\.(laz|las|json|js|txt)$/i, '');
}

function layerByName(name) {
    return viewer.scene.pointclouds.find(pc => pc.name === name) || null;
}

function getAvailableAttributes(pc) {
    if (!pc || !pc.getAttributes) return ['elevation', 'rgba', 'classification', 'intensity'];
    const attrs = pc.getAttributes();
    if (!attrs || !attrs.attributes) return ['elevation', 'rgba', 'classification', 'intensity'];
    const rawAttrs = attrs.attributes.map(a => a.name);
    const result = [];

    // Standard spatial & visual channels
    result.push('elevation');
    if (rawAttrs.some(a => ['rgba', 'rgb', 'color'].includes(a))) {
        result.push('rgba');
    }

    // Include every scalar dimension present in the point cloud
    for (const a of rawAttrs) {
        if (['position', 'POSITION_CARTESIAN', 'rgba', 'rgb', 'color'].includes(a)) continue;
        result.push(a);
        if (a === 'intensity') {
            result.push('intensity gradient');
        }
    }

    return result;
}

// ---------------------------------------------------------------------------
// Viridis 12-step color palette matching the forestry single-tree view
// ---------------------------------------------------------------------------
const VIRIDIS16 = [
    [68, 1, 84], [72, 36, 117], [65, 68, 135], [53, 95, 141],
    [42, 120, 142], [33, 145, 140], [34, 168, 132], [68, 190, 112],
    [122, 209, 81], [165, 220, 54], [210, 226, 27], [253, 231, 37]
];

const FORESTRY_VIRIDIS_GRADIENT = VIRIDIS16.map((rgb, idx) => [
    idx / (VIRIDIS16.length - 1),
    new THREE.Color(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255)
]);

// Categorical Tree-ID ramp. Uses golden-angle hues over a 330° window [45°-375°]
// strictly bypassing the brown/mud band [15°-45°].
// Stop 0 is rich earthy brown reserved for ground.
const FORESTRY_TREE_STOPS = 64;
const FORESTRY_GROUND_COLOR = new THREE.Color(0.48, 0.27, 0.14);
// --- Tree-ID palette: single source of truth (B11) -------------------------
// The vendored fork shader (potree/src/materials/shaders/pointcloud.vs,
// getStemcls/hsv2rgb_tree) colours the octree with HSV(hue, 0.88, 0.96); the
// overlays used to colour with HSL(hue, 0.88, 0.54) — a DIFFERENT colour
// model, so the same tree rendered two visibly different colours in the two
// views. The JS side now mirrors the shader's hsv2rgb_tree exactly and both
// paths share these constants. test_tree_palette.mjs asserts the equality.
const TREE_GOLDEN = 0.61803398875;
const TREE_HUE_BASE = 45.0;      // degrees; skips the brown band [15,45]
const TREE_HUE_RANGE = 330.0;    // degrees
const TREE_SAT = 0.88;           // HSV saturation (matches pointcloud.vs)
const TREE_VAL = 0.96;           // HSV value     (matches pointcloud.vs)
const TREE_GROUND_RGB = [0.48, 0.27, 0.14];  // rich earthy brown (both sides)

function treeHue(tid) {
    const t = ((tid * TREE_GOLDEN) % 1.0 + 1.0) % 1.0;
    return ((TREE_HUE_BASE + t * TREE_HUE_RANGE) % 360.0) / 360.0;
}

// Exact port of the fork shader's hsv2rgb_tree:
//   vec4 K = vec4(1.0, 2/3, 1/3, 3.0);
//   vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
//   return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
function hsv2rgbTree(h, s, v) {
    const K = [1.0, 2.0 / 3.0, 1.0 / 3.0];
    const out = [];
    for (let i = 0; i < 3; i++) {
        const p = Math.abs((((h + K[i]) % 1.0 + 1.0) % 1.0) * 6.0 - 3.0);
        const clamped = Math.min(1.0, Math.max(0.0, p - 1.0));
        out.push(v * (1.0 + (clamped - 1.0) * s));   // mix(1, clamped, s) * v
    }
    return out;
}

function treeColorRGB(tid) {
    if (tid <= 0) return TREE_GROUND_RGB.slice();
    return hsv2rgbTree(treeHue(tid), TREE_SAT, TREE_VAL);
}

const FORESTRY_TREE_GRADIENT = (() => {
    const stops = [];
    stops.push([0.0, FORESTRY_GROUND_COLOR]);
    for (let i = 1; i < FORESTRY_TREE_STOPS; i++) {
        const rgb = treeColorRGB(i);
        stops.push([i / FORESTRY_TREE_STOPS, new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2])]);
    }
    // Wrap the last band back to the first tree hue, closing the cycle
    stops.push([1.0, stops[1][1].clone()]);
    return stops;
})();

function treeAttrGradient(attrName) {
    const n = String(attrName || '').toLowerCase().replace(/[\s_-]/g, '');
    return ['itc', 'treeid', 'tree_id', 'tree'].includes(n)
        ? FORESTRY_TREE_GRADIENT
        : FORESTRY_VIRIDIS_GRADIENT;
}

if (typeof Potree !== 'undefined') {
    if (Potree.Gradients) {
        Potree.Gradients.VIRIDIS = FORESTRY_VIRIDIS_GRADIENT;
    }
    if (Potree.ClassificationScheme && Potree.ClassificationScheme.DEFAULT && Potree.ClassificationScheme.DEFAULT[2]) {
        Potree.ClassificationScheme.DEFAULT[2].color = [0.48, 0.27, 0.14, 1.0];
    }
}

function applyColorAttribute(pc, attr) {
    if (!pc || !pc.material) return;

    // Tree/ITC gets the vivid cyclic ramp; other scalar fields use forestry Viridis
    pc.material.gradient = treeAttrGradient(attr);
    pc.material.activeAttributeName = attr;

    if (pc.getAttribute && pc.material.setRange) {
        const attribute = pc.getAttribute(attr);
        if (attribute) {
            const currentRange = pc.material.getRange ? pc.material.getRange(attr) : null;
            const range = attribute.range || attribute.initialRange;
            if (Array.isArray(range) && range.length >= 2 && Number.isFinite(range[0]) && Number.isFinite(range[1])) {
                let [minVal, maxVal] = range;
                if (minVal === maxVal) maxVal = minVal + 1;
                if (!currentRange || (currentRange[0] === 0 && currentRange[1] === 0) || attr === 'semantic_pred') {
                    pc.material.setRange(attr, [minVal, maxVal]);
                }
            }
        }
    }
    if (pc.material.updateShaderSource) {
        pc.material.updateShaderSource();
    }
}

function layerInfo(pc) {
    if (!pc) return null;
    return {
        name: pc.name,
        visible: pc.visible !== false,
        active: pc.name === activeLayerName,
        colorAttribute: pc.material ? pc.material.activeAttributeName : null,
        // The per-layer style object is the source of truth for what the widgets wrote,
        // so size/shape/sizing round-trip through the layer list.
        pointSize: layerStyle(pc).pointSize,
        pointType: layerStyle(pc).pointType,
        pointSizeType: layerStyle(pc).pointSizeType,
        // PointCloudOctree exposes neither `potree.numPoints` nor `numPoints`
        // (the old read always yielded 0); the root geometry node carries the
        // hierarchy's total point count.
        points: (pc.potree && pc.potree.numPoints) || pc.numPoints
            || (pc.root && typeof pc.root.getNumPoints === 'function' ? pc.root.getNumPoints() : 0)
            || (pc.pcoGeometry && pc.pcoGeometry.metadata && pc.pcoGeometry.metadata.points)
            || 0,
        attributes: getAvailableAttributes(pc)
    };
}

function listLayers() {
    return viewer.scene.pointclouds.map(layerInfo);
}

// A PointCloudOctree is an Object3D whose GPU buffers live in the geometry
// nodes under pcoGeometry.root — it has no `pc.geometry`, so the old dispose
// guard in removeLayer could never fire and every remove/reload leaked the
// octree's vertex buffers. Walk the geometry-node tree and release them.
function disposeGeometryNodes(node) {
    if (!node) return;
    if (node.geometry && typeof node.geometry.dispose === 'function') {
        try { node.geometry.dispose(); } catch (e) {}
        node.geometry = null;
        node.loaded = false;
    }
    const kids = node.children
        ? (Array.isArray(node.children) ? node.children : Object.values(node.children))
        : [];
    for (const k of kids) {
        if (k) disposeGeometryNodes(k);
    }
}

function removeLayer(name) {
    const pc = layerByName(name);
    if (!pc) return listLayers();
    viewer.scene.scenePointCloud.remove(pc);
    const idx = viewer.scene.pointclouds.indexOf(pc);
    if (idx >= 0) viewer.scene.pointclouds.splice(idx, 1);
    disposeGeometryNodes(pc.pcoGeometry && pc.pcoGeometry.root);
    if (pc.material && typeof pc.material.dispose === 'function') {
        try { pc.material.dispose(); } catch (e) {}
    }
    if (currentPointCloud === pc) currentPointCloud = null;
    if (activeLayerName === name) {
        const next = viewer.scene.pointclouds[0];
        currentPointCloud = next || null;
        activeLayerName = next ? next.name : null;
    }
    viewer.render();
    return listLayers();
}

function setActiveLayer(name) {
    const pc = layerByName(name);
    if (!pc) return listLayers();
    currentPointCloud = pc;
    activeLayerName = pc.name;
    if (pc.material) viewerSettings.colorMode = pc.material.activeAttributeName;
    viewer.render();
    return listLayers();
}

function setLayerVisible(name, visible) {
    const pc = layerByName(name);
    if (!pc) return listLayers();
    pc.visible = !!visible;
    viewer.render();
    return listLayers();
}

function setLayerColorAttribute(name, attr) {
    const pc = layerByName(name);
    if (pc) applyColorAttribute(pc, attr);
    if (pc && pc === currentPointCloud) {
        viewerSettings.colorMode = attr;
        updateTreeColors();
    }
    viewer.render();
    return listLayers();
}

function setLayerPointSize(name, size) {
    const pc = layerByName(name);
    if (pc) {
        layerStyle(pc).pointSize = Number(size);
        applyMaterialSettings(pc);
    }
    viewer.render();
    return listLayers();
}

// Optimistic Visual Staging Storage (edit.id -> THREE.Group)
const stagedVisuals = new Map();

// Viewer Settings State
const viewerSettings = {
    pointType: 'SQUARE',         // 'SQUARE', 'CIRCLE', 'PARABOLOID'
    pointSizeType: 'ADAPTIVE',   // 'ADAPTIVE', 'FIXED', 'ATTENUATED'
    pointSize: 1.0,
    splatQuality: 'standard',   // 'standard', 'hq'
    pointBudget: 2_500_000,
    minNodeSize: 10,
    edlEnabled: true,
    edlRadius: 1.4,
    edlStrength: 1.0,
    edlOpacity: 1.0,
    background: 'black',
    colorMode: 'rgba'
};

// Initialize Potree Viewer
const renderArea = document.getElementById('potree_render_area');
const viewer = new Potree.Viewer(renderArea);
window.viewer = viewer;

// Dedicated 3D Editor Overlay Scene (rendered on top of point clouds and EDL passes)
const overlayScene = new THREE.Scene();
overlayScene.name = 'potree_editor_overlay_scene';

// Potree's octree camera carries a frustum tailored to the octree's bounding
// box (aspect/plane skew). Rendering the overlay with a pose-synced camera of
// the canvas aspect makes world positions project symmetrically — the tree
// view lands dead-centre with plain lookAt math.
const overlayCamP = new THREE.PerspectiveCamera(60, 1, 0.05, 2e6);
const overlayCamO = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.05, 2e6);

// Near-plane floor (5cm) so points never clip when close up — but do NOT
// clamp an adaptive near plane back down to 0.05: the fork's viewer fix
// raises near with the octree scale, and overriding it every frame gives a
// 0.05:2e6 depth range that z-fights at distance.
const _scratchUp = new THREE.Vector3();
const _scratchBadge = new THREE.Vector3();
const _scratchPole = new THREE.Vector3();
viewer.addEventListener('update', () => {
    const cam = viewer.scene.getActiveCamera();
    if (cam && (cam.near <= 0 || isNaN(cam.near))) {
        cam.near = 0.05;
        cam.updateProjectionMatrix();
    }
});

viewer.addEventListener('render.pass.perspective_overlay', () => {
    const camera = viewer.scene.getActiveCamera();
    if (camera && overlayScene.children.length > 0) {
        const canvas = viewer.renderer.domElement;
        let cam2;
        if (camera.isOrthographicCamera) {
            overlayCamO.left = camera.left; overlayCamO.right = camera.right;
            overlayCamO.top = camera.top;   overlayCamO.bottom = camera.bottom;
            overlayCamO.zoom = camera.zoom; overlayCamO.near = 0.05;
            overlayCamO.far = camera.far;
            cam2 = overlayCamO;
        } else {
            overlayCamP.fov = camera.fov;
            overlayCamP.aspect = canvas.clientHeight > 0 ? canvas.clientWidth / canvas.clientHeight : 1;
            overlayCamP.near = 0.05;
            overlayCamP.far = Math.max(camera.far, 10000);
            overlayCamP.zoom = camera.zoom;
            cam2 = overlayCamP;
        }
        cam2.position.copy(camera.position);
        cam2.quaternion.copy(camera.quaternion);
        cam2.updateProjectionMatrix();
        cam2.updateMatrixWorld(true);
        viewer.renderer.render(overlayScene, cam2);
    }
});

viewer.setEDLEnabled(viewerSettings.edlEnabled);
viewer.setEDLRadius(viewerSettings.edlRadius);
viewer.setEDLStrength(viewerSettings.edlStrength);
viewer.setEDLOpacity(viewerSettings.edlOpacity);
viewer.setFOV(60);
viewer.setPointBudget(viewerSettings.pointBudget);
viewer.setMinNodeSize(viewerSettings.minNodeSize);
viewer.setBackground(viewerSettings.background);

// UI Elements
const toastMsg = document.getElementById('toastMsg');
const selectionBanner = document.getElementById('selectionBanner');
const selectionSummary = document.getElementById('selectionSummary');
const btnQuickNoise = document.getElementById('btnQuickNoise');
const btnQuickAssignTree = document.getElementById('btnQuickAssignTree');
const quickTreeIdInput = document.getElementById('quickTreeIdInput');
const inspectCard = document.getElementById('inspectCard');
const closeInspect = document.getElementById('closeInspect');

let toastTimer = null;
function showToast(text, duration = 3000) {
    if (!toastMsg) return;
    if (toastTimer) clearTimeout(toastTimer);
    toastMsg.textContent = text;
    toastMsg.style.display = 'block';
    toastTimer = setTimeout(() => {
        toastMsg.style.display = 'none';
    }, duration);
}
window.showToast = showToast;

let isIndexingActive = false;
let indexingHideTimer = null;

window.updateIndexingStatus = function(data) {
    if (!data) return;
    const badge = document.getElementById('indexingBadge');
    const icon = document.getElementById('indexingBadgeIcon');
    const text = document.getElementById('indexingBadgeText');
    const bar = document.getElementById('indexingBadgeBar');
    const prog = document.getElementById('indexingBadgeProgress');
    if (!badge || !text) return;

    if (indexingHideTimer) {
        clearTimeout(indexingHideTimer);
        indexingHideTimer = null;
    }

    const type = data.type;
    if (type === 'started' || type === 'progress') {
        isIndexingActive = true;
        badge.style.display = 'flex';
        badge.style.borderColor = '#0284c7';
        badge.style.color = '#38bdf8';
        if (icon) icon.textContent = data.stage === 'trees' ? '🌲' : '⚡';
        text.textContent = data.msg || 'Automatic Background Indexing...';
        if (bar && prog && data.percent !== undefined) {
            bar.style.display = 'block';
            prog.style.width = Math.min(100, Math.max(0, data.percent)) + '%';
        }
    } else if (type === 'completed' || type === 'ready') {
        isIndexingActive = false;
        badge.style.display = 'flex';
        badge.style.borderColor = '#059669';
        badge.style.color = '#34d399';
        if (icon) icon.textContent = '✓';
        text.textContent = data.msg || 'Spatial index ready';
        if (bar) bar.style.display = 'none';
        indexingHideTimer = setTimeout(() => {
            badge.style.display = 'none';
        }, 8000);
    } else if (type === 'error') {
        isIndexingActive = false;
        badge.style.display = 'flex';
        badge.style.borderColor = '#dc2626';
        badge.style.color = '#f87171';
        if (icon) icon.textContent = '⚠';
        text.textContent = 'Streaming Fallback Active';
        if (bar) bar.style.display = 'none';
    }
};

// Single POST helper: awaits, checks res.ok, throws with the endpoint name.
// The bridge requires the per-session token (injected into index.html by the
// Python server) on every /api/* call — see server.py HybridRequestHandler.
function bridgeHeaders(extra) {
    return Object.assign({ 'X-PotreeEdit-Token': window.__POTREEEDIT_TOKEN__ || '' }, extra || {});
}

async function postJSON(url, body) {
    const res = await fetch(url, {
        method: 'POST',
        headers: bridgeHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(body)
    });
    if (!res.ok) {
        throw new Error(`${url} -> HTTP ${res.status}`);
    }
    return res.json();
}

// ---------------------------------------------------------------------------
// Tool Activation API (Invoked from native PyQt6 Ribbon Bar)
// ---------------------------------------------------------------------------
window.setActiveTool = function(tool) {
    activeTool = tool;
    if (tool !== 'measure') {
        if (typeof measureOn !== 'undefined' && measureOn) {
            measureOn = false;
            const hud = document.getElementById('measureHud');
            if (hud) hud.style.display = 'none';
            if (typeof clearMeasure === 'function') clearMeasure();
        }
    }
    if (tool === 'nav') {
        renderArea.style.cursor = 'default';
        showToast('Navigation Mode: Orbit / Pan');
    } else if (tool === 'polygon') {
        renderArea.style.cursor = 'crosshair';
        startPolygonSelection();
    } else if (tool === 'box') {
        renderArea.style.cursor = 'crosshair';
        startBoxSelection();
    } else if (tool === 'inspect') {
        renderArea.style.cursor = 'crosshair';
        showToast('Pick Point Mode: Ctrl+Click any point in the cloud to inspect and highlight');
    } else if (tool === 'measure') {
        renderArea.style.cursor = 'crosshair';
        if (window.setTreeMeasure) window.setTreeMeasure(true);
        showToast('Measure Tool: Ctrl+Click two points to measure distance');
    }
};

// ---------------------------------------------------------------------------
// Helpers for Potree Material & Quality Settings
// ---------------------------------------------------------------------------
function getPointShapeEnum(name) {
    if (typeof name === 'number') return name;
    const str = String(name || '').toUpperCase();
    if (str === 'CIRCLE') return Potree.PointShape.CIRCLE;
    if (str === 'PARABOLOID') return Potree.PointShape.PARABOLOID;
    return Potree.PointShape.SQUARE;
}

function getPointSizeTypeEnum(name) {
    if (typeof name === 'number') return name;
    const str = String(name || '').toUpperCase();
    if (str === 'FIXED') return Potree.PointSizeType.FIXED;
    if (str === 'ATTENUATED') return Potree.PointSizeType.ATTENUATED;
    return Potree.PointSizeType.ADAPTIVE;
}

// Per-layer render style.  Size, shape and sizing mode are per-material properties in
// potree, so each cloud carries its own; viewerSettings holds the style a newly opened
// layer starts from.  Names (SQUARE / ADAPTIVE / ...) are stored rather than enum
// values, so the Qt widgets read back exactly what they wrote -- potree's enums have no
// reverse mapping.  potree 2.0 also keeps the size in material.size (the uniforms.size
// value); it has accessors for pointSizeType but no material.pointSize, so writing
// material.pointSize would silently do nothing.
function layerStyle(pc) {
    if (!pc) return viewerSettings;
    if (!pc.userData) pc.userData = {};
    if (!pc.userData.potreeEditorStyle) {
        pc.userData.potreeEditorStyle = {
            pointType: viewerSettings.pointType,
            pointSizeType: viewerSettings.pointSizeType,
            pointSize: viewerSettings.pointSize
        };
    }
    return pc.userData.potreeEditorStyle;
}

function applyMaterialSettings(pc = currentPointCloud) {
    if (!pc || !pc.material) return;
    const mat = pc.material;
    const style = layerStyle(pc);
    mat.shape = getPointShapeEnum(style.pointType);
    mat.pointSizeType = getPointSizeTypeEnum(style.pointSizeType);
    mat.size = Number(style.pointSize);
    if (typeof FORESTRY_VIRIDIS_GRADIENT !== 'undefined' && FORESTRY_VIRIDIS_GRADIENT) {
        mat.gradient = treeAttrGradient(mat.activeAttributeName);
    }
}

function updateAllPointClouds() {
    if (viewer.scene && viewer.scene.pointclouds) {
        viewer.scene.pointclouds.forEach(applyMaterialSettings);
    }
}

// ---------------------------------------------------------------------------
// Point Cloud Loading
// ---------------------------------------------------------------------------
window.loadPointCloudUrl = async function(url, displayName) {
    console.log('[PotreeHybrid] Loading point cloud:', url);
    showToast('Loading point cloud: ' + url.split('/').pop());

    try {
        const e = await Potree.loadPointCloud(url);
        const pc = e.pointcloud;

        // Register as another layer rather than replacing whatever is open.  Potree's
        // scene list is already the layer manager, so clouds coexist; the new one
        // becomes active and keeps its own material, visibility and point size.
        // Every cloud is mounted under a hashed alias (cloud_25662), so the URL alone
        // carries nothing readable; Python passes the folder or file the user picked.
        const wanted = String(displayName || '').replace(/^.*[\\/]/, '')
                           .replace(/\.copc\.laz$/i, '').replace(/\.(laz|las|json|js|txt)$/i, '');
        pc.name = uniqueLayerName(wanted || layerNameFromUrl(url) || pc.name);
        currentPointCloud = pc;
        activeLayerName = pc.name;

        // Apply all configured material settings
        applyMaterialSettings(pc);

        const hasRGBA = pc.getAttributes().attributes.some(a => a.name === 'rgba');
        if (hasRGBA && viewerSettings.colorMode === 'rgba') {
            applyColorAttribute(pc, 'rgba');
        } else if (viewerSettings.colorMode) {
            applyColorAttribute(pc, viewerSettings.colorMode);
        } else {
            applyColorAttribute(pc, 'color');
        }

        viewer.scene.addPointCloud(pc);
        viewer.zoomTo(pc);

        showToast('Point cloud loaded successfully!');
        return true;
    } catch (err) {
        console.error('[PotreeHybrid] Load error:', err);
        showToast('Error loading point cloud: ' + err.message, 5000);
        return false;
    }
};

window.reloadCurrentPointCloud = async function() {
    if (!currentPointCloud) return;
    const name = currentPointCloud.name;
    const url = currentPointCloud.url || (currentPointCloud.pcoGeometry && currentPointCloud.pcoGeometry.url);
    if (!url) return;
    console.log('[PotreeHybrid] Reloading active point cloud layer:', name);
    removeLayer(name);
    // The old code stripped the query ("byte-identical refetch") which made
    // cache-busting impossible; the server also sends no-store for /clouds/,
    // but a fresh token is defense-in-depth against any intermediary cache.
    const sep = url.includes('?') ? '&' : '?';
    const bustedUrl = `${url}${sep}_r=${Date.now()}`;
    await window.loadPointCloudUrl(bustedUrl, name);
};

// ---------------------------------------------------------------------------
// 3D Billboard Sprite Label Generator
// ---------------------------------------------------------------------------
function makeTextSprite(message, colorStr) {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');

    // Background pill container
    ctx.fillStyle = 'rgba(15, 23, 42, 0.90)';
    if (ctx.roundRect) {
        ctx.roundRect(4, 4, 248, 56, 10);
    } else {
        ctx.rect(4, 4, 248, 56);
    }
    ctx.fill();

    // Colored border
    ctx.strokeStyle = colorStr || '#10b981';
    ctx.lineWidth = 4;
    if (ctx.roundRect) {
        ctx.roundRect(4, 4, 248, 56, 10);
    } else {
        ctx.rect(4, 4, 248, 56);
    }
    ctx.stroke();

    // High-contrast clean typography
    ctx.font = 'bold 22px system-ui, -apple-system, sans-serif';
    ctx.fillStyle = '#f8fafc';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(message, 128, 32);

    const texture = new THREE.CanvasTexture(canvas);
    texture.minFilter = THREE.LinearFilter;
    const spriteMaterial = new THREE.SpriteMaterial({ map: texture, depthTest: false });
    const sprite = new THREE.Sprite(spriteMaterial);
    sprite.scale.set(7.0, 1.75, 1.0);
    sprite.renderOrder = 1002;
    return sprite;
}

// ---------------------------------------------------------------------------
// Optimistic Visual Staging Management API
// ---------------------------------------------------------------------------
window.addStagedVisualPolygon = (edit) => {
    if (!edit || !edit.id) return;
    if (stagedVisuals.has(edit.id)) {
        window.removeStagedVisualPolygon(edit.id);
    }

    const group = new THREE.Group();
    const hexColor = parseInt((edit.color || '#10b981').replace('#', '0x'), 16);

    let pts = [];
    if (edit.points_3d && edit.points_3d.length >= 3) {
        pts = edit.points_3d.map(p => new THREE.Vector3(p[0], p[1], p[2]));
    } else if (edit.coords && edit.coords.length >= 3) {
        const sceneZ = viewer.scene.view.position.z || 0;
        pts = edit.coords.map(c => new THREE.Vector3(c[0], c[1], sceneZ));
    } else {
        return;
    }

    // Closed boundary loop
    const geom = new THREE.BufferGeometry().setFromPoints(pts);
    const lineMat = new THREE.LineBasicMaterial({
        color: hexColor,
        linewidth: 3,
        depthTest: false
    });
    const line = new THREE.LineLoop(geom, lineMat);
    line.renderOrder = 1000;
    group.add(line);

    // Glowing corner vertex nodes
    const ptMat = new THREE.PointsMaterial({
        color: hexColor,
        size: 7,
        sizeAttenuation: false,
        depthTest: false
    });
    const vertexPoints = new THREE.Points(geom, ptMat);
    vertexPoints.renderOrder = 1001;
    group.add(vertexPoints);

    // Centroid and floating 3D label
    let sumX = 0, sumY = 0, sumZ = 0, maxZ = -Infinity;
    for (const p of pts) {
        sumX += p.x;
        sumY += p.y;
        sumZ += p.z;
        if (p.z > maxZ) maxZ = p.z;
    }
    const cx = sumX / pts.length;
    const cy = sumY / pts.length;
    const cz = (maxZ > -100000) ? maxZ + 1.5 : (sumZ / pts.length) + 1.5;

    const sprite = makeTextSprite(edit.label || 'Staged Edit', edit.color || '#10b981');
    sprite.position.set(cx, cy, cz);
    group.add(sprite);

    overlayScene.add(group);
    stagedVisuals.set(edit.id, group);
};

window.removeStagedVisualPolygon = (editId) => {
    if (!stagedVisuals.has(editId)) return;
    const group = stagedVisuals.get(editId);
    overlayScene.remove(group);
    group.traverse(child => {
        if (child.geometry) child.geometry.dispose();
        if (child.material) {
            if (child.material.map) child.material.map.dispose();
            child.material.dispose();
        }
    });
    stagedVisuals.delete(editId);
};

window.clearAllStagedVisuals = () => {
    for (const [id, group] of stagedVisuals.entries()) {
        overlayScene.remove(group);
        group.traverse(child => {
            if (child.geometry) child.geometry.dispose();
            if (child.material) {
                if (child.material.map) child.material.map.dispose();
                child.material.dispose();
            }
        });
    }
    stagedVisuals.clear();
};

window.loadStagedVisuals = (editsList) => {
    window.clearAllStagedVisuals();
    if (Array.isArray(editsList)) {
        for (const edit of editsList) {
            window.addStagedVisualPolygon(edit);
        }
    }
};

// ---------------------------------------------------------------------------
// 3D Crown Polygon Extraction Overlay API
// ---------------------------------------------------------------------------
let crownPolygonsData = null;
let crownPolygonsGroup = null;
let crownPolygonsStyle = {
    visible: true,
    showFill: true,
    fillOpacity: 0.25,
    showLabels: false,
    heightMode: 'top'
};

function crownColorForTreeId(tid) {
    const idx = (Math.abs(Math.round(Number(tid) || 1)) % (FORESTRY_TREE_STOPS - 1)) + 1;
    return FORESTRY_TREE_GRADIENT[idx][1];
}

function disposeCrownPolygonsGroup() {
    if (!crownPolygonsGroup) return;
    overlayScene.remove(crownPolygonsGroup);
    crownPolygonsGroup.traverse(child => {
        if (child.geometry) child.geometry.dispose();
        if (child.material) {
            if (Array.isArray(child.material)) {
                child.material.forEach(m => {
                    if (m.map) m.map.dispose();
                    m.dispose();
                });
            } else {
                if (child.material.map) child.material.map.dispose();
                child.material.dispose();
            }
        }
    });
    crownPolygonsGroup = null;
}

function crownElevationForRecord(crown, mode) {
    if (mode === 'base') return Number(crown.z_base ?? crown.z_top ?? 0);
    if (mode === 'mean') return Number(crown.z_mean ?? crown.z_top ?? 0);
    return Number(crown.z_top ?? 0);
}

function rebuildCrownPolygonsMesh() {
    disposeCrownPolygonsGroup();
    if (!crownPolygonsData || !Array.isArray(crownPolygonsData.crowns) || crownPolygonsData.crowns.length === 0) {
        if (viewer && viewer.render) viewer.render();
        return;
    }

    const origin = crownPolygonsData.origin || [0, 0, 0];
    const ox = Number(origin[0]) || 0;
    const oy = Number(origin[1]) || 0;
    const oz = Number(origin[2]) || 0;
    const hMode = crownPolygonsStyle.heightMode || 'top';

    const group = new THREE.Group();
    group.name = 'crown_polygons_group';
    group.position.set(ox, oy, oz);
    group.visible = Boolean(crownPolygonsStyle.visible);

    const crowns = crownPolygonsData.crowns;
    let totalSegments = 0;
    for (const c of crowns) {
        if (c.coords && c.coords.length >= 3) {
            totalSegments += c.coords.length;
        }
    }

    // 1. Batched outline LineSegments across all crowns
    if (totalSegments > 0) {
        const linePos = new Float32Array(totalSegments * 2 * 3);
        const lineCol = new Float32Array(totalSegments * 2 * 3);
        let ptr = 0;

        for (const c of crowns) {
            const coords = c.coords;
            if (!coords || coords.length < 3) continue;
            const col = crownColorForTreeId(c.tree_id);
            const zRel = crownElevationForRecord(c, hMode) - oz;
            const n = coords.length;
            for (let i = 0; i < n; i++) {
                const a = coords[i];
                const b = coords[(i + 1) % n];
                linePos[ptr]     = a[0] - ox;
                linePos[ptr + 1] = a[1] - oy;
                linePos[ptr + 2] = zRel;
                lineCol[ptr]     = col.r;
                lineCol[ptr + 1] = col.g;
                lineCol[ptr + 2] = col.b;

                linePos[ptr + 3] = b[0] - ox;
                linePos[ptr + 4] = b[1] - oy;
                linePos[ptr + 5] = zRel;
                lineCol[ptr + 3] = col.r;
                lineCol[ptr + 4] = col.g;
                lineCol[ptr + 5] = col.b;
                ptr += 6;
            }
        }

        const lineGeom = new THREE.BufferGeometry();
        lineGeom.setAttribute('position', new THREE.BufferAttribute(linePos, 3));
        lineGeom.setAttribute('color', new THREE.BufferAttribute(lineCol, 3));
        lineGeom.computeBoundingSphere();

        const lineMat = new THREE.LineBasicMaterial({
            vertexColors: true,
            depthTest: false,
            depthWrite: false,
            transparent: false
        });
        const lines = new THREE.LineSegments(lineGeom, lineMat);
        lines.renderOrder = 951;
        lines.frustumCulled = false;
        group.add(lines);
    }

    // 2. Batched translucent polygon fills
    if (crownPolygonsStyle.showFill) {
        const triChunks = [];
        let totalTriVerts = 0;

        for (const c of crowns) {
            const coords = c.coords;
            if (!coords || coords.length < 3) continue;
            try {
                const contour = coords.map(p => new THREE.Vector2(p[0] - ox, p[1] - oy));
                const faces = THREE.ShapeUtils.triangulateShape(contour, []);
                if (faces && faces.length > 0) {
                    const col = crownColorForTreeId(c.tree_id);
                    const zRel = crownElevationForRecord(c, hMode) - oz;
                    triChunks.push({ contour, faces, col, zRel });
                    totalTriVerts += faces.length * 3;
                }
            } catch (_) {}
        }

        if (totalTriVerts > 0) {
            const fillPos = new Float32Array(totalTriVerts * 3);
            const fillCol = new Float32Array(totalTriVerts * 3);
            let fPtr = 0;

            for (const item of triChunks) {
                const { contour, faces, col, zRel } = item;
                for (const face of faces) {
                    for (let k = 0; k < 3; k++) {
                        const v = contour[face[k]];
                        fillPos[fPtr]     = v.x;
                        fillPos[fPtr + 1] = v.y;
                        fillPos[fPtr + 2] = zRel;
                        fillCol[fPtr]     = col.r;
                        fillCol[fPtr + 1] = col.g;
                        fillCol[fPtr + 2] = col.b;
                        fPtr += 3;
                    }
                }
            }

            const fillGeom = new THREE.BufferGeometry();
            fillGeom.setAttribute('position', new THREE.BufferAttribute(fillPos, 3));
            fillGeom.setAttribute('color', new THREE.BufferAttribute(fillCol, 3));
            fillGeom.computeBoundingSphere();

            const fillMat = new THREE.MeshBasicMaterial({
                vertexColors: true,
                transparent: true,
                opacity: Math.max(0.02, Math.min(0.95, Number(crownPolygonsStyle.fillOpacity) || 0.25)),
                side: THREE.DoubleSide,
                depthTest: false,
                depthWrite: false
            });
            const fillMesh = new THREE.Mesh(fillGeom, fillMat);
            fillMesh.renderOrder = 950;
            fillMesh.frustumCulled = false;
            group.add(fillMesh);
        }
    }

    // 3. Optional tree ID labels (capped at 400 largest crowns to preserve WebGL memory)
    if (crownPolygonsStyle.showLabels) {
        const MAX_LABELS = 400;
        const ranked = crowns.length > MAX_LABELS
            ? crowns.slice().sort((a, b) => (b.area_m2 || 0) - (a.area_m2 || 0)).slice(0, MAX_LABELS)
            : crowns;
        if (crowns.length > MAX_LABELS) {
            showToast(`Crown labels capped at top ${MAX_LABELS} crowns by area (${crowns.length} total).`, 4000);
        }
        for (const c of ranked) {
            if (!c.centroid) continue;
            const col = crownColorForTreeId(c.tree_id);
            const hex = '#' + col.getHexString();
            const zRel = crownElevationForRecord(c, hMode) - oz + 0.8;
            const sprite = makeTextSprite(`#${c.tree_id}`, hex);
            sprite.position.set(c.centroid[0] - ox, c.centroid[1] - oy, zRel);
            sprite.renderOrder = 952;
            group.add(sprite);
        }
    }

    overlayScene.add(group);
    crownPolygonsGroup = group;
    if (viewer && viewer.render) viewer.render();
}

window.setCrownPolygons = function (payload) {
    crownPolygonsData = payload || null;
    rebuildCrownPolygonsMesh();
    if (crownMapOpen) {
        window.refreshCrownMap();
    }
};

window.loadCrownPolygonsFromServer = async function () {
    try {
        const res = await fetch('/api/crowns', { headers: bridgeHeaders() });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        window.setCrownPolygons(data);
        const cnt = (data.summary && data.summary.count) || (data.crowns ? data.crowns.length : 0);
        const meanArea = (data.summary && data.summary.mean_area_m2) || 0;
        if (cnt > 0) {
            showToast(`Crown Extraction: ${cnt} polygons rendered (avg ${Number(meanArea).toFixed(1)} m²)`, 5000);
        } else {
            showToast('Crown Extraction: no crown polygons generated for the selected filters.', 4000);
        }
    } catch (err) {
        console.error('Failed to load crown polygons:', err);
        showToast('Failed to load crown polygons: ' + err.message, 5000);
    }
};

window.setCrownPolygonsStyle = function (style) {
    if (!style || typeof style !== 'object') return;
    const keys = Object.keys(style);
    const onlyVis = keys.length > 0 && keys.every(k => k === 'visible');
    Object.assign(crownPolygonsStyle, style);
    if (onlyVis && crownPolygonsGroup) {
        crownPolygonsGroup.visible = Boolean(crownPolygonsStyle.visible);
        if (viewer && viewer.render) viewer.render();
    } else {
        rebuildCrownPolygonsMesh();
    }
    if (crownMapOpen && crownMapVectorLayer) {
        crownMapVectorLayer.changed();
    }
};

window.setCrownPolygonsVisibility = function (visible) {
    window.setCrownPolygonsStyle({ visible: Boolean(visible) });
};

window.clearCrownPolygons = function () {
    crownPolygonsData = null;
    disposeCrownPolygonsGroup();
    if (viewer && viewer.render) viewer.render();
    crownMapSelectedTreeId = null;
    if (crownMapVectorSource) crownMapVectorSource.clear();
    const statsEl = document.getElementById('crownMapStats');
    if (statsEl) statsEl.textContent = '0 crowns';
    const infoEl = document.getElementById('crownMapInfo');
    if (infoEl) infoEl.style.display = 'none';
};

// ---------------------------------------------------------------------------
// Interactive 2D Crown Map (OpenLayers v3.11.2 + proj4) & Top-Down 3D View
// ---------------------------------------------------------------------------
let crownMap = null;
let crownMapTileLayer = null;
let crownMapVectorSource = null;
let crownMapVectorLayer = null;
let crownMapOpen = false;
let crownMapSplit = false;
let crownMapViewProj = 'EPSG:3857';
let crownMapSelectedTreeId = null;
let crownMapSelectedCrown = null;
const crownMapStyleCache = new Map();

function createBasemapSource(kind) {
    if (kind === 'osm') {
        return new ol.source.OSM();
    }
    return new ol.source.XYZ({
        url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        maxZoom: 20,
        attributions: [new ol.Attribution({ html: 'Tiles &copy; Esri' })]
    });
}

function resolveCrownMapSourceProj() {
    const crsSel = document.getElementById('crownMapCrs');
    const chosen = crsSel ? crsSel.value : 'auto';
    if (chosen && chosen !== 'auto') {
        return chosen; // either a '+proj=utm ...' string or 'local'
    }
    if (crownPolygonsData && crownPolygonsData.proj4_hint) {
        return crownPolygonsData.proj4_hint;
    }
    const origin = (crownPolygonsData && crownPolygonsData.origin) || [0, 0, 0];
    const ox = Number(origin[0]) || 0;
    const oy = Number(origin[1]) || 0;
    if (ox >= 100000 && ox <= 900000 && oy > 0 && oy <= 10000000) {
        return '+proj=utm +zone=20 +datum=NAD83 +units=m +no_defs';
    }
    return 'local';
}

function showCrownMapInfoCard(crown) {
    const infoEl = document.getElementById('crownMapInfo');
    if (!infoEl) return;
    if (!crown) {
        infoEl.style.display = 'none';
        crownMapSelectedCrown = null;
        return;
    }
    crownMapSelectedCrown = crown;
    document.getElementById('crownInfoTitle').textContent = `Crown #${crown.tree_id}`;
    document.getElementById('crownInfoArea').textContent = `${Number(crown.area_m2 || 0).toFixed(2)} m²`;
    document.getElementById('crownInfoDiam').textContent = `${Number(crown.crown_diameter_m || 0).toFixed(2)} m`;
    document.getElementById('crownInfoPerim').textContent = `${Number(crown.perimeter_m || 0).toFixed(2)} m`;
    document.getElementById('crownInfoZTop').textContent = `${Number(crown.z_top || 0).toFixed(2)} m`;
    document.getElementById('crownInfoDepth').textContent = `${Number(crown.crown_depth_m || 0).toFixed(2)} m`;
    document.getElementById('crownInfoPts').textContent = `${Number(crown.point_count || 0).toLocaleString()}`;
    infoEl.style.display = 'block';
}

function ensureCrownMapInitialized() {
    if (crownMap) return;
    if (typeof ol === 'undefined') {
        showToast('OpenLayers library not loaded.', 4000);
        return;
    }

    const baseSel = document.getElementById('crownMapBasemap');
    const initialBase = baseSel ? baseSel.value : 'satellite';

    crownMapTileLayer = new ol.layer.Tile({
        source: createBasemapSource(initialBase),
        visible: initialBase !== 'local'
    });

    crownMapVectorSource = new ol.source.Vector();
    crownMapVectorLayer = new ol.layer.Vector({
        source: crownMapVectorSource,
        style: function (feature, resolution) {
            const c = feature.get('crown');
            if (!c) return null;
            const tid = c.tree_id;
            const isSel = crownMapSelectedTreeId !== null && Number(tid) === Number(crownMapSelectedTreeId);
            const showFill = Boolean(crownPolygonsStyle.showFill) || isSel;
            const op = isSel ? Math.min(0.65, Math.max(0.35, Number(crownPolygonsStyle.fillOpacity) || 0.25))
                             : (showFill ? (Number(crownPolygonsStyle.fillOpacity) || 0.25) : 0);
            const showLbl = isSel || (Boolean(crownPolygonsStyle.showLabels) && resolution < 0.8);
            const key = `${Math.abs(Math.round(tid)) % 64}_${isSel ? 1 : 0}_${op.toFixed(2)}_${showLbl ? tid : ''}`;

            let cached = crownMapStyleCache.get(key);
            if (!cached) {
                const col = crownColorForTreeId(tid);
                const r = Math.round(col.r * 255);
                const g = Math.round(col.g * 255);
                const b = Math.round(col.b * 255);
                const strokeCol = isSel ? '#fde047' : `rgb(${r},${g},${b})`;
                const fill = showFill ? new ol.style.Fill({ color: `rgba(${r},${g},${b},${op})` }) : undefined;
                const text = showLbl
                    ? new ol.style.Text({
                        text: `#${tid}`,
                        font: 'bold 11px system-ui, sans-serif',
                        fill: new ol.style.Fill({ color: '#f8fafc' }),
                        stroke: new ol.style.Stroke({ color: '#0f172a', width: 3 })
                    })
                    : undefined;
                cached = [new ol.style.Style({
                    stroke: new ol.style.Stroke({ color: strokeCol, width: isSel ? 3 : 1.75 }),
                    fill,
                    text
                })];
                if (crownMapStyleCache.size > 2000) crownMapStyleCache.clear();
                crownMapStyleCache.set(key, cached);
            }
            return cached;
        }
    });

    crownMap = new ol.Map({
        target: 'crownMapCanvas',
        layers: [crownMapTileLayer, crownMapVectorLayer],
        view: new ol.View({
            projection: 'EPSG:3857',
            center: [0, 0],
            zoom: 2
        })
    });

    crownMap.on('singleclick', (evt) => {
        let clicked = null;
        crownMap.forEachFeatureAtPixel(evt.pixel, (feat) => {
            clicked = feat.get('crown');
            return true;
        });
        crownMapSelectedTreeId = clicked ? clicked.tree_id : null;
        showCrownMapInfoCard(clicked);
        if (crownMapVectorLayer) crownMapVectorLayer.changed();
    });

    const crsSel = document.getElementById('crownMapCrs');
    if (baseSel) {
        baseSel.addEventListener('change', () => {
            window.refreshCrownMap();
        });
    }
    if (crsSel) {
        crsSel.addEventListener('change', () => {
            window.refreshCrownMap();
        });
    }
    const btnFit = document.getElementById('btnCrownMapFit');
    if (btnFit) {
        btnFit.addEventListener('click', () => fitCrownMapExtent());
    }
    const btnSplit = document.getElementById('btnCrownMapSplit');
    if (btnSplit) {
        btnSplit.addEventListener('click', () => {
            crownMapSplit = !crownMapSplit;
            const overlay = document.getElementById('crownMapOverlay');
            if (overlay) overlay.classList.toggle('split-mode', crownMapSplit);
            btnSplit.classList.toggle('active', crownMapSplit);
            btnSplit.textContent = crownMapSplit ? 'Full Map' : 'Split Screen';
            setTimeout(() => {
                if (crownMap) crownMap.updateSize();
                fitCrownMapExtent();
            }, 40);
        });
    }
    const btnClose = document.getElementById('btnCrownMapClose');
    if (btnClose) {
        btnClose.addEventListener('click', () => {
            window.openCrownMap(false);
            postJSON('/api/event', { event: 'crown_map_toggled', open: false }).catch(() => {});
        });
    }
    const btnInfoClose = document.getElementById('btnCrownInfoClose');
    if (btnInfoClose) {
        btnInfoClose.addEventListener('click', () => {
            crownMapSelectedTreeId = null;
            showCrownMapInfoCard(null);
            if (crownMapVectorLayer) crownMapVectorLayer.changed();
        });
    }
    const btnFly = document.getElementById('btnCrownMapFly3D');
    if (btnFly) {
        btnFly.addEventListener('click', () => {
            if (!crownMapSelectedCrown || !viewer || !viewer.scene) return;
            const c = crownMapSelectedCrown;
            const tx = Number(c.centroid[0]);
            const ty = Number(c.centroid[1]);
            const tz = Number(c.z_mean ?? c.z_top ?? 0);
            const dist = Math.max(12, Number(c.crown_diameter_m || 4) * 3.5);
            viewer.scene.view.position.set(tx, ty - dist * 0.7, Number(c.z_top || tz) + dist * 0.9);
            viewer.scene.view.lookAt(new THREE.Vector3(tx, ty, tz));
            viewer.render();
            if (!crownMapSplit) {
                crownMapSplit = true;
                const overlay = document.getElementById('crownMapOverlay');
                const splitBtn = document.getElementById('btnCrownMapSplit');
                if (overlay) overlay.classList.add('split-mode');
                if (splitBtn) {
                    splitBtn.classList.add('active');
                    splitBtn.textContent = 'Full Map';
                }
                setTimeout(() => { if (crownMap) crownMap.updateSize(); }, 40);
            }
            showToast(`Centered 3D camera on Crown #${c.tree_id}`, 3000);
        });
    }
}

function fitCrownMapExtent() {
    if (!crownMap || !crownMapVectorSource) return;
    crownMap.updateSize();
    const extent = crownMapVectorSource.getExtent();
    const size = crownMap.getSize();
    if (!extent || ol.extent.isEmpty(extent) || !size || size[0] <= 0 || size[1] <= 0) return;
    crownMap.getView().fit(extent, size, {
        padding: [36, 36, 36, 36],
        maxZoom: 21,
        constrainResolution: false
    });
}

window.refreshCrownMap = function () {
    ensureCrownMapInitialized();
    if (!crownMap || !crownMapVectorSource) return;

    const baseSel = document.getElementById('crownMapBasemap');
    const basemap = baseSel ? baseSel.value : 'satellite';
    const srcProj = resolveCrownMapSourceProj();
    const useGeo = srcProj !== 'local' && basemap !== 'local' && typeof proj4 !== 'undefined';

    if (crownMapTileLayer) {
        if (useGeo) {
            crownMapTileLayer.setSource(createBasemapSource(basemap));
            crownMapTileLayer.setVisible(true);
        } else {
            crownMapTileLayer.setVisible(false);
        }
    }

    const desiredViewProj = useGeo ? 'EPSG:3857' : 'LOCAL_XY';
    if (crownMapViewProj !== desiredViewProj) {
        crownMapViewProj = desiredViewProj;
        if (desiredViewProj === 'LOCAL_XY') {
            crownMap.setView(new ol.View({
                projection: new ol.proj.Projection({ code: 'LOCAL_XY', units: 'm' }),
                center: [0, 0],
                zoom: 18,
                maxResolution: 5000
            }));
        } else {
            crownMap.setView(new ol.View({
                projection: 'EPSG:3857',
                center: [0, 0],
                zoom: 2
            }));
        }
    }

    crownMapVectorSource.clear();
    const crowns = (crownPolygonsData && crownPolygonsData.crowns) || [];
    const statsEl = document.getElementById('crownMapStats');
    if (statsEl) {
        const area = (crownPolygonsData && crownPolygonsData.summary && crownPolygonsData.summary.total_area_m2) || 0;
        statsEl.textContent = crowns.length > 0
            ? `${crowns.length.toLocaleString()} crowns · ${Number(area).toLocaleString()} m²`
            : '0 crowns';
    }

    if (crowns.length === 0) return;

    const features = [];
    for (const c of crowns) {
        const coords = c.coords;
        if (!coords || coords.length < 3) continue;
        const ring = [];
        for (const pt of coords) {
            if (useGeo) {
                ring.push(proj4(srcProj, 'EPSG:3857', [Number(pt[0]), Number(pt[1])]));
            } else {
                ring.push([Number(pt[0]), Number(pt[1])]);
            }
        }
        ring.push(ring[0].slice());
        const feat = new ol.Feature({
            geometry: new ol.geom.Polygon([ring]),
            crown: c
        });
        features.push(feat);
    }

    crownMapVectorSource.addFeatures(features);
    setTimeout(() => fitCrownMapExtent(), 40);
};

window.openCrownMap = function (open) {
    const overlay = document.getElementById('crownMapOverlay');
    if (!overlay) return;
    crownMapOpen = Boolean(open);
    overlay.style.display = crownMapOpen ? 'flex' : 'none';
    if (crownMapOpen) {
        window.refreshCrownMap();
    }
};

window.toggleCrownMap = function () {
    window.openCrownMap(!crownMapOpen);
};

window.crownTopDownView = function () {
    if (!viewer || !viewer.scene) return;
    const crowns = (crownPolygonsData && crownPolygonsData.crowns) || [];
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity, sumZ = 0, zCnt = 0;

    if (crowns.length > 0) {
        for (const c of crowns) {
            if (c.coords) {
                for (const pt of c.coords) {
                    if (pt[0] < minX) minX = pt[0];
                    if (pt[0] > maxX) maxX = pt[0];
                    if (pt[1] < minY) minY = pt[1];
                    if (pt[1] > maxY) maxY = pt[1];
                }
            }
            if (c.z_top !== undefined) {
                sumZ += Number(c.z_top);
                zCnt += 1;
            }
        }
    } else if (viewer.scene.pointclouds && viewer.scene.pointclouds.length > 0) {
        const bb = viewer.scene.pointclouds[0].boundingBox.clone().applyMatrix4(viewer.scene.pointclouds[0].matrixWorld);
        minX = bb.min.x; minY = bb.min.y;
        maxX = bb.max.x; maxY = bb.max.y;
        sumZ = (bb.min.z + bb.max.z) * 0.5;
        zCnt = 1;
    } else {
        showToast('Load a point cloud or extract crowns first.', 3500);
        return;
    }

    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = zCnt > 0 ? (sumZ / zCnt) : 0;
    const span = Math.max(maxX - minX, maxY - minY, 20);
    const fov = (viewer.getFOV ? viewer.getFOV() : 60) * Math.PI / 180;
    const dist = (span * 0.55) / Math.tan(fov * 0.5);

    viewer.scene.view.position.set(cx, cy - 0.1, cz + dist);
    viewer.scene.view.lookAt(new THREE.Vector3(cx, cy, cz));
    viewer.render();
    showToast('Switched to Top-Down 3D canopy view', 3000);
};

// ---------------------------------------------------------------------------
// Polygon Selection Tool
// ---------------------------------------------------------------------------
let polygonPoints = [];
let polygonLine = null;

function startPolygonSelection() {
    clearSelection(false);
    polygonPoints = [];
    showToast('Polygon: Left-click points to trace boundary. Double-click or Right-click to finish.');

    const lineGeo = new THREE.BufferGeometry();
    const lineMat = new THREE.LineBasicMaterial({ color: 0x3b82f6, linewidth: 2, depthTest: false });
    polygonLine = new THREE.Line(lineGeo, lineMat);
    polygonLine.renderOrder = 999;
    overlayScene.add(polygonLine);
}

function finishPolygonSelection() {
    if (polygonPoints.length < 3) {
        showToast('Polygon cancelled: requires at least 3 points.');
        clearSelection();
        activeTool = 'nav';
        return;
    }

    const flatPoints = [];
    for (const pt of polygonPoints) {
        flatPoints.push(pt.x, pt.y, pt.z);
    }
    flatPoints.push(polygonPoints[0].x, polygonPoints[0].y, polygonPoints[0].z);

    const positions = new Float32Array(flatPoints);
    polygonLine.geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    polygonLine.geometry.attributes.position.needsUpdate = true;
    activeSelectionMesh = polygonLine;

    const coords2d = polygonPoints.map(p => [p.x, p.y]);
    const coords3d = polygonPoints.map(p => [p.x, p.y, p.z]);

    postJSON('/api/select_polygon', { coordinates: coords2d, points_3d: coords3d })
    .then(data => {
        handleSelectionResult(data);
    })
    .catch(err => {
        console.error('Polygon query failed:', err);
        showToast('Query error: ' + err.message);
    });

    activeTool = 'nav';
}

// ---------------------------------------------------------------------------
// Box Selection Tool
// ---------------------------------------------------------------------------
function startBoxSelection() {
    clearSelection(false);
    showToast('Box: Click and drag to create a 3D selection box.');

    if (viewer.volumeTool) {
        const volume = viewer.volumeTool.startInsertion({ type: Potree.BoxVolume });
        // The shipped 1.8.x renderer fires 'drop' when the volume placement finishes.
        volume.addEventListener('drop', () => {
            const min = volume.boundingBox.min;
            const max = volume.boundingBox.max;
            activeSelectionMesh = volume;

            postJSON('/api/select_box', {
                min: [min.x, min.y, min.z],
                max: [max.x, max.y, max.z]
            })
            .then(data => handleSelectionResult(data))
            .catch(err => {
                console.error('Box query failed:', err);
                showToast('Query error: ' + err.message);
            });

            activeTool = 'nav';
        });
    }
}

// ---------------------------------------------------------------------------
// Accurate Point Cloud Raycasting & Picking
// ---------------------------------------------------------------------------
function getIntersectionAt(screenX, screenY, allowPlaneFallback = true) {
    const camera = viewer.scene.getActiveCamera();
    const pointclouds = viewer.scene.pointclouds;
    if (!camera) return null;

    let bestHit = null;

    // 1. Forestry Tab Full-Density Point Cloud Intersection
    if (treeOverlayPoints && treeOverlayPoints.visible) {
        const rect = renderArea.getBoundingClientRect();
        const ndc = new THREE.Vector2(
            (screenX / rect.width) * 2 - 1,
            -(screenY / rect.height) * 2 + 1
        );
        const raycaster = new THREE.Raycaster();
        raycaster.setFromCamera(ndc, camera);
        const ptSize = getTreePointSize();
        raycaster.params.Points.threshold = Math.max(0.35, ptSize * 0.5);
        const hits = raycaster.intersectObject(treeOverlayPoints, false);
        if (hits && hits.length > 0) {
            bestHit = {
                position: hits[0].point.clone(),
                point: null,
                pointcloud: null,
                distance: hits[0].distance
            };
        }
    }

    // 2. Precise Potree GPU Point Cloud Intersection
    if (pointclouds && pointclouds.length > 0 && Potree.Utils && Potree.Utils.getMousePointCloudIntersection) {
        const I = Potree.Utils.getMousePointCloudIntersection(
            { x: screenX, y: screenY },
            camera,
            viewer,
            pointclouds,
            { pickClipped: true, pickWindowSize: 17 }
        );
        if (I && I.location) {
            if (!bestHit || (I.distance && I.distance < bestHit.distance)) {
                bestHit = {
                    position: I.location.clone(),
                    point: I.point,
                    pointcloud: I.pointcloud,
                    distance: I.distance
                };
            }
        }
    }

    if (bestHit) {
        return bestHit;
    }

    if (!allowPlaneFallback) {
        return null;
    }

    // 2. Camera ray fallback to horizontal ground plane (for polygon tracing)
    const rect = renderArea.getBoundingClientRect();
    const ndc = new THREE.Vector2(
        (screenX / rect.width) * 2 - 1,
        -(screenY / rect.height) * 2 + 1
    );
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(ndc, camera);

    let targetZ = 0;
    if (viewer.scene.view && viewer.scene.view.getPivot) {
        targetZ = viewer.scene.view.getPivot().z || 0;
    }
    const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -targetZ);
    const hitPos = new THREE.Vector3();
    const hit = raycaster.ray.intersectPlane(plane, hitPos);
    if (hit) {
        return {
            position: hitPos,
            point: null,
            pointcloud: null,
            distance: camera.position.distanceTo(hitPos)
        };
    }
    return null;
}

// ---------------------------------------------------------------------------
// Picked Point Visual Highlighting System
// ---------------------------------------------------------------------------
let pickedPointMarker = null;
let pickedPointReticleGroup = null;
let pickedPointHalo = null;
let pickedPointPole = null;
let pickedPointLabel = null;

const ASPRS_CLASSES = {
    0: 'Created / Unclassified',
    1: 'Unassigned',
    2: 'Ground',
    3: 'Low Vegetation',
    4: 'Medium Vegetation',
    5: 'High Vegetation',
    6: 'Building',
    7: 'Low Point / Noise',
    8: 'Model Key-point',
    9: 'Water',
    10: 'Rail',
    11: 'Road Surface',
    12: 'Overlap / Reserved',
    13: 'Wire - Guard',
    14: 'Wire - Conductor',
    15: 'Transmission Tower',
    16: 'Wire-Structure Connector',
    17: 'Bridge Deck',
    18: 'High Noise'
};

function formatClassName(classCode) {
    if (classCode === null || classCode === undefined || classCode === '-') return '-';
    const num = Number(classCode);
    if (!isNaN(num) && ASPRS_CLASSES[num]) {
        return `${num} (${ASPRS_CLASSES[num]})`;
    }
    return String(classCode);
}

function extractAttr(pt, ...keys) {
    if (!pt) return null;
    for (const key of keys) {
        if (pt[key] !== undefined && pt[key] !== null) {
            const v = pt[key];
            if (Array.isArray(v) || (v && v.buffer && v.length !== undefined)) {
                return v.length > 0 ? v[0] : null;
            }
            return v;
        }
    }
    return null;
}

function clearPickedPointHighlight() {
    const btnInspectViewTree = document.getElementById('btnInspectViewTree');
    if (btnInspectViewTree) btnInspectViewTree.style.display = 'none';
    if (pickedPointMarker) {
        overlayScene.remove(pickedPointMarker);
        pickedPointMarker.traverse(child => {
            if (child.geometry) child.geometry.dispose();
            if (child.material) {
                if (child.material.map) child.material.map.dispose();
                child.material.dispose();
            }
        });
        pickedPointMarker = null;
        pickedPointReticleGroup = null;
        pickedPointHalo = null;
        pickedPointPole = null;
        pickedPointLabel = null;
    }
}

function highlightPickedPoint(pos, labelText = null, colorHex = 0x00f5ff, colorStr = '#00f5ff') {
    clearPickedPointHighlight();
    if (!pos) return;

    pickedPointMarker = new THREE.Group();
    pickedPointMarker.position.set(pos.x, pos.y, pos.z);

    // 1. Central Core Sphere (exact point coordinate)
    const sphereGeom = new THREE.SphereGeometry(0.35, 16, 16);
    const sphereMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        depthTest: false,
        depthWrite: false
    });
    const sphere = new THREE.Mesh(sphereGeom, sphereMat);
    sphere.renderOrder = 10001;
    pickedPointMarker.add(sphere);

    // 2. Camera-Facing Reticle Sub-Group (orients to camera every frame so it never flattens)
    pickedPointReticleGroup = new THREE.Group();

    // Concentric Target Ring
    const innerRingGeom = new THREE.RingGeometry(0.7, 0.95, 32);
    const innerRingMat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        side: THREE.DoubleSide,
        depthTest: false,
        depthWrite: false
    });
    const innerRing = new THREE.Mesh(innerRingGeom, innerRingMat);
    innerRing.renderOrder = 10002;
    pickedPointReticleGroup.add(innerRing);

    // Pulsing Outer Beacon Halo (animated in render loop)
    const haloGeom = new THREE.RingGeometry(1.1, 1.55, 32);
    const haloMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: 0.85,
        side: THREE.DoubleSide,
        depthTest: false,
        depthWrite: false
    });
    pickedPointHalo = new THREE.Mesh(haloGeom, haloMat);
    pickedPointHalo.renderOrder = 10000;
    pickedPointReticleGroup.add(pickedPointHalo);

    // Precision Crosshairs (4 perpendicular ticks framing the center)
    const crossPoints = [
        new THREE.Vector3(-1.6, 0, 0), new THREE.Vector3(-0.95, 0, 0),
        new THREE.Vector3(0.95, 0, 0), new THREE.Vector3(1.6, 0, 0),
        new THREE.Vector3(0, -1.6, 0), new THREE.Vector3(0, -0.95, 0),
        new THREE.Vector3(0, 0.95, 0), new THREE.Vector3(0, 1.6, 0)
    ];
    const crossGeom = new THREE.BufferGeometry().setFromPoints(crossPoints);
    const crossMat = new THREE.LineBasicMaterial({
        color: colorHex,
        linewidth: 2,
        depthTest: false,
        depthWrite: false
    });
    const cross = new THREE.LineSegments(crossGeom, crossMat);
    cross.renderOrder = 10002;
    pickedPointReticleGroup.add(cross);

    pickedPointMarker.add(pickedPointReticleGroup);

    // 3. Dynamic Leader Line connecting reticle to label
    const poleGeom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(0, 3.2, 0)
    ]);
    const poleMat = new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        linewidth: 2,
        depthTest: false,
        depthWrite: false
    });
    pickedPointPole = new THREE.Line(poleGeom, poleMat);
    pickedPointPole.renderOrder = 10002;
    pickedPointMarker.add(pickedPointPole);

    // 4. Floating 3D Badge Sprite
    const text = labelText || `X:${pos.x.toFixed(2)} Y:${pos.y.toFixed(2)} Z:${pos.z.toFixed(2)}`;
    pickedPointLabel = makeTextSprite(text, colorStr);
    pickedPointLabel.position.set(0, 3.8, 0);
    pickedPointMarker.add(pickedPointLabel);

    // Render directly in overlayScene on top of point clouds
    overlayScene.add(pickedPointMarker);
}

function updatePickedPointLabel(text, colorStr = '#00f5ff') {
    if (!pickedPointMarker || !pickedPointLabel) return;
    const oldPos = pickedPointLabel.position.clone();
    pickedPointMarker.remove(pickedPointLabel);
    if (pickedPointLabel.geometry) pickedPointLabel.geometry.dispose();
    if (pickedPointLabel.material) {
        if (pickedPointLabel.material.map) pickedPointLabel.material.map.dispose();
        pickedPointLabel.material.dispose();
    }
    pickedPointLabel = makeTextSprite(text, colorStr);
    pickedPointLabel.position.copy(oldPos);
    pickedPointMarker.add(pickedPointLabel);
}

// Keep highlight marker scale sharp, orient reticle towards camera, and pulse the halo ring
viewer.addEventListener('update', () => {
    if (pickedPointMarker) {
        const camera = viewer.scene.getActiveCamera();
        if (camera) {
            const dist = camera.position.distanceTo(pickedPointMarker.position);
            let s = 1.0;
            if (Potree.Utils && Potree.Utils.projectedRadius && viewer.renderer) {
                const pr = Potree.Utils.projectedRadius(1, camera, dist, viewer.renderer.domElement.clientWidth, viewer.renderer.domElement.clientHeight);
                s = Math.max(0.01, 15 / Math.max(0.0001, pr));
            } else {
                s = Math.max(0.01, dist * 0.02);
            }
            pickedPointMarker.scale.set(s, s, s);

            // Orient the target reticle directly towards the camera so it is always open and circular
            if (pickedPointReticleGroup) {
                pickedPointReticleGroup.quaternion.copy(camera.quaternion);
            }

            // Calculate the camera's visual "up" vector in local marker space
            // (scratch vectors: the update loop runs every frame)
            _scratchUp.set(0, 1, 0).applyQuaternion(camera.quaternion);
            const badgeOffset = _scratchBadge.copy(_scratchUp).multiplyScalar(3.8);

            // Position callout badge visually above the target reticle from any viewing angle
            if (pickedPointLabel) {
                pickedPointLabel.position.copy(badgeOffset);
            }

            // Update leader line to connect reticle to callout badge
            if (pickedPointPole) {
                const poleTarget = _scratchPole.copy(badgeOffset).multiplyScalar(0.85);
                const posAttr = pickedPointPole.geometry.attributes.position;
                posAttr.setXYZ(1, poleTarget.x, poleTarget.y, poleTarget.z);
                posAttr.needsUpdate = true;
            }

            // Pulse the beacon halo
            if (pickedPointHalo) {
                const t = (Date.now() % 1200) / 1200;
                const pulse = 1.0 + t * 0.8;
                pickedPointHalo.scale.set(pulse, pulse, pulse);
                if (pickedPointHalo.material) {
                    pickedPointHalo.material.opacity = Math.max(0, 0.85 * (1.0 - t));
                }
            }
        }
    }

    // Dynamic camera-facing scaling and orientation for Measure markers & distance badges
    if (typeof measureMarkers !== 'undefined' && measureMarkers.length > 0) {
        const camera = viewer.scene.getActiveCamera();
        if (camera) {
            for (const m of measureMarkers) {
                if (!m.group) continue;
                const dist = camera.position.distanceTo(m.group.position);
                let s = 1.0;
                if (Potree.Utils && Potree.Utils.projectedRadius && viewer.renderer) {
                    const pr = Potree.Utils.projectedRadius(1, camera, dist, viewer.renderer.domElement.clientWidth, viewer.renderer.domElement.clientHeight);
                    s = Math.max(0.01, 15 / Math.max(0.0001, pr));
                } else {
                    s = Math.max(0.01, dist * 0.02);
                }
                m.group.scale.set(s, s, s);

                if (m.reticleGroup) {
                    m.reticleGroup.quaternion.copy(camera.quaternion);
                }

                _scratchUp.set(0, 1, 0).applyQuaternion(camera.quaternion);
                const badgeOffset = _scratchBadge.copy(_scratchUp).multiplyScalar(3.2);

                if (m.badge) {
                    m.badge.position.copy(badgeOffset);
                }

                if (m.pole) {
                    const poleTarget = _scratchPole.copy(badgeOffset).multiplyScalar(0.85);
                    const posAttr = m.pole.geometry.attributes.position;
                    posAttr.setXYZ(1, poleTarget.x, poleTarget.y, poleTarget.z);
                    posAttr.needsUpdate = true;
                }
            }
        }
    }

    if (typeof measureDistanceBadge !== 'undefined' && measureDistanceBadge) {
        const camera = viewer.scene.getActiveCamera();
        if (camera) {
            const dist = camera.position.distanceTo(measureDistanceBadge.position);
            let s = 1.0;
            if (Potree.Utils && Potree.Utils.projectedRadius && viewer.renderer) {
                const pr = Potree.Utils.projectedRadius(1, camera, dist, viewer.renderer.domElement.clientWidth, viewer.renderer.domElement.clientHeight);
                s = Math.max(0.1, 18 / Math.max(0.0001, pr));
            } else {
                s = Math.max(0.2, dist * 0.025);
            }
            const aspect = (measureDistanceBadge.userData && measureDistanceBadge.userData.aspect) || 2.5;
            measureDistanceBadge.scale.set(s * aspect, s, 1.0);
        }
    }

    // Keep LineMaterial screen resolution updated on canvas resize for stable line drawing
    if (typeof measureObjs !== 'undefined' && measureObjs.length > 0) {
        const canvas = viewer.renderer ? viewer.renderer.domElement : null;
        if (canvas && canvas.clientWidth > 0 && canvas.clientHeight > 0) {
            for (const obj of measureObjs) {
                if (obj && obj.material && obj.material.isLineMaterial && obj.material.resolution) {
                    obj.material.resolution.set(canvas.clientWidth, canvas.clientHeight);
                }
            }
        }
    }
});

// ---------------------------------------------------------------------------
// Inspection / Pick Point Tool
// ---------------------------------------------------------------------------
// Raycast the Forestry tab's isolated tree overlay (THREE.Points) and show the
// same picked-point highlight + Point Attributes card as the main cloud picker.
function pickTreeOverlayPoint(mouseEvent) {
    const activeData = treeActiveFilteredData || treeRawData;
    if (!treeOverlayPoints || !activeData) return;

    const rect = renderArea.getBoundingClientRect();
    const ndc = new THREE.Vector2(
        ((mouseEvent.clientX - rect.left) / rect.width) * 2 - 1,
        -((mouseEvent.clientY - rect.top) / rect.height) * 2 + 1
    );
    const camera = viewer.scene.getActiveCamera();
    if (!camera) return;

    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(ndc, camera);
    // Point-pick tolerance in world meters, scaled to view distance
    const viewDist = camera.position.distanceTo(treeOverlayPoints.position);
    raycaster.params.Points.threshold = Math.max(0.02, viewDist * 0.004);

    const hits = raycaster.intersectObject(treeOverlayPoints, false);
    if (!hits.length) {
        showToast('No point found under cursor. Click directly on a point.');
        return;
    }

    const i = hits[0].index;
    const { xyz, intensity, classification, scalars, targetCount } = activeData;
    // Filtered datasets reuse the original tree centroid (overlay node position never moves)
    const ox = activeData.cx !== undefined ? activeData.cx : (treeRawData ? treeRawData.cx : 0);
    const oy = activeData.cy !== undefined ? activeData.cy : (treeRawData ? treeRawData.cy : 0);
    const oz = activeData.cz !== undefined ? activeData.cz : (treeRawData ? treeRawData.cz : 0);
    const world = new THREE.Vector3(
        xyz[i * 3] + ox,
        xyz[i * 3 + 1] + oy,
        xyz[i * 3 + 2] + oz
    );

    const tidArr = scalars ? (scalars.itc || scalars.tree_id || scalars.treeID) : null;
    const isTarget = targetCount === undefined || i < targetCount;
    const tid = isTarget ? treeOverlayItc : (tidArr ? Math.round(tidArr[i]) : 0);

    highlightPickedPoint(world, `Tree #${treeOverlayItc}${isTarget ? '' : ` (neighbor #${tid})`} | Z: ${world.z.toFixed(2)}m`);

    const inspX = document.getElementById('inspX');
    const inspY = document.getElementById('inspY');
    const inspZ = document.getElementById('inspZ');
    if (inspX) inspX.textContent = world.x.toFixed(3);
    if (inspY) inspY.textContent = world.y.toFixed(3);
    if (inspZ) inspZ.textContent = world.z.toFixed(3);

    const inspClass = document.getElementById('inspClass');
    const inspInt = document.getElementById('inspInt');
    const inspITC = document.getElementById('inspITC');
    const btnInspectViewTree = document.getElementById('btnInspectViewTree');

    if (inspClass) inspClass.textContent = classification ? formatClassName(classification[i]) : '-';
    if (inspInt) inspInt.textContent = intensity ? intensity[i] : '-';
    if (inspITC) inspITC.textContent = tid > 0 ? tid : '-';
    if (btnInspectViewTree) btnInspectViewTree.style.display = 'none'; // already in the tree view

    const extraTbody = document.getElementById('inspExtraAttrs');
    if (extraTbody) {
        extraTbody.innerHTML = '';
        if (scalars) {
            for (const [k, arr] of Object.entries(scalars)) {
                if (!arr || i >= arr.length) continue;
                let val = arr[i];
                if (typeof val === 'number' && !Number.isInteger(val)) val = Number(val.toFixed(3));
                const label = k.replace(/_/g, ' ').replace(/-/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
                const tr = document.createElement('tr');
                tr.innerHTML = `<td>${label}:</td><td>${val}</td>`;
                extraTbody.appendChild(tr);
            }
        }
    }

    if (inspectCard) inspectCard.style.display = 'block';
}

async function pickPointAt(mouseEvent) {
    if (treeOverlayPoints && treeOverlayPoints.visible) {
        return pickTreeOverlayPoint(mouseEvent);
    }

    const rect = renderArea.getBoundingClientRect();
    const x = mouseEvent.clientX - rect.left;
    const y = mouseEvent.clientY - rect.top;

    // Direct pointcloud point hit required (no sky/empty space fallback)
    const pickResult = getIntersectionAt(x, y, false);
    if (!pickResult || !pickResult.position) {
        showToast('No point found under cursor. Click directly on a point.');
        return;
    }

    const pos = pickResult.position;

    // Immediately highlight the picked point in the 3D viewport
    highlightPickedPoint(pos, `Picked Point | Z: ${pos.z.toFixed(2)}m`);

    const inspX = document.getElementById('inspX');
    const inspY = document.getElementById('inspY');
    const inspZ = document.getElementById('inspZ');
    if (inspX) inspX.textContent = pos.x.toFixed(3);
    if (inspY) inspY.textContent = pos.y.toFixed(3);
    if (inspZ) inspZ.textContent = pos.z.toFixed(3);

    const inspClass = document.getElementById('inspClass');
    const inspInt = document.getElementById('inspInt');
    const inspITC = document.getElementById('inspITC');
    const btnInspectViewTree = document.getElementById('btnInspectViewTree');

    const updateViewTreeButton = (itcVal) => {
        if (!btnInspectViewTree) return;
        const num = Number(itcVal);
        if (itcVal !== null && itcVal !== undefined && !isNaN(num) && num > 0) {
            btnInspectViewTree.style.display = 'block';
            btnInspectViewTree.textContent = `View Tree #${num} (All Points)`;
            btnInspectViewTree.onclick = () => {
                if (inspectCard) inspectCard.style.display = 'none';
                if (pickedPointMarker) pickedPointMarker.visible = false;
                window.viewTreeById(num, pos.x, pos.y);
                postJSON('/api/event', {
                    event: 'tree_view_requested',
                    itc: num,
                    x: pos.x,
                    y: pos.y
                }).catch(() => {});
            };
        } else {
            btnInspectViewTree.style.display = 'none';
        }
    };

    // Extract attributes from Potree GPU pick if immediately available
    const initialClass = extractAttr(pickResult.point, 'classification');
    const initialInt = extractAttr(pickResult.point, 'intensity');
    const initialITC = extractAttr(pickResult.point, 'itc', 'tree_id', 'treeID');

    if (inspClass) inspClass.textContent = formatClassName(initialClass);
    if (inspInt) inspInt.textContent = initialInt !== null ? initialInt : '-';
    if (inspITC) inspITC.textContent = initialITC !== null ? initialITC : '-';
    updateViewTreeButton(initialITC);

    // Populate any extra scalar fields dynamically into inspExtraAttrs
    const extraTbody = document.getElementById('inspExtraAttrs');
    const extraAttrs = {};
    if (extraTbody) {
        extraTbody.innerHTML = '';
        const standardKeys = new Set(['x', 'y', 'z', 'position', 'classification', 'intensity', 'itc', 'tree_id', 'treeID', 'pointCloud', 'index']);
        if (pickResult.point) {
            for (const [k, v] of Object.entries(pickResult.point)) {
                if (standardKeys.has(k) || k.startsWith('_')) continue;
                let val = extractAttr(pickResult.point, k);
                if (val !== null && val !== undefined) {
                    extraAttrs[k] = val;
                    if (typeof val === 'number') {
                        val = Number.isInteger(val) ? val : Number(val.toFixed(3));
                    }
                    const tr = document.createElement('tr');
                    const label = k.replace(/_/g, ' ').replace(/-/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
                    tr.innerHTML = `<td>${label}:</td><td>${val}</td>`;
                    extraTbody.appendChild(tr);
                }
            }
        }
    }
    if (inspectCard) inspectCard.style.display = 'block';

    try {
        const data = await postJSON('/api/pick_point', {
            x: pos.x,
            y: pos.y,
            z: pos.z,
            itc: initialITC,
            attributes: extraAttrs
        });
        const picked = data.picked;

        if (picked) {
            const finalClass = picked.classification ?? initialClass;
            const finalInt = picked.intensity ?? initialInt;
            if (inspClass) inspClass.textContent = formatClassName(finalClass);
            if (inspInt) inspInt.textContent = finalInt ?? '-';

            const activeITC = (picked.itc !== undefined && picked.itc !== null && Number(picked.itc) > 0)
                ? Number(picked.itc)
                : (initialITC !== null ? Number(initialITC) : 0);

            if (picked.staged_hit) {
                if (inspITC) inspITC.textContent = `${picked.staged_hit.label} (Staged)`;
                updatePickedPointLabel(picked.staged_hit.label, picked.staged_hit.color || '#10b981');
                updateViewTreeButton(null);
            } else if (activeITC > 0) {
                if (inspITC) inspITC.textContent = activeITC;
                updatePickedPointLabel(`Tree #${activeITC}`, '#10b981');
                updateViewTreeButton(activeITC);
            } else {
                if (inspITC) inspITC.textContent = 'None';
                updateViewTreeButton(null);
                if (finalClass !== null && finalClass !== undefined) {
                    updatePickedPointLabel(formatClassName(finalClass), '#00f5ff');
                }
            }
        } else if (initialClass !== null) {
            updatePickedPointLabel(formatClassName(initialClass), '#00f5ff');
            updateViewTreeButton(initialITC);
        }
    } catch (e) {
        console.error('Pick point API error:', e);
    }
}

// ---------------------------------------------------------------------------
// Selection Result Handler
// ---------------------------------------------------------------------------
function handleSelectionResult(data) {
    currentSelectionStats = data;

    if (!selectionSummary || !selectionBanner) return;

    if (data.mode === 'staged') {
        const vCount = data.vertex_count || polygonPoints.length;
        selectionSummary.innerHTML = `Polygon Delineated: <strong>${vCount}</strong> vertices | Ready to stage`;
        selectionBanner.style.display = 'flex';
        showToast(`Polygon ready (${vCount} points). Assign Tree ID or Mark Noise to stage visually.`);
        return;
    }

    const count = data.count || 0;
    const itcText = (data.itc_values && data.itc_values.length > 0)
        ? ` | ITC: [${data.itc_values.slice(0, 5).join(', ')}${data.itc_values.length > 5 ? '...' : ''}]`
        : '';
    const classText = (data.classes && data.classes.length > 0)
        ? ` | Classes: [${data.classes.join(', ')}]`
        : '';

    selectionSummary.innerHTML = `Selected: <strong>${count.toLocaleString()}</strong> points${classText}${itcText}`;
    selectionBanner.style.display = count > 0 ? 'flex' : 'none';
    showToast(`Found ${count.toLocaleString()} points inside selection.`);
}

function disposeObject3D(obj) {
    if (!obj) return;
    obj.traverse(o => {
        if (o.geometry && typeof o.geometry.dispose === 'function') {
            try { o.geometry.dispose(); } catch (e) {}
        }
        if (o.material) {
            const mats = Array.isArray(o.material) ? o.material : [o.material];
            for (const m of mats) {
                if (m && typeof m.dispose === 'function') {
                    try { m.dispose(); } catch (e) {}
                }
            }
        }
    });
}

function clearSelection(notifyServer = true) {
    clearPickedPointHighlight();
    if (inspectCard) inspectCard.style.display = 'none';

    if (polygonLine) {
        overlayScene.remove(polygonLine);
        disposeObject3D(polygonLine);   // was: removed without disposing GPU buffers
        polygonLine = null;
    }
    if (activeSelectionMesh) {
        if (overlayScene.children.includes(activeSelectionMesh)) {
            overlayScene.remove(activeSelectionMesh);
        }
        if (viewer.scene.scene.children.includes(activeSelectionMesh)) {
            viewer.scene.scene.remove(activeSelectionMesh);
        }
        if (viewer.scene.volumes && viewer.scene.volumes.includes(activeSelectionMesh)) {
            viewer.scene.removeVolume(activeSelectionMesh);
        }
        disposeObject3D(activeSelectionMesh);
        activeSelectionMesh = null;
    }
    // Any box volumes left over from previous selections (the old code only
    // removed the *last* one) accumulate in viewer.scene.volumes with live
    // drop listeners; clear them all.
    if (viewer.scene && Array.isArray(viewer.scene.volumes)) {
        for (const v of viewer.scene.volumes.slice()) {
            try { viewer.scene.removeVolume(v); } catch (e) {}
            disposeObject3D(v);
        }
    }
    polygonPoints = [];
    currentSelectionStats = null;
    if (selectionBanner) selectionBanner.style.display = 'none';

    if (notifyServer) {
        postJSON('/api/select_polygon', { coordinates: [], points_3d: [] })
            .catch(err => console.warn('Clear-selection notify failed:', err));
        showToast('Selection cleared.');
    }
}

// ---------------------------------------------------------------------------
// Mouse & Click Event Listeners
// ---------------------------------------------------------------------------
let mouseDownPos = { x: 0, y: 0 };

renderArea.addEventListener('mousedown', (e) => {
    mouseDownPos = { x: e.clientX, y: e.clientY };
});

window.addEventListener('keydown', (e) => {
    if ((e.key === 'Control' || e.key === 'Meta') && (activeTool === 'nav' || activeTool === 'inspect')) {
        renderArea.style.cursor = 'crosshair';
    }
    if (e.key === 'Escape') {
        if ((typeof measureOn !== 'undefined' && measureOn) || activeTool === 'measure') {
            if (typeof clearMeasure === 'function') clearMeasure();
            showToast('Measurement cleared.');
        }
    }
});

window.addEventListener('keyup', (e) => {
    if (e.key === 'Control' || e.key === 'Meta') {
        if (activeTool === 'nav') {
            renderArea.style.cursor = 'default';
        }
    }
});

window.addEventListener('blur', () => {
    if (activeTool === 'nav') {
        renderArea.style.cursor = 'default';
    }
});

renderArea.addEventListener('click', (e) => {
    // If user dragged to orbit/pan camera, ignore click to avoid accidental picking
    const isDrag = Math.hypot(e.clientX - mouseDownPos.x, e.clientY - mouseDownPos.y) > 5;
    if (isDrag) {
        return;
    }

    // Measure tool click takes precedence when active: require Ctrl+Click for measuring both points
    if ((typeof measureOn !== 'undefined' && measureOn) || activeTool === 'measure') {
        const isCtrl = e.ctrlKey || e.metaKey;
        if (!isCtrl) {
            showToast('Hold Ctrl and click on a point to measure.');
            return;
        }
        const rect = renderArea.getBoundingClientRect();
        const pick = getIntersectionAt(e.clientX - rect.left, e.clientY - rect.top, false);
        if (pick && pick.position) {
            handleMeasureClick(pick.position);
        } else {
            showToast('No point clicked. Hold Ctrl and click directly on a point cloud point to measure.');
        }
        return;
    }

    const isCtrl = e.ctrlKey || e.metaKey;

    if (treeOverlayPoints && treeOverlayPoints.visible) {
        // Filter Mode ON: clicks toggle whole-tree selection
        if (treeFilterMode) {
            pickTreeInStand(e);
            return;
        }
        // Filter Mode OFF: Ctrl+Click picks a single point (attributes card), like the Layers tab
        if (isCtrl) {
            pickPointAt(e);
            return;
        }
    }

    if (activeTool === 'polygon') {
        const rect = renderArea.getBoundingClientRect();
        const pick = getIntersectionAt(e.clientX - rect.left, e.clientY - rect.top);
        if (pick && pick.position) {
            polygonPoints.push(pick.position.clone());

            const flat = [];
            for (const pt of polygonPoints) {
                flat.push(pt.x, pt.y, pt.z);
            }
            polygonLine.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(flat), 3));
            polygonLine.geometry.attributes.position.needsUpdate = true;
        }
    } else if (isCtrl && (activeTool === 'inspect' || activeTool === 'nav')) {
        pickPointAt(e);
    } else if (activeTool === 'inspect' && !isCtrl) {
        showToast('Hold Ctrl and click on a point to pick it.');
    }
});

renderArea.addEventListener('dblclick', (e) => {
    if ((typeof measureOn !== 'undefined' && measureOn) || activeTool === 'measure') {
        e.preventDefault();
        if (typeof clearMeasure === 'function') clearMeasure();
        showToast('Measurement cleared.');
        return;
    }

    if (activeTool === 'polygon') {
        e.preventDefault();
        finishPolygonSelection();
        return;
    }

    if (treeOverlayPoints && treeOverlayPoints.visible) {
        zoomToTreeAt(e);
    }
});

renderArea.addEventListener('contextmenu', (e) => {
    e.preventDefault();

    if (activeTool === 'polygon') {
        finishPolygonSelection();
    }
});

if (closeInspect) {
    closeInspect.addEventListener('click', () => {
        if (inspectCard) inspectCard.style.display = 'none';
        clearPickedPointHighlight();
    });
}

const btnMeasureHudClear = document.getElementById('btnMeasureHudClear');
if (btnMeasureHudClear) {
    btnMeasureHudClear.addEventListener('click', (e) => {
        e.stopPropagation();
        if (typeof clearMeasure === 'function') clearMeasure();
        showToast('Measurement cleared.');
    });
}

// Quick Staging Actions from Floating Banner
if (btnQuickAssignTree) {
    btnQuickAssignTree.addEventListener('click', () => {
        if (!polygonPoints || polygonPoints.length < 3) {
            showToast('Draw a polygon first before staging Tree ID.');
            return;
        }
        const val = parseInt(quickTreeIdInput.value, 10) || 1;
        const coords2d = polygonPoints.map(p => [p.x, p.y]);
        const coords3d = polygonPoints.map(p => [p.x, p.y, p.z]);
        const edit = {
            type: 'polygon',
            coords: coords2d,
            points_3d: coords3d,
            action: 'assign_itc',
            value: val,
            label: `Tree #${val}`,
            color: '#10b981'
        };

        postJSON('/api/stage_edit', edit)
        .then(data => {
            if (data.success) {
                window.addStagedVisualPolygon(data.edit);
                clearSelection(false);
                quickTreeIdInput.value = val + 1; // Auto-increment for convenient crown drafting
                showToast(`Staged ${data.edit.label} visually. Click Commit when ready.`);
            }
        })
        .catch(err => {
            console.error('Error staging tree:', err);
            showToast('Error staging tree: ' + err.message);
        });
    });
}

if (btnQuickNoise) {
    btnQuickNoise.addEventListener('click', () => {
        if (!polygonPoints || polygonPoints.length < 3) {
            showToast('Draw a polygon first before staging noise.');
            return;
        }
        const coords2d = polygonPoints.map(p => [p.x, p.y]);
        const coords3d = polygonPoints.map(p => [p.x, p.y, p.z]);
        const edit = {
            type: 'polygon',
            coords: coords2d,
            points_3d: coords3d,
            action: 'mark_noise',
            value: 9999,
            label: 'Noise (7)',
            color: '#ef4444'
        };

        postJSON('/api/stage_edit', edit)
        .then(data => {
            if (data.success) {
                window.addStagedVisualPolygon(data.edit);
                clearSelection(false);
                showToast('Staged Noise (Class 7) visually. Click Commit when ready.');
            }
        })
        .catch(err => {
            console.error('Error staging noise:', err);
            showToast('Error staging noise: ' + err.message);
        });
    });
}

// ---------------------------------------------------------------------------
// Public API for Python/Qt Ribbon & Settings Controls
// ---------------------------------------------------------------------------
// Render modes.  Performance is what the app shipped with.  Quality trades speed for
// looks: PARABOLOID is potree's round spherical-looking splat, the size drops, HQ splat
// shading goes on and the budget goes to the top of what the ribbon offers.  Quality
// also switches sizing to FIXED, because ADAPTIVE grows coarse nodes back to large
// splats (the "huge points when zoomed out" complaint) and Fixed skips the visibility
// texture path altogether.  Balanced sits in the middle.
//
// A mode is a scene-wide change: it restyles every layer and becomes the starting style
// for the next cloud opened.  Mixing one layer in Quality with another in Performance
// reads as a rendering glitch rather than a deliberate choice.
// Quality deliberately uses round CIRCLE points rather than PARABOLOID splats: the
// paraboloid depth-correction disc reads as faceted "diamond" points at the small
// FIXED sizes Quality uses, and HQ splatting is handled separately by splatQuality.
const RENDER_MODES = {
    performance: { pointType: 'SQUARE', pointSizeType: 'ADAPTIVE', pointSize: 1.0,
                   splatQuality: 'standard', pointBudget: 2_500_000, minNodeSize: 10 },
    balanced: { pointType: 'CIRCLE', pointSizeType: 'ADAPTIVE', pointSize: 0.8,
                splatQuality: 'standard', pointBudget: 5_000_000, minNodeSize: 10 },
    quality: { pointType: 'CIRCLE', pointSizeType: 'FIXED', pointSize: 0.45,
               splatQuality: 'standard', pointBudget: 15_000_000, minNodeSize: 5 }
};

window.setRenderMode = (mode) => {
    const preset = RENDER_MODES[mode];
    if (!preset) return listLayers();
    viewerSettings.renderMode = mode;
    viewerSettings.pointType = preset.pointType;
    viewerSettings.pointSizeType = preset.pointSizeType;
    viewerSettings.pointSize = preset.pointSize;
    viewerSettings.splatQuality = preset.splatQuality;
    viewerSettings.pointBudget = preset.pointBudget;
    viewerSettings.minNodeSize = preset.minNodeSize;
    for (const pc of viewer.scene.pointclouds) {
        const style = layerStyle(pc);
        style.pointType = preset.pointType;
        style.pointSizeType = preset.pointSizeType;
        style.pointSize = preset.pointSize;
        applyMaterialSettings(pc);
    }
    // Reuse the app's own wrappers, since they know which potree calls actually take.
    for (const call of [['setPointBudget', preset.pointBudget],
                        ['setMinNodeSize', preset.minNodeSize],
                        ['setSplatQuality', preset.splatQuality]]) {
        if (typeof window[call[0]] === 'function') window[call[0]](call[1]);
    }
    viewer.render();
    showToast('Render mode: ' + mode);
    return listLayers();
};

window.getRenderMode = () => viewerSettings.renderMode || 'performance';

// The scene-wide half of the look, for the widgets that are not per-layer: budget, node
// size, splat quality and EDL all live on the viewer, so the ribbon reads them back from
// here rather than keeping a second copy of the preset table in Python.
window.getRenderSettings = () => ({
    renderMode: viewerSettings.renderMode || 'performance',
    pointBudget: viewerSettings.pointBudget,
    minNodeSize: viewerSettings.minNodeSize,
    splatQuality: viewerSettings.splatQuality,
    edlEnabled: viewerSettings.edlEnabled
});

// Size, shape and sizing mode act on the active layer only -- each cloud keeps its own
// style -- while viewerSettings keeps the value as the starting point for the next
// cloud the user opens.  updateAllPointClouds() stays for the settings that really are
// viewer-wide.
window.setPointShape = (shape) => {
    viewerSettings.pointType = shape;
    if (currentPointCloud) {
        layerStyle(currentPointCloud).pointType = shape;
        applyMaterialSettings(currentPointCloud);
    }
    viewer.render();
    showToast(`Point Type: ${shape}`);
};

window.setPointSizeType = (type) => {
    viewerSettings.pointSizeType = type;
    if (currentPointCloud) {
        layerStyle(currentPointCloud).pointSizeType = type;
        applyMaterialSettings(currentPointCloud);
    }
    viewer.render();
    showToast(`Point Sizing: ${type}`);
};

window.setPointSize = (size) => {
    viewerSettings.pointSize = Number(size);
    if (currentPointCloud) {
        layerStyle(currentPointCloud).pointSize = Number(size);
        applyMaterialSettings(currentPointCloud);
    }
    if (treeOverlayPoints && treeOverlayPoints.material) {
        treeOverlayPoints.material.size = getTreePointSize();
        treeOverlayPoints.material.needsUpdate = true;
    }
    viewer.render();
};

window.setSplatQuality = (quality) => {
    viewerSettings.splatQuality = quality;
    const isHQ = (quality === 'hq' || quality === true);
    viewer.useHQ = isHQ;
    showToast(`Splat Quality: ${isHQ ? 'High Quality (HQ)' : 'Standard'}`);
};

window.setPointBudget = (budget) => {
    viewerSettings.pointBudget = Number(budget);
    viewer.setPointBudget(Number(budget));
    showToast(`Point Budget: ${(budget / 1_000_000).toFixed(1)}M points`);
};

window.setEDLEnabled = (enabled) => {
    const isEnabled = Boolean(enabled);
    viewerSettings.edlEnabled = isEnabled;
    viewer.setEDLEnabled(isEnabled);
    showToast(`EDL: ${isEnabled ? 'Enabled' : 'Disabled'}`);
};

window.setEDLRadius = (radius) => {
    const val = Number(radius);
    viewerSettings.edlRadius = val;
    viewer.setEDLRadius(val);
};

window.setEDLStrength = (strength) => {
    const val = Number(strength);
    viewerSettings.edlStrength = val;
    viewer.setEDLStrength(val);
};

window.setEDLOpacity = (opacity) => {
    const val = Number(opacity);
    viewerSettings.edlOpacity = val;
    viewer.setEDLOpacity(val);
};

window.setColorAttribute = (attr) => {
    viewerSettings.colorMode = attr;
    if (currentPointCloud) applyColorAttribute(currentPointCloud, attr);
    updateTreeColors();
    viewer.render();
    showToast(`Color by: ${attr}`);
};

window.setMinNodeSize = (val) => {
    const num = Number(val);
    viewerSettings.minNodeSize = num;
    viewer.setMinNodeSize(num);
    showToast('Min Node Size: ' + num + ' px');
};

window.setBackground = (bg) => {
    viewerSettings.background = bg;
    viewer.setBackground(bg);
    showToast('Background: ' + bg);
};

window.getIntersectionAt = getIntersectionAt;
window.listLayers = listLayers;
window.setActiveLayer = (name) => setActiveLayer(name);
window.setLayerVisible = (name, visible) => setLayerVisible(name, visible);
window.setLayerColorAttribute = (name, attr) => setLayerColorAttribute(name, attr);
window.setLayerPointSize = (name, size) => setLayerPointSize(name, size);
window.removeLayer = (name) => removeLayer(name);
window.activeLayerName = () => activeLayerName;
window.clearSelection = clearSelection;
window.highlightPickedPoint = highlightPickedPoint;
window.clearPickedPointHighlight = clearPickedPointHighlight;

// ---------------------------------------------------------------------------
// Layer Management API
// ---------------------------------------------------------------------------
window.setPointCloudVisibility = (visible) => {
    const v = Boolean(visible);
    if (viewer.scene && viewer.scene.pointclouds) {
        for (const pc of viewer.scene.pointclouds) {
            pc.visible = v;
        }
    }
    showToast(`Point Cloud Layer: ${v ? 'Visible' : 'Hidden'}`);
};

window.setStagedAllVisibility = (visible) => {
    const v = Boolean(visible);
    for (const group of stagedVisuals.values()) {
        group.visible = v;
    }
    showToast(`Staged Trees Layer: ${v ? 'Visible' : 'Hidden'}`);
};

window.setStagedItemVisibility = (editId, visible) => {
    if (stagedVisuals.has(editId)) {
        stagedVisuals.get(editId).visible = Boolean(visible);
    }
};

window.setHighlightVisibility = (visible) => {
    if (pickedPointMarker) {
        pickedPointMarker.visible = Boolean(visible);
    }
};

window.setSelectionVisibility = (visible) => {
    const v = Boolean(visible);
    if (polygonLine) polygonLine.visible = v;
    if (activeSelectionMesh) activeSelectionMesh.visible = v;
};

window.setAllLayersVisibility = (visible) => {
    const v = Boolean(visible);
    window.setPointCloudVisibility(v);
    window.setStagedAllVisibility(v);
    window.setHighlightVisibility(v);
    window.setSelectionVisibility(v);
    showToast(`All Layers: ${v ? 'Visible' : 'Hidden'}`);
};

window.zoomToStagedEdit = (editId) => {
    if (!stagedVisuals.has(editId)) return;
    const group = stagedVisuals.get(editId);
    const box = new THREE.Box3().setFromObject(group);
    if (!box.isEmpty()) {
        const center = box.getCenter(new THREE.Vector3());
        const size = box.getSize(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z, 8);
        if (viewer.scene && viewer.scene.view) {
            viewer.scene.view.position.set(center.x, center.y - maxDim * 1.5, center.z + maxDim * 1.2);
            viewer.scene.view.lookAt(center);
            showToast('Zoomed to staged edit');
        }
    }
};

// ===========================================================================
// Full-Density Tree View
//
// The octree keeps ~127M of 213M points (1 mm Poisson decimation) for fast
// streaming. A single tree's full point set lives in the LAS master; the
// server streams it here on demand as a binary blob and we render it as a
// second, complete overlay cloud — the main octree stays as context.
// ===========================================================================

let treeOverlayPoints = null;
let treeOverlayItc = null;
let treeContextHidden = [];

// --- Trunk reconstruction cylinder -----------------------------------------
// A fitted trunk cylinder (from the Reconstruction tab) rendered in the same
// absolute-coordinate scene as the tree overlay. Translucent so the trunk points
// remain visible inside it; rim edges give a clear silhouette.
let trunkCylinderMesh = null;

window.clearTrunkCylinder = function () {
    if (!trunkCylinderMesh) return;
    if (viewer.scene && viewer.scene.scene) viewer.scene.scene.remove(trunkCylinderMesh);
    trunkCylinderMesh.traverse(o => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) o.material.dispose();
    });
    trunkCylinderMesh = null;
};

window.showTrunkCylinder = function (p) {
    window.clearTrunkCylinder();
    if (!p || !viewer.scene || !viewer.scene.scene) return;
    const radius = Number(p.radius), height = Number(p.height);
    if (!(radius > 0) || !(height > 0)) return;
    // Malformed payloads (short/missing center or axis) must not throw.
    if (!Array.isArray(p.center) || p.center.length < 3
        || !Array.isArray(p.axis) || p.axis.length < 3) return;
    const center = new THREE.Vector3(Number(p.center[0]), Number(p.center[1]), Number(p.center[2]));
    const axis = new THREE.Vector3(Number(p.axis[0]), Number(p.axis[1]), Number(p.axis[2]));
    if (axis.lengthSq() < 1e-12) return;
    axis.normalize();

    const geom = new THREE.CylinderGeometry(radius, radius, height, 48, 1, false);
    const mat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8, transparent: true, opacity: 0.20,
        depthWrite: false, side: THREE.DoubleSide
    });
    const mesh = new THREE.Mesh(geom, mat);
    // three.js cylinders are Y-axis aligned; rotate onto the fitted trunk axis.
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), axis);
    mesh.position.copy(center);
    mesh.renderOrder = 9;
    mesh.frustumCulled = false;

    // Rim edges (top/bottom circles) for a crisp outline without full triangulation.
    const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(geom, 30),
        new THREE.LineBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.85, depthWrite: false })
    );
    edges.renderOrder = 10;
    mesh.add(edges);

    viewer.scene.scene.add(mesh);
    trunkCylinderMesh = mesh;
};

// --- Per-slab fitted circles (trunk cross-sections at 1 m bands) --------------
// One ring per slab, oriented on the trunk axis, colored by radius so the taper
// up the stem is visible. Circles are added to the same absolute-coordinate
// scene as the trunk cylinder and tree overlay.
let trunkCircleGroup = null;

window.clearTrunkCircles = function () {
    if (!trunkCircleGroup) return;
    if (viewer.scene && viewer.scene.scene) viewer.scene.scene.remove(trunkCircleGroup);
    trunkCircleGroup.traverse(o => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) o.material.dispose();
    });
    trunkCircleGroup = null;
};

window.showTrunkCircles = function (bands, axisArr) {
    window.clearTrunkCircles();
    if (!bands || !bands.length || !viewer.scene || !viewer.scene.scene) return;
    const axis = axisArr && axisArr.length === 3
        ? new THREE.Vector3(Number(axisArr[0]), Number(axisArr[1]), Number(axisArr[2]))
        : new THREE.Vector3(0, 0, 1);
    if (!isFinite(axis.x) || !isFinite(axis.y) || !isFinite(axis.z) || axis.lengthSq() < 1e-12) {
        axis.set(0, 0, 1);   // degenerate fit: fall back to vertical instead of NaN quaternions
    }
    axis.normalize();
    const group = new THREE.Group();
    const radii = bands.filter(b => b.circle_world && b.circle_world.radius > 0)
                       .map(b => b.circle_world.radius);
    const rMin = radii.length ? Math.min(...radii) : 0.1;
    const rMax = radii.length ? Math.max(...radii) : 1.0;
    for (const b of bands) {
        const cw = b.circle_world;
        if (!cw || !(cw.radius > 0)) continue;
        const r = cw.radius;
        const t = rMax > rMin ? (r - rMin) / (rMax - rMin) : 0.5;
        // cold (cyan) = narrow base, hot (orange) = wide crown;
        // side-branch slabs overridden to magenta so they stand out.
        const color = b.branch
            ? new THREE.Color(0xff00ff)
            : new THREE.Color().setHSL(0.55 - 0.55 * t, 0.9, 0.55);
        // Rings only: the tree's points are already shown by the Forestry overlay.
        const ringGeom = new THREE.TorusBufferGeometry(r, 0.015, 8, 48);
        const ring = new THREE.Mesh(ringGeom, new THREE.MeshBasicMaterial({
            color, transparent: true, opacity: 0.9, depthWrite: false
        }));
        // Torus lies in the XY plane (facing +Z); orient its normal onto the trunk axis.
        ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), axis);
        ring.position.set(cw.center[0], cw.center[1], cw.center[2]);
        ring.renderOrder = 11;
        ring.frustumCulled = false;
        group.add(ring);

        // Side-branch arrow: point from the bole toward where the branch leads.
        if (b.branch && b.branch_dir) {
            const dir = new THREE.Vector3(b.branch_dir[0], b.branch_dir[1], b.branch_dir[2]);
            if (dir.lengthSq() > 1e-8) {
                dir.normalize();
                const len = Math.min(2.5, Math.max(0.6, (b.lateral || 0.5) * 1.5));
                const arrow = new THREE.ArrowHelper(
                    dir, new THREE.Vector3(cw.center[0], cw.center[1], cw.center[2]),
                    len, 0xff00ff, len * 0.25, len * 0.12);
                arrow.renderOrder = 12;
                arrow.frustumCulled = false;
                group.add(arrow);
            }
        }
    }
    viewer.scene.scene.add(group);
    trunkCircleGroup = group;
};

// Open: dim the world to just the tree. Close: bring the context back.
function hideTreeContext() {
    showTreeContext();
    viewer.scene.pointclouds.forEach(pc => {
        if (pc.visible) { pc.visible = false; treeContextHidden.push(pc); }
    });
    if (typeof stagedVisuals !== 'undefined') {
        stagedVisuals.forEach(group => {
            if (group.visible) { group.visible = false; treeContextHidden.push(group); }
        });
    }
}

function showTreeContext() {
    treeContextHidden.forEach(o => { o.visible = true; });
    treeContextHidden = [];
}

function treeColorLUT(t) {
    const s = Math.min(1, Math.max(0, t)) * (VIRIDIS16.length - 1);
    const i = Math.floor(s);
    const f = s - i;
    const a = VIRIDIS16[i];
    const b = VIRIDIS16[Math.min(VIRIDIS16.length - 1, i + 1)];
    return [(a[0] + (b[0] - a[0]) * f) / 255, (a[1] + (b[1] - a[1]) * f) / 255, (a[2] + (b[2] - a[2]) * f) / 255];
}

let treeRawData = null;
let treeColorMode = 'auto';
let treePointSizeUser = 1.0;

// ---- Tree bounding box + measurement (Forestry tab) ----
let treeBBoxHelper = null;
let treeBBoxLabel = null;
let treeOverlayTargetBBox = null;   // world-space {min,max} of the target tree
window.treeBBoxEnabled = true;      // bounding box visible by default

function treeTextSprite(text, scaleBase) {
    let canvas = document.createElement('canvas');
    let ctx = canvas.getContext('2d');
    ctx.font = 'bold 72px sans-serif';
    const w = Math.min(900, ctx.measureText(text).width + 44);
    canvas = document.createElement('canvas');
    canvas.width = Math.ceil(w); canvas.height = 110;
    ctx = canvas.getContext('2d');
    ctx.fillStyle = 'rgba(10,14,20,0.78)';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.font = 'bold 72px sans-serif';
    ctx.fillStyle = '#ffd27f';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, 22, canvas.height / 2);
    const tex = new THREE.CanvasTexture(canvas);
    tex.minFilter = THREE.LinearFilter;
    const mat = new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true });
    const sprite = new THREE.Sprite(mat);
    const s = scaleBase || 1.4;
    sprite.scale.set(s * (canvas.width / canvas.height), s, 1);
    sprite.renderOrder = 30;
    return sprite;
}

function showTreeBBox() {
    if (treeBBoxHelper) {
        viewer.scene.scene.remove(treeBBoxHelper);
        treeBBoxHelper.geometry.dispose();
        treeBBoxHelper.material.dispose();
        treeBBoxHelper = null;
    }
    if (treeBBoxLabel) {
        viewer.scene.scene.remove(treeBBoxLabel);
        treeBBoxLabel.material.map.dispose();
        treeBBoxLabel.material.dispose();
        treeBBoxLabel = null;
    }
    if (!treeOverlayTargetBBox || window.treeBBoxEnabled === false) {
        viewer.render();
        return;
    }
    const b = treeOverlayTargetBBox;
    const box = new THREE.Box3(new THREE.Vector3(...b.min), new THREE.Vector3(...b.max));
    treeBBoxHelper = new THREE.Box3Helper(box, new THREE.Color(0xffaa33));
    treeBBoxHelper.renderOrder = 29;
    treeBBoxHelper.frustumCulled = false;
    viewer.scene.scene.add(treeBBoxHelper);

    const h = b.max[2] - b.min[2];
    treeBBoxLabel = treeTextSprite(`H ${h.toFixed(2)} m`, Math.min(0.8, Math.max(0.25, h * 0.04)));
    treeBBoxLabel.position.set(b.min[0], b.min[1], b.max[2]);
    viewer.scene.scene.add(treeBBoxLabel);
    viewer.render();
}

window.setTreeBBox = function (visible) {
    window.treeBBoxEnabled = visible !== false;
    showTreeBBox();
};

// ---- 3D Measurement System (Ribbon & Forestry) ----
let measureOn = false;
let measurePts = [];
let measureObjs = [];
let measureMarkers = [];
let measureDistanceBadge = null;

function createMeasureBadge(message, colorStr = '#38bdf8', scaleBase = 1.0) {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    ctx.font = 'bold 36px system-ui, -apple-system, sans-serif';
    const textWidth = ctx.measureText(message).width;
    const padX = 30;
    const canvasWidth = Math.max(160, Math.ceil(textWidth + padX * 2));
    const canvasHeight = 72;
    canvas.width = canvasWidth;
    canvas.height = canvasHeight;

    ctx.font = 'bold 36px system-ui, -apple-system, sans-serif';
    ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
    if (ctx.roundRect) {
        ctx.roundRect(4, 4, canvasWidth - 8, canvasHeight - 8, 12);
    } else {
        ctx.rect(4, 4, canvasWidth - 8, canvasHeight - 8);
    }
    ctx.fill();

    ctx.strokeStyle = colorStr;
    ctx.lineWidth = 4;
    if (ctx.roundRect) {
        ctx.roundRect(4, 4, canvasWidth - 8, canvasHeight - 8, 12);
    } else {
        ctx.rect(4, 4, canvasWidth - 8, canvasHeight - 8);
    }
    ctx.stroke();

    ctx.fillStyle = '#ffffff';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(message, canvasWidth / 2, canvasHeight / 2);

    const texture = new THREE.CanvasTexture(canvas);
    texture.minFilter = THREE.LinearFilter;
    const mat = new THREE.SpriteMaterial({ map: texture, depthTest: false, depthWrite: false, transparent: true });
    const sprite = new THREE.Sprite(mat);
    const aspect = canvasWidth / canvasHeight;
    const h = scaleBase || 1.2;
    sprite.scale.set(h * aspect, h, 1.0);
    sprite.userData = { aspect };
    sprite.renderOrder = 10005;
    return sprite;
}

function createMeasureMarker(pos, labelText, colorHex, colorStr) {
    const group = new THREE.Group();
    group.position.set(pos.x, pos.y, pos.z);

    // 1. Central Core Sphere (exact point coordinate)
    const sphereGeom = new THREE.SphereGeometry(0.28, 16, 16);
    const sphereMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        depthTest: false,
        depthWrite: false
    });
    const sphere = new THREE.Mesh(sphereGeom, sphereMat);
    sphere.renderOrder = 10001;
    group.add(sphere);

    // 2. Camera-Facing Reticle Sub-Group
    const reticleGroup = new THREE.Group();
    const ringGeom = new THREE.RingGeometry(0.48, 0.72, 32);
    const ringMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        side: THREE.DoubleSide,
        depthTest: false,
        depthWrite: false,
        transparent: true,
        opacity: 0.9
    });
    const ring = new THREE.Mesh(ringGeom, ringMat);
    ring.renderOrder = 10002;
    reticleGroup.add(ring);
    group.add(reticleGroup);

    // 3. Dynamic Leader Line
    const poleGeom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(0, 2.6, 0)
    ]);
    const poleMat = new THREE.LineBasicMaterial({
        color: colorHex,
        depthTest: false,
        depthWrite: false
    });
    const pole = new THREE.Line(poleGeom, poleMat);
    pole.renderOrder = 10002;
    group.add(pole);

    // 4. Floating Badge Sprite
    const badge = createMeasureBadge(labelText, colorStr, 0.9);
    badge.position.set(0, 3.2, 0);
    group.add(badge);

    overlayScene.add(group);
    measureObjs.push(group);

    const markerData = { group, reticleGroup, pole, badge };
    measureMarkers.push(markerData);
    return markerData;
}

function handleMeasureClick(worldPoint) {
    // If a full pair is already measured, start fresh with the new point
    if (measurePts.length >= 2) {
        clearMeasure(false);
    }

    if (measurePts.length === 1) {
        // Prevent clicking identical point twice
        if (worldPoint.distanceTo(measurePts[0]) < 0.02) {
            showToast('Point too close to Point 1. Hold Ctrl and click a different point to measure.');
            return;
        }
    }

    measurePts.push(worldPoint.clone());

    const hud = document.getElementById('measureHud');
    const hudText = document.getElementById('measureHudText');
    const hudSubtext = document.getElementById('measureHudSubtext');
    if (hud) hud.style.display = 'flex';

    if (measurePts.length === 1) {
        // Point 1 Highlight
        createMeasureMarker(worldPoint, 'Point 1', 0x22c55e, '#22c55e');
        if (hudText) hudText.innerHTML = `Point 1: <span style="color:#22c55e; font-weight:700;">(${worldPoint.x.toFixed(2)}, ${worldPoint.y.toFixed(2)}, ${worldPoint.z.toFixed(2)})</span>`;
        if (hudSubtext) hudSubtext.textContent = 'Hold Ctrl and click Point 2 to complete measurement';
        showToast(`Point 1 selected at (${worldPoint.x.toFixed(2)}, ${worldPoint.y.toFixed(2)}, ${worldPoint.z.toFixed(2)})`);

        postJSON('/api/event', {
            event: 'console_log',
            category: 'MEASURE',
            msg: `Point 1 selected at (${worldPoint.x.toFixed(2)}, ${worldPoint.y.toFixed(2)}, ${worldPoint.z.toFixed(2)}) — Hold Ctrl and click Point 2 to complete measurement.`,
            level: 'info'
        }).catch(() => {});
    } else if (measurePts.length === 2) {
        const p1 = measurePts[0];
        const p2 = measurePts[1];

        // Point 2 Highlight
        createMeasureMarker(worldPoint, 'Point 2', 0x38bdf8, '#38bdf8');

        // Draw 3D Connecting Line with local origin at p1 (eliminates 32-bit float truncation jitter on geospatial coords)
        const delta = p2.clone().sub(p1);
        let line;
        if (typeof Line2 === 'function' && typeof LineGeometry === 'function' && typeof LineMaterial === 'function') {
            const lineGeo = new LineGeometry();
            lineGeo.setPositions([0, 0, 0, delta.x, delta.y, delta.z]);
            const canvas = viewer.renderer ? viewer.renderer.domElement : renderArea;
            const width = canvas ? (canvas.clientWidth || window.innerWidth) : 1000;
            const height = canvas ? (canvas.clientHeight || window.innerHeight) : 1000;
            const lineMat = new LineMaterial({
                color: 0xffeb3b,
                linewidth: 3.5,
                resolution: new THREE.Vector2(width, height),
                depthTest: false,
                depthWrite: false,
                transparent: false
            });
            line = new Line2(lineGeo, lineMat);
        } else {
            const lineGeo = new THREE.BufferGeometry().setFromPoints([
                new THREE.Vector3(0, 0, 0),
                delta
            ]);
            const lineMat = new THREE.LineBasicMaterial({
                color: 0xffeb3b,
                depthTest: false,
                depthWrite: false,
                transparent: false
            });
            line = new THREE.Line(lineGeo, lineMat);
        }
        line.position.copy(p1);
        line.renderOrder = 10003;
        overlayScene.add(line);
        measureObjs.push(line);

        // Distance calculations
        const d3D = p1.distanceTo(p2);
        const dXY = Math.hypot(p2.x - p1.x, p2.y - p1.y);
        const dZ = Math.abs(p2.z - p1.z);

        // Midpoint 3D Billboard Badge
        const mid = p1.clone().add(p2).multiplyScalar(0.5);
        measureDistanceBadge = createMeasureBadge(`${d3D.toFixed(2)} m (ΔZ ${dZ.toFixed(2)} m)`, '#facc15', 1.2);
        measureDistanceBadge.position.copy(mid);
        measureDistanceBadge.position.z += 0.4;
        overlayScene.add(measureDistanceBadge);
        measureObjs.push(measureDistanceBadge);

        if (hudText) {
            hudText.innerHTML = `Distance: <span style="color:#facc15; font-size:15px; font-weight:800;">${d3D.toFixed(3)} m</span> &nbsp;|&nbsp; Horiz: <strong>${dXY.toFixed(3)} m</strong> &nbsp;|&nbsp; Vert (ΔZ): <strong>${dZ.toFixed(3)} m</strong>`;
        }
        if (hudSubtext) {
            hudSubtext.textContent = `P1: (${p1.x.toFixed(2)}, ${p1.y.toFixed(2)}, ${p1.z.toFixed(2)}) → P2: (${p2.x.toFixed(2)}, ${p2.y.toFixed(2)}, ${p2.z.toFixed(2)}) • Hold Ctrl and click any point to measure next pair`;
        }
        showToast(`Measured: 3D = ${d3D.toFixed(3)} m | ΔXY = ${dXY.toFixed(3)} m | ΔZ = ${dZ.toFixed(3)} m`);

        postJSON('/api/event', {
            event: 'measurement_completed',
            category: 'MEASURE',
            distance_3d: d3D,
            distance_xy: dXY,
            delta_z: dZ,
            p1: { x: p1.x, y: p1.y, z: p1.z },
            p2: { x: p2.x, y: p2.y, z: p2.z },
            msg: `Measured: 3D = ${d3D.toFixed(3)} m | Horiz (ΔXY) = ${dXY.toFixed(3)} m | Vert (ΔZ) = ${dZ.toFixed(3)} m | P1: (${p1.x.toFixed(2)}, ${p1.y.toFixed(2)}, ${p1.z.toFixed(2)}) → P2: (${p2.x.toFixed(2)}, ${p2.y.toFixed(2)}, ${p2.z.toFixed(2)})`,
            level: 'success'
        }).catch(() => {});
    }

    viewer.render();
}

function clearMeasure(notify = true) {
    const hadMeasurement = Boolean(measurePts && measurePts.length > 0);
    for (const obj of measureObjs) {
        overlayScene.remove(obj);
        obj.traverse(child => {
            if (child.geometry) child.geometry.dispose();
            if (child.material) {
                if (child.material.map) child.material.map.dispose();
                child.material.dispose();
            }
        });
    }
    measureObjs = [];
    measurePts = [];
    measureMarkers = [];
    measureDistanceBadge = null;

    const hudText = document.getElementById('measureHudText');
    const hudSubtext = document.getElementById('measureHudSubtext');
    if (hudText) hudText.textContent = 'Measure Mode Active';
    if (hudSubtext) hudSubtext.textContent = 'Hold Ctrl and click Point 1 on point cloud to begin';

    if (notify && hadMeasurement) {
        postJSON('/api/event', {
            event: 'console_log',
            category: 'MEASURE',
            msg: 'Measurement cleared.',
            level: 'info'
        }).catch(() => {});
    }

    viewer.render();
}

window.clearTreeMeasure = clearMeasure;

window.setTreeMeasure = function (on) {
    measureOn = Boolean(on);
    const hud = document.getElementById('measureHud');
    if (measureOn) {
        activeTool = 'measure';
        if (hud) hud.style.display = 'flex';
        renderArea.style.cursor = 'crosshair';
        const hudText = document.getElementById('measureHudText');
        const hudSubtext = document.getElementById('measureHudSubtext');
        if (hudText && !measurePts.length) hudText.textContent = 'Measure Mode Active';
        if (hudSubtext && !measurePts.length) hudSubtext.textContent = 'Hold Ctrl and click Point 1 on point cloud to begin';
    } else {
        if (hud) hud.style.display = 'none';
        clearMeasure(false);
        if (activeTool === 'measure') {
            activeTool = 'nav';
            renderArea.style.cursor = 'default';
        }
    }
};
// ---- end bounding box + measurement ----

// Neighbor Stand Filter State (Exclusive to Forestry Tab)
let treeFilterActive = false;
let treeFilterMode = false;
let treeFilterSelectedIds = new Set();
let treeActiveFilteredData = null;

function getStandTreeList() {
    if (!treeRawData) return [];
    if (treeRawData.isAllPoints && treeRawData.serverTrees && treeRawData.serverTrees.length > 0) {
        return treeRawData.serverTrees;
    }
    const { count, targetCount, neighborCount, scalars, ff3dTrees, isSegmented, isAllPoints, classification } = treeRawData;
    const tidArr = scalars ? (scalars.itc || scalars.tree_id || scalars.treeID) : null;

    const treeCounts = new Map();
    const isSeg = Boolean(isSegmented || (ff3dTrees && ff3dTrees > 0));

    if (isAllPoints) {
        if (tidArr) {
            for (let i = 0; i < count; i++) {
                const tid = Math.round(tidArr[i]);
                treeCounts.set(tid, (treeCounts.get(tid) || 0) + 1);
            }
        } else if (classification) {
            for (let i = 0; i < count; i++) {
                const cls = classification[i];
                treeCounts.set(cls, (treeCounts.get(cls) || 0) + 1);
            }
        } else {
            treeCounts.set(0, count);
        }
    } else if (isSeg && tidArr) {
        for (let i = 0; i < count; i++) {
            const tid = Math.round(tidArr[i]);
            treeCounts.set(tid, (treeCounts.get(tid) || 0) + 1);
        }
    } else {
        // Target tree points:
        treeCounts.set(treeOverlayItc, targetCount);

        // Neighbor points:
        if (tidArr && neighborCount > 0) {
            for (let i = targetCount; i < count; i++) {
                const tid = Math.round(tidArr[i]);
                treeCounts.set(tid, (treeCounts.get(tid) || 0) + 1);
            }
        } else if (neighborCount > 0) {
            treeCounts.set(0, neighborCount);
        }
    }

    const hasTid = Boolean(tidArr);
    const list = [];
    for (const [tid, ptCount] of treeCounts.entries()) {
        if (isSeg && tid === treeOverlayItc && ptCount <= 0) {
            continue;
        }
        let isTarget = false;
        if (!isAllPoints && !isSeg && tid === treeOverlayItc && treeOverlayItc > 0) {
            isTarget = true;
        }
        list.push({
            id: tid,
            isTarget: isTarget,
            count: ptCount,
            isClass: Boolean(isAllPoints && !hasTid && classification)
        });
    }
    list.sort((a, b) => {
        if (a.isTarget) return -1;
        if (b.isTarget) return 1;
        if (a.id <= 0) return 1;
        if (b.id <= 0) return -1;
        return b.count - a.count;
    });
    return list;
}

window.getStandTrees = getStandTreeList;

window.setTreeFilterMode = function (enabled) {
    treeFilterMode = !!enabled;
    // Entering filter mode starts from a clean slate: every tree unselected
    if (treeFilterMode) treeFilterSelectedIds = new Set();
    if (renderArea) {
        renderArea.style.cursor = treeFilterMode ? 'pointer' : 'default';
    }
    updateStandFilterHud();
    updateTreeColors();
    showToast(treeFilterMode ? 'Filter Mode ON: Click trees in 3D to select/deselect them' : 'Filter Mode OFF');
};

window.isTreeFilterMode = function () {
    return treeFilterMode;
};

window.setTreeFilterSelection = function (treeIds) {
    treeFilterSelectedIds = new Set((treeIds || []).map(Number));
    updateStandFilterHud();
    updateTreeColors();
};

window.toggleTreeFilterId = function (tid) {
    const num = Number(tid);
    if (treeFilterSelectedIds.has(num)) {
        treeFilterSelectedIds.delete(num);
    } else {
        treeFilterSelectedIds.add(num);
    }
    updateStandFilterHud();
    updateTreeColors();
    postJSON('/api/event', {
        event: 'tree_filter_selection_changed',
        selected_ids: Array.from(treeFilterSelectedIds),
        toggled_id: num,
        is_selected: treeFilterSelectedIds.has(num)
    }).catch(() => {});

    const activeData = treeActiveFilteredData || treeRawData;
    const hasTid = activeData && activeData.scalars && (activeData.scalars.itc || activeData.scalars.tree_id || activeData.scalars.treeID);
    let label;
    if (activeData && activeData.isAllPoints && !hasTid && activeData.classification) {
        label = formatClassName(num);
    } else {
        label = num === 0 ? 'Canopy / Ground' : `Tree #${num}`;
    }
    showToast(`${label} ${treeFilterSelectedIds.has(num) ? 'selected' : 'deselected'} (${treeFilterSelectedIds.size} trees selected for filter)`);
};

function pickTreeInStand(e) {
    if (!treeOverlayPoints || !treeRawData) return;
    const rect = renderArea.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const clickY = e.clientY - rect.top;
    const camera = viewer.scene.getActiveCamera();
    if (!camera) return;

    const mouse = new THREE.Vector2(
        (clickX / rect.width) * 2 - 1,
        -(clickY / rect.height) * 2 + 1
    );
    const raycaster = new THREE.Raycaster();
    const ptSize = getTreePointSize();
    raycaster.params.Points.threshold = Math.max(0.35, ptSize * 0.45);
    raycaster.setFromCamera(mouse, camera);
    const intersects = raycaster.intersectObject(treeOverlayPoints);
    if (intersects && intersects.length > 0) {
        // Project all candidates to screen coordinates to find the point closest to the mouse cursor
        let bestCandidate = null;
        let minScreenDist = Infinity;

        for (const hit of intersects) {
            const ndc = hit.point.clone().project(camera);
            const px = ((ndc.x + 1) / 2) * rect.width;
            const py = ((-ndc.y + 1) / 2) * rect.height;
            const sDist = Math.hypot(px - clickX, py - clickY);

            // Favor hit closest to cursor on screen. If two hits are within 2.5px, pick the one closer to the ray.
            if (sDist < minScreenDist - 2.5 ||
                (Math.abs(sDist - minScreenDist) <= 2.5 && hit.distanceToRay < (bestCandidate ? bestCandidate.hit.distanceToRay : Infinity))) {
                minScreenDist = sDist;
                bestCandidate = { hit, sDist };
            }
        }

        if (bestCandidate && minScreenDist <= 32) {
            const hitIdx = bestCandidate.hit.index;
            const activeData = treeActiveFilteredData || treeRawData;
            const tidArr = activeData.scalars ? (activeData.scalars.itc || activeData.scalars.tree_id || activeData.scalars.treeID) : null;
            let hitTid = 0;
            if (activeData.isAllPoints) {
                if (tidArr) {
                    hitTid = Math.round(tidArr[hitIdx]);
                } else if (activeData.classification) {
                    hitTid = activeData.classification[hitIdx];
                }
            } else if (hitIdx < activeData.targetCount) {
                hitTid = treeOverlayItc;
            } else if (tidArr) {
                hitTid = Math.round(tidArr[hitIdx]);
            }
            window.toggleTreeFilterId(hitTid);
        } else {
            showToast('No tree point hit under cursor');
        }
    } else {
        showToast('No tree point hit under cursor');
    }
}

function zoomToTreeAt(e) {
    if (!treeOverlayPoints || !treeOverlayPoints.visible || !viewer.scene || !viewer.scene.view) return;
    const rect = renderArea.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const clickY = e.clientY - rect.top;
    const camera = viewer.scene.getActiveCamera();
    if (!camera) return;

    const mouse = new THREE.Vector2(
        (clickX / rect.width) * 2 - 1,
        -(clickY / rect.height) * 2 + 1
    );

    const raycaster = new THREE.Raycaster();
    const ptSize = getTreePointSize();
    raycaster.params.Points.threshold = Math.max(0.4, ptSize * 0.55);
    raycaster.setFromCamera(mouse, camera);

    const intersects = raycaster.intersectObject(treeOverlayPoints);
    if (!intersects || intersects.length === 0) return;

    let bestHit = null;
    let minScreenDist = Infinity;
    for (const hit of intersects) {
        const ndc = hit.point.clone().project(camera);
        const px = ((ndc.x + 1) / 2) * rect.width;
        const py = ((-ndc.y + 1) / 2) * rect.height;
        const sDist = Math.hypot(px - clickX, py - clickY);
        if (sDist < minScreenDist) {
            minScreenDist = sDist;
            bestHit = hit;
        }
    }

    if (!bestHit || minScreenDist > 40) return;

    const targetPos = bestHit.point;
    const view = viewer.scene.view;
    const currentRadius = view.radius || 15.0;
    const targetRadius = Math.max(1.5, Math.min(currentRadius * 0.4, 7.0));
    const d = view.direction.clone().multiplyScalar(-targetRadius);
    const endPosition = new THREE.Vector3().addVectors(targetPos, d);

    const startPos = view.position.clone();
    const startRadius = currentRadius;
    const animationDuration = 500;

    if (typeof TWEEN !== 'undefined') {
        const tweenObj = { t: 0 };
        const tween = new TWEEN.Tween(tweenObj)
            .to({ t: 1 }, animationDuration)
            .easing(TWEEN.Easing.Quartic.Out)
            .onUpdate(() => {
                const t = tweenObj.t;
                view.position.lerpVectors(startPos, endPosition, t);
                view.radius = (1 - t) * startRadius + t * targetRadius;
                if (viewer.setMoveSpeed) viewer.setMoveSpeed(view.radius);
                viewer.render();
            })
            .start();
    } else {
        view.position.copy(endPosition);
        view.radius = targetRadius;
        if (viewer.setMoveSpeed) viewer.setMoveSpeed(view.radius);
        viewer.render();
    }
}

window.applyTreeFilter = function (treeIds) {
    if (!treeOverlayPoints || !treeRawData) return;
    const allowed = new Set((treeIds ? treeIds : Array.from(treeFilterSelectedIds)).map(Number));
    if (allowed.size === 0) {
        showToast('Select at least one tree to keep.');
        return;
    }
    treeFilterSelectedIds = allowed;
    treeFilterActive = true;

    const { count, targetCount, neighborCount, xyz, rgb, intensity, classification, scalars, isAllPoints } = treeRawData;
    const tidArr = scalars ? (scalars.itc || scalars.tree_id || scalars.treeID) : null;

    const keepIndices = [];
    for (let i = 0; i < count; i++) {
        let tid = 0;
        if (isAllPoints) {
            if (tidArr) {
                tid = Math.round(tidArr[i]);
            } else if (classification) {
                tid = classification[i];
            }
        } else {
            tid = (i < targetCount) ? treeOverlayItc : (tidArr ? Math.round(tidArr[i]) : 0);
        }
        if (allowed.has(tid)) {
            keepIndices.push(i);
        }
    }

    if (keepIndices.length === 0) {
        showToast('No points match the selected trees.');
        return;
    }

    const filteredCount = keepIndices.length;
    const newXyz = new Float32Array(filteredCount * 3);
    for (let j = 0; j < filteredCount; j++) {
        const src = keepIndices[j];
        newXyz[j * 3] = xyz[src * 3];
        newXyz[j * 3 + 1] = xyz[src * 3 + 1];
        newXyz[j * 3 + 2] = xyz[src * 3 + 2];
    }

    const filteredScalars = {};
    if (scalars) {
        for (const [k, arr] of Object.entries(scalars)) {
            const newArr = new Float32Array(filteredCount);
            for (let j = 0; j < filteredCount; j++) {
                newArr[j] = arr[keepIndices[j]];
            }
            filteredScalars[k] = newArr;
        }
    }

    let filteredRgb = null;
    if (rgb) {
        filteredRgb = new Uint8Array(filteredCount * 3);
        for (let j = 0; j < filteredCount; j++) {
            const src = keepIndices[j];
            filteredRgb[j * 3] = rgb[src * 3];
            filteredRgb[j * 3 + 1] = rgb[src * 3 + 1];
            filteredRgb[j * 3 + 2] = rgb[src * 3 + 2];
        }
    }

    let filteredIntensity = null;
    if (intensity) {
        filteredIntensity = new Uint16Array(filteredCount);
        for (let j = 0; j < filteredCount; j++) {
            filteredIntensity[j] = intensity[keepIndices[j]];
        }
    }

    let filteredClassification = null;
    if (classification) {
        filteredClassification = new Uint8Array(filteredCount);
        for (let j = 0; j < filteredCount; j++) {
            filteredClassification[j] = classification[keepIndices[j]];
        }
    }

    const geom = treeOverlayPoints.geometry;
    geom.setAttribute('position', new THREE.BufferAttribute(newXyz, 3));
    geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(filteredCount * 3), 3));
    geom.computeBoundingSphere();
    geom.computeBoundingBox();

    treeActiveFilteredData = {
        count: filteredCount,
        targetCount: keepIndices.filter(idx => idx < targetCount).length,
        neighborCount: keepIndices.filter(idx => idx >= targetCount).length,
        xyz: newXyz,
        rgb: filteredRgb,
        intensity: filteredIntensity,
        classification: filteredClassification,
        scalars: filteredScalars,
        bboxMin: treeRawData.bboxMin,
        bboxMax: treeRawData.bboxMax
    };

    treeOverlayPoints.frustumCulled = false;
    updateTreeColors();
    viewer.render();
    updateStandFilterHud();
    showToast(`Filter applied: keeping ${allowed.size} tree(s) (${filteredCount.toLocaleString()} pts)`);
    postJSON('/api/event', {
        event: 'tree_filter_applied',
        filtered_count: filteredCount,
        allowed_trees: Array.from(allowed)
    }).catch(() => {});
};

window.resetTreeFilter = function () {
    if (!treeOverlayPoints || !treeRawData) return;
    treeFilterActive = false;
    treeActiveFilteredData = null;
    treeFilterSelectedIds = new Set(getStandTreeList().map(t => t.id));

    const { count, xyz } = treeRawData;
    const geom = treeOverlayPoints.geometry;
    geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(xyz), 3));
    geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(count * 3), 3));
    geom.computeBoundingSphere();
    geom.computeBoundingBox();
    treeOverlayPoints.frustumCulled = false;

    updateTreeColors();
    viewer.render();
    updateStandFilterHud();
    showToast(`Filter reset: all ${count.toLocaleString()} stand points restored`);
    postJSON('/api/event', {
        event: 'tree_filter_reset',
        count: count
    }).catch(() => {});
};

function updateStandFilterHud() {
    // HUD moved to application top menu bar
}

function getTreePointSize() {
    const userSize = (treePointSizeUser !== null && treePointSizeUser !== undefined)
        ? treePointSizeUser
        : (Number(viewerSettings.pointSize) || 1.0);
    return Math.max(0.04, userSize * 0.08);
}

window.setTreePointSize = function (size) {
    const val = Number(size);
    if (!isNaN(val) && val > 0) {
        treePointSizeUser = val;
        if (treeOverlayPoints && treeOverlayPoints.material) {
            treeOverlayPoints.material.size = getTreePointSize();
            treeOverlayPoints.material.needsUpdate = true;
            viewer.render();
        }
    }
};

window.setTreeColorMode = function (mode) {
    treeColorMode = mode || 'auto';
    updateTreeColors();
};

function getClassificationColor(cls) {
    if (window.Potree && Potree.ClassificationScheme && Potree.ClassificationScheme.DEFAULT) {
        const item = Potree.ClassificationScheme.DEFAULT[cls] || Potree.ClassificationScheme.DEFAULT.DEFAULT;
        if (item && item.color) {
            return [item.color[0], item.color[1], item.color[2]];
        }
    }
    switch (Number(cls)) {
        case 2: return [0.48, 0.27, 0.14]; // Ground (rich earthy brown)
        case 3: return [0.0, 1.0, 0.0];    // Low veg (light green)
        case 4: return [0.0, 0.8, 0.0];    // Medium veg (green)
        case 5: return [0.0, 0.5, 0.0];    // High veg (dark forest green)
        case 6: return [1.0, 0.66, 0.0];   // Building (orange)
        case 7: return [1.0, 0.0, 0.0];    // Noise (red)
        case 9: return [0.0, 0.4, 0.9];    // Water (blue)
        default: return [0.5, 0.5, 0.5];
    }
}

function elevationColorLUT(t) {
    const clamped = Math.min(1.0, Math.max(0.0, t));
    const h = (1.0 - clamped) * 0.66;
    let r, g, b;
    let i = Math.floor(h * 6);
    let f = h * 6 - i;
    let p = 0.95 * (1 - 0.9);
    let q = 0.95 * (1 - 0.9 * f);
    let tt = 0.95 * (1 - 0.9 * (1 - f));
    switch (i % 6) {
        case 0: r = 0.95; g = tt; b = p; break;
        case 1: r = q; g = 0.95; b = p; break;
        case 2: r = p; g = 0.95; b = tt; break;
        case 3: r = p; g = q; b = 0.95; break;
        case 4: r = tt; g = p; b = 0.95; break;
        case 5: r = 0.95; g = p; b = q; break;
    }
    return [r, g, b];
}

function hslToRgb(h, s, l) {
    let r, g, b;
    if (s === 0) {
        r = g = b = l;
    } else {
        const hue2rgb = (p, q, t) => {
            let val = t;
            if (val < 0) val += 1;
            if (val > 1) val -= 1;
            if (val < 1/6) return p + (q - p) * 6 * val;
            if (val < 1/2) return q;
            if (val < 2/3) return p + (q - p) * (2/3 - val) * 6;
            return p;
        };
        const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
        const p = 2 * l - q;
        r = hue2rgb(p, q, h + 1/3);
        g = hue2rgb(p, q, h);
        b = hue2rgb(p, q, h - 1/3);
    }
    return [r, g, b];
}

function getNeighborTreeColor(tid, isGround) {
    if (isGround || tid <= 0) return TREE_GROUND_RGB.slice();
    // Shared single-source palette (B11): identical maths to the fork shader's
    // getStemcls — HSV(hue, 0.88, 0.96), golden-ratio hue over [45°, 375°].
    return treeColorRGB(tid);
}

function updateTreeColors() {
    if (!treeOverlayPoints || !treeRawData) return;
    const activeData = treeActiveFilteredData || treeRawData;
    const { count, targetCount, neighborCount, rgb, intensity, classification, xyz, bboxMin, bboxMax, scalars } = activeData;
    const colorAttr = treeOverlayPoints.geometry.attributes.color;
    if (!colorAttr) return;
    const colors = colorAttr.array;

    let mode = treeColorMode;
    if (!mode || mode === 'auto') {
        mode = viewerSettings.colorMode || 'rgba';
    }

    const normKey = (k) => String(k || '').toLowerCase().replace(/[\s_-]/g, '');
    const nMode = normKey(mode);

    // 1. Tree ID / ITC mode: color all trees (target tree and neighbor trees) by distinct Tree ID
    const isTreeIdMode = ['itc', 'treeid', 'tree_id', 'trees', 'tree'].includes(nMode);
    if (isTreeIdMode) {
        const isSeg = Boolean(activeData.isSegmented || (activeData.ff3dTrees && activeData.ff3dTrees > 0) || activeData.isAllPoints);
        const tCount = isSeg ? 0 : (targetCount || (count - (neighborCount || 0)));
        const tidArr = scalars ? (scalars.itc || scalars.tree_id || scalars.treeID) : null;
        for (let i = 0; i < count; i++) {
            let tid = 0;
            if (activeData.isAllPoints) {
                tid = tidArr ? Math.round(tidArr[i]) : (classification ? classification[i] : 0);
            } else if (isSeg && tidArr) {
                tid = Math.round(tidArr[i]);
            } else if (i < tCount) {
                tid = (tidArr ? Math.round(tidArr[i]) : treeOverlayItc) || 1;
            } else {
                tid = tidArr ? Math.round(tidArr[i]) : 0;
            }
            // Ground determination:
            // Point is ground if ASPRS classification == 2 or tid <= 0 (unassigned / ground from FF3D)
            const isGround = (classification && classification[i] === 2) || (tid <= 0);
            if (!isGround && tid <= 0) {
                // Surrounding unsegmented canopy/vegetation (not ground, but has no discrete tree id):
                // render lush vegetation green so it is never mistaken for brown ground!
                colors[i * 3] = 0.18; colors[i * 3 + 1] = 0.65; colors[i * 3 + 2] = 0.28;
            } else {
                const c = getNeighborTreeColor(tid, isGround);
                colors[i * 3] = c[0]; colors[i * 3 + 1] = c[1]; colors[i * 3 + 2] = c[2];
            }
        }
    } else {
        // 2. Extra scalar field matching (e.g. return number, tree_score, ndvi, gps-time, semantic_pred, etc.)
        let matchedScalar = null;
        let matchedScalarName = null;
        if (scalars) {
            for (const [sname, sarr] of Object.entries(scalars)) {
                if (normKey(sname) === nMode) {
                    matchedScalar = sarr;
                    matchedScalarName = sname;
                    break;
                }
            }
        }

        if (matchedScalar && !['elevation', 'height', 'classification', 'intensity', 'intensitygradient', 'green', 'viridis', 'rgba', 'rgb', 'color'].includes(nMode)) {
            let lo = Infinity, hi = -Infinity;
            let globalAttr = null;
            if (currentPointCloud && currentPointCloud.getAttribute && matchedScalarName) {
                globalAttr = currentPointCloud.getAttribute(matchedScalarName);
            }
            if (globalAttr && Array.isArray(globalAttr.range) && globalAttr.range.length >= 2 && Number.isFinite(globalAttr.range[0]) && Number.isFinite(globalAttr.range[1])) {
                lo = globalAttr.range[0];
                hi = globalAttr.range[1];
            } else {
                for (let i = 0; i < count; i++) {
                    const v = matchedScalar[i];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
            }
            const span = Math.max(0.0001, hi - lo);
            for (let i = 0; i < count; i++) {
                const t = Math.min(1.0, Math.max(0.0, (matchedScalar[i] - lo) / span));
                const c = treeColorLUT(t);
                colors[i * 3] = c[0]; colors[i * 3 + 1] = c[1]; colors[i * 3 + 2] = c[2];
            }
        } else if (nMode === 'classification') {
            const clsArr = classification || (matchedScalar && nMode === 'classification' ? matchedScalar : null);
            if (clsArr) {
                for (let i = 0; i < count; i++) {
                    const c = getClassificationColor(clsArr[i]);
                    colors[i * 3] = c[0]; colors[i * 3 + 1] = c[1]; colors[i * 3 + 2] = c[2];
                }
            } else {
                const zSpan = Math.max(0.1, bboxMax[2] - bboxMin[2]);
                for (let i = 0; i < count; i++) {
                    const t = Math.min(1.0, Math.max(0.0, (xyz[i * 3 + 2] - bboxMin[2]) / zSpan));
                    colors[i * 3] = 0.10 + 0.14 * t;
                    colors[i * 3 + 1] = 0.38 + 0.36 * t;
                    colors[i * 3 + 2] = 0.12 + 0.16 * t;
                }
            }
        } else if (nMode === 'intensity' || nMode === 'intensitygradient') {
            const intArr = intensity || matchedScalar;
            if (intArr) {
                let lo = 65535, hi = 0;
                for (let i = 0; i < count; i++) { const v = intArr[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
                const span = Math.max(1, hi - lo);
                for (let i = 0; i < count; i++) {
                    const v = Math.min(1.0, Math.max(0.0, (intArr[i] - lo) / span));
                    colors[i * 3] = v; colors[i * 3 + 1] = v; colors[i * 3 + 2] = v;
                }
            } else {
                const zSpan = Math.max(0.1, bboxMax[2] - bboxMin[2]);
                for (let i = 0; i < count; i++) {
                    const t = Math.min(1.0, Math.max(0.0, (xyz[i * 3 + 2] - bboxMin[2]) / zSpan));
                    const c = elevationColorLUT(t);
                    colors[i * 3] = c[0]; colors[i * 3 + 1] = c[1]; colors[i * 3 + 2] = c[2];
                }
            }
        } else if (nMode === 'elevation' || nMode === 'height') {
            const zSpan = Math.max(0.1, bboxMax[2] - bboxMin[2]);
            for (let i = 0; i < count; i++) {
                const t = Math.min(1.0, Math.max(0.0, (xyz[i * 3 + 2] - bboxMin[2]) / zSpan));
                const c = elevationColorLUT(t);
                colors[i * 3] = c[0]; colors[i * 3 + 1] = c[1]; colors[i * 3 + 2] = c[2];
            }
        } else if (nMode === 'green') {
            const zSpan = Math.max(0.1, bboxMax[2] - bboxMin[2]);
            for (let i = 0; i < count; i++) {
                const t = Math.min(1.0, Math.max(0.0, (xyz[i * 3 + 2] - bboxMin[2]) / zSpan));
                colors[i * 3] = 0.10 + 0.14 * t;
                colors[i * 3 + 1] = 0.38 + 0.36 * t;
                colors[i * 3 + 2] = 0.12 + 0.16 * t;
            }
        } else if (nMode === 'viridis') {
            const zSpan = Math.max(0.1, bboxMax[2] - bboxMin[2]);
            for (let i = 0; i < count; i++) {
                const t = Math.min(1.0, Math.max(0.0, (xyz[i * 3 + 2] - bboxMin[2]) / zSpan));
                const c = treeColorLUT(t);
                colors[i * 3] = c[0]; colors[i * 3 + 1] = c[1]; colors[i * 3 + 2] = c[2];
            }
        } else if (['rgba', 'rgb', 'color'].includes(nMode) && rgb) {
            for (let i = 0; i < count * 3; i++) {
                colors[i] = rgb[i] / 255;
            }
        } else if (rgb) {
            for (let i = 0; i < count * 3; i++) {
                colors[i] = rgb[i] / 255;
            }
        } else if (classification) {
            for (let i = 0; i < count; i++) {
                const c = getClassificationColor(classification[i]);
                colors[i * 3] = c[0]; colors[i * 3 + 1] = c[1]; colors[i * 3 + 2] = c[2];
            }
        } else {
            const zSpan = Math.max(0.1, bboxMax[2] - bboxMin[2]);
            for (let i = 0; i < count; i++) {
                if (classification && classification[i] === 2) {
                    colors[i * 3] = 0.48; colors[i * 3 + 1] = 0.27; colors[i * 3 + 2] = 0.14; // Rich earthy brown ground
                } else {
                    const t = Math.min(1.0, Math.max(0.0, (xyz[i * 3 + 2] - bboxMin[2]) / zSpan));
                    colors[i * 3] = 0.10 + 0.14 * t;
                    colors[i * 3 + 1] = 0.38 + 0.36 * t;
                    colors[i * 3 + 2] = 0.12 + 0.16 * t;
                }
            }
        }
    }

    // In Filter mode, dim trees that are not selected to keep:
    if (treeFilterMode && treeRawData && (treeRawData.neighborCount > 0 || treeRawData.isAllPoints)) {
        const tCount = targetCount || (count - (neighborCount || 0));
        const tidArr = scalars ? (scalars.itc || scalars.tree_id || scalars.treeID) : null;
        for (let i = 0; i < count; i++) {
            let tid = 0;
            if (activeData.isAllPoints) {
                tid = tidArr ? Math.round(tidArr[i]) : (classification ? classification[i] : 0);
            } else if (i < tCount) {
                tid = (tidArr ? Math.round(tidArr[i]) : treeOverlayItc) || 1;
            } else {
                tid = tidArr ? Math.round(tidArr[i]) : 0;
            }
            if (!treeFilterSelectedIds.has(tid)) {
                colors[i * 3] = colors[i * 3] * 0.18 + 0.04;
                colors[i * 3 + 1] = colors[i * 3 + 1] * 0.18 + 0.04;
                colors[i * 3 + 2] = colors[i * 3 + 2] * 0.18 + 0.04;
            }
        }
    }

    colorAttr.needsUpdate = true;
    viewer.render();
}

window.showMainCloudContext = function () {
    if (treeOverlayPoints) {
        treeOverlayPoints.visible = false;
    }
    if (window.clearTrunkCylinder) window.clearTrunkCylinder();
    if (window.clearTrunkCircles) window.clearTrunkCircles();
    if (pickedPointMarker) pickedPointMarker.visible = true;
    updateStandFilterHud();
    showTreeContext();
    viewer.render();
};

window.showTreeOverlayContext = function () {
    if (inspectCard) inspectCard.style.display = 'none';
    if (pickedPointMarker) pickedPointMarker.visible = false;

    // If an individual tree overlay or all-points overlay is present, isolate it.
    // If no overlay is loaded, keep the main point cloud context visible so the user
    // doesn't see a blank black screen.
    if (treeOverlayPoints) {
        hideTreeContext();
        treeOverlayPoints.visible = true;
        updateTreeColors();
    } else {
        showTreeContext();
    }
    updateStandFilterHud();
    viewer.render();
};

window.closeTreeOverlay = function () {
    if (treeOverlayPoints) {
        if (viewer.scene && viewer.scene.scene) {
            viewer.scene.scene.remove(treeOverlayPoints);
        }
        treeOverlayPoints.geometry.dispose();
        treeOverlayPoints.material.dispose();
        treeOverlayPoints = null;
        treeOverlayItc = null;
        treeRawData = null;
        treeActiveFilteredData = null;
        treeFilterActive = false;
        treeFilterMode = false;
        treeFilterSelectedIds.clear();
        treeOverlayTargetBBox = null;
        showTreeBBox();
        clearMeasure();
        // Trunk cylinder/rings were fitted for this tree; leaving them
        // floating over the restored main cloud is misleading.
        if (typeof window.clearTrunkCylinder === 'function') window.clearTrunkCylinder();
        if (typeof window.clearTrunkCircles === 'function') window.clearTrunkCircles();
    }
    updateStandFilterHud();
    if (inspectCard) inspectCard.style.display = 'none';
    clearPickedPointHighlight();
    showTreeContext();
    showToast('Tree view closed — context layers restored');
    viewer.render();
};

window.hideTreeOverlay = window.showMainCloudContext;

const treeBufferCache = new Map();
// Monotonic guard: overlapping viewTreeById calls (e.g. reload -> viewTree)
// must not let the slower response overwrite the newer tree.
let treeViewSeq = 0;
// Byte-capped LRU: entries are whole ArrayBuffers (an all_points entry can be
// gigabytes), so the cache must evict on total size, not entry count. Map
// preserves insertion order; re-setting a key moves it to the end.
const TREE_CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024;
let treeCacheBytes = 0;

function treeCacheSet(key, buf) {
    const old = treeBufferCache.get(key);
    if (old) treeCacheBytes -= old.byteLength;
    treeBufferCache.set(key, buf);
    treeCacheBytes += buf.byteLength;
    while (treeCacheBytes > TREE_CACHE_MAX_BYTES && treeBufferCache.size > 1) {
        const oldestKey = treeBufferCache.keys().next().value;
        if (oldestKey === key) break;          // never evict the entry just stored
        const ob = treeBufferCache.get(oldestKey);
        treeCacheBytes -= ob ? ob.byteLength : 0;
        treeBufferCache.delete(oldestKey);
    }
}

async function prefetchTree(itcValue, hintX, hintY) {
    const num = Number(itcValue);
    if (!num || num <= 0) return;
    try {
        const payload = { itc: num };
        if (hintX !== undefined && hintX !== null) payload.x = Number(hintX);
        if (hintY !== undefined && hintY !== null) payload.y = Number(hintY);
        const res = await fetch('/api/get_tree', {
            method: 'POST',
            headers: bridgeHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify(payload)
        });
        if (res.ok) {
            // Server-side warm only. The old code stored the buffer under a
            // numeric key that viewTreeById's composite string keys never
            // read - write-only dead weight. Drain the body so the server's
            // cache is populated and the connection can be reused.
            await res.arrayBuffer().catch(() => {});
        }
    } catch (_) {}
}
window.prefetchTree = prefetchTree;

window.invalidateTreeCache = function (itcValue) {
    if (itcValue === undefined || itcValue === null) {
        treeBufferCache.clear();
        treeCacheBytes = 0;
        console.log('[PotreeHybrid] Cleared all treeBufferCache entries');
        return;
    }
    const num = Number(itcValue);
    const prefix = `${num}_`;
    for (const key of Array.from(treeBufferCache.keys())) {
        if (key === num || key.startsWith(prefix)) {
            const ob = treeBufferCache.get(key);
            treeCacheBytes -= ob ? ob.byteLength : 0;
            treeBufferCache.delete(key);
        }
    }
    console.log(`[PotreeHybrid] Invalidated treeBufferCache for Tree #${itcValue}`);
};

// Neighbour trees are opt-in, matching the Forestry tab's "Include Neighbors"
// checkbox (off by default); this default applies only when no explicit value is sent.
let treeFullNeighborsDefault = false;
window.setFullNeighbors = function (enabled) {
    treeFullNeighborsDefault = Boolean(enabled);
};
window.isFullNeighbors = function () {
    return treeFullNeighborsDefault;
};

window.viewTreeById = async function (itcValue, hintX, hintY, radius, neighborMode, groundRadius, endpoint, keepTreeIds, fullNeighbors) {
    if (itcValue === null || itcValue === undefined) return;
    const mySeq = ++treeViewSeq;
    const num = Number(itcValue);
    const ep = endpoint || '/api/get_tree';
    const isAll = (ep === '/api/get_all_points') || (itcValue === 0) || (itcValue === 'all');
    if (!isAll && (!num || num <= 0)) return;

    if (inspectCard) inspectCard.style.display = 'none';
    if (pickedPointMarker) pickedPointMarker.visible = false;

    const radVal = Number(radius) || 0.0;
    const nMode = neighborMode || 'trees_only';
    const gRad = Number(groundRadius) || 0.0;
    const seg = ep.indexOf('segment') !== -1;
    const isFullNeigh = (fullNeighbors !== undefined && fullNeighbors !== null)
        ? Boolean(fullNeighbors)
        : treeFullNeighborsDefault;

    let activeKeep = keepTreeIds;
    if (!activeKeep && seg && treeFilterActive && treeFilterSelectedIds && treeFilterSelectedIds.size > 0) {
        activeKeep = Array.from(treeFilterSelectedIds);
    }
    const keepStr = (activeKeep && activeKeep.length > 0) ? activeKeep.slice().sort().join(',') : 'all';
    const fullStr = isFullNeigh ? 'full' : 'crop';
    const cacheKey = isAll
        ? `all_points_${seg ? 'seg' : 'itc'}_${keepStr}`
        : `${num}_${radVal}_${nMode}_${gRad}_${seg ? 'seg' : 'itc'}_${fullStr}_${keepStr}`;

    try {
        let buf = treeBufferCache.get(cacheKey);
        if (!buf) {
            const fullNote = isFullNeigh ? ' (full uncropped neighbors)' : '';
            const label = isAll ? 'all cloud points' : (radVal > 0 ? `Tree #${num} + neighbors (${radVal}m${fullNote})` : `Tree #${num}`);
            if (seg) {
                showToast('ForestFormer3D: segmenting cloud (first run loads the model, ~15 s)...', 8000);
            } else if (isAll) {
                showToast('Fetching all cloud points — querying full density...', 4000);
            } else if (isIndexingActive) {
                showToast(`Fetching ${label} via streaming fallback (background indexing in progress)...`, 3500);
            } else {
                showToast(`Fetching ${label} — querying full density...`);
            }
            const payload = isAll
                ? { itc: 0, all_points: true }
                : { itc: num, radius: radVal, neighbor_mode: nMode, full_neighbors: isFullNeigh };
            if (activeKeep && activeKeep.length > 0) {
                payload.keep_tree_ids = activeKeep;
            }
            if (gRad > 0) payload.ground_radius = gRad;
            if (hintX !== undefined && hintX !== null) payload.x = Number(hintX);
            if (hintY !== undefined && hintY !== null) payload.y = Number(hintY);

            const res = await fetch(ep, {
                method: 'POST',
                headers: bridgeHeaders({ 'Content-Type': 'application/json' }),
                body: JSON.stringify(payload)
            });
            if (!res.ok) throw new Error(`${ep} -> HTTP ${res.status}`);
            buf = await res.arrayBuffer();
            if (mySeq !== treeViewSeq) return;   // a newer view request superseded this one
            treeCacheSet(cacheKey, buf);
        } else if (mySeq !== treeViewSeq) {
            return;                               // cached path: same staleness check
        }

        const dv = new DataView(buf);
        const count = dv.getUint32(8, true);
        const flags = dv.getUint32(12, true);
        const hasRgb = (flags & 1) !== 0;
        const hasIntensity = (flags & 2) !== 0;
        const hasClassification = (flags & 4) !== 0;
        const hasScalars = (flags & 8) !== 0;
        const cx = dv.getFloat64(16, true), cy = dv.getFloat64(24, true), cz = dv.getFloat64(32, true);
        const bboxMin = [dv.getFloat32(40, true), dv.getFloat32(44, true), dv.getFloat32(48, true)];
        const bboxMax = [dv.getFloat32(52, true), dv.getFloat32(56, true), dv.getFloat32(60, true)];

        if (count === 0) {
            showToast(isAll ? 'No points found in cloud' : `Tree #${itcValue}: no points found in master file`);
            return;
        }

        let off = 64;
        let scalarMeta = [];
        let targetCount = count;
        let neighborCount = 0;
        let standRadius = radVal;
        let ff3dTrees = 0;
        let ff3dLas = null;
        let isAllPoints = isAll;
        let serverTrees = null;
        let totalDatasetPoints = count;
        if (hasScalars) {
            const metaLen = dv.getUint32(off, true);
            off += 4;
            const metaBytes = new Uint8Array(buf, off, metaLen);
            const metaStr = new TextDecoder().decode(metaBytes);
            try {
                const parsed = JSON.parse(metaStr);
                scalarMeta = parsed.scalars || [];
                if (parsed.target_count !== undefined) targetCount = parsed.target_count;
                if (parsed.neighbor_count !== undefined) neighborCount = parsed.neighbor_count;
                if (parsed.radius !== undefined) standRadius = parsed.radius;
                if (parsed.ff3d_trees !== undefined) ff3dTrees = parsed.ff3d_trees;
                if (parsed.ff3d_las) ff3dLas = parsed.ff3d_las;
                if (parsed.is_all_points !== undefined) isAllPoints = Boolean(parsed.is_all_points);
                if (parsed.total_points !== undefined) totalDatasetPoints = parsed.total_points;
                if (parsed.trees && Array.isArray(parsed.trees)) serverTrees = parsed.trees;
            } catch (e) {
                console.warn('Failed to parse tree scalar metadata:', e);
            }
            off += metaLen;
            const padMeta = (4 - ((4 + metaLen) % 4)) % 4;
            if (padMeta > 0) off += padMeta;
        }

        const xyz = new Float32Array(buf, off, count * 3);
        off += count * 12;

        let rgb = null, intensity = null, classification = null;
        if (hasRgb) {
            rgb = new Uint8Array(buf, off, count * 3);
            off += count * 3;
            if (off % 2 !== 0) off += 1; // alignment padding
        }
        if (hasIntensity) {
            if (off % 2 !== 0) {
                intensity = new Uint16Array(buf.slice(off, off + count * 2));
            } else {
                intensity = new Uint16Array(buf, off, count);
            }
            off += count * 2;
        }
        let totalBytes = 0;
        if (hasClassification) {
            classification = new Uint8Array(buf, off, count);
            off += count;
            totalBytes += count;
        }

        const scalars = {};
        if (hasScalars && scalarMeta.length > 0) {
            const padScalars = (4 - (totalBytes % 4)) % 4;
            if (padScalars > 0) off += padScalars;
            for (const sname of scalarMeta) {
                let arr;
                if (off % 4 !== 0) {
                    arr = new Float32Array(buf.slice(off, off + count * 4));
                } else {
                    arr = new Float32Array(buf, off, count);
                }
                scalars[sname] = arr;
                off += count * 4;
            }
        }

        treeRawData = {
            count,
            targetCount,
            neighborCount,
            totalDatasetPoints,
            serverTrees,
            radius: standRadius,
            fullNeighbors: isFullNeigh,
            xyz,
            rgb,
            intensity,
            classification,
            scalars,
            cx, cy, cz,
            bboxMin, bboxMax,
            ff3dTrees,
            ff3dLas,
            isSegmented: seg,
            isAllPoints: Boolean(isAllPoints || isAll)
        };

        // Reset previous stand filter state immediately so the new cloud
        // renders cleanly with its updated points, scalars, and colors!
        treeFilterActive = false;
        treeFilterMode = false;
        treeActiveFilteredData = null;
        treeFilterSelectedIds = new Set();

        // Hide octree context now that valid tree points have arrived
        hideTreeContext();

        if (treeOverlayPoints) {
            if (viewer.scene && viewer.scene.scene) {
                viewer.scene.scene.remove(treeOverlayPoints);
            }
            treeOverlayPoints.geometry.dispose();
            treeOverlayPoints.material.dispose();
            treeOverlayPoints = null;
        }
        // A new tree invalidates any previously fitted trunk cylinder + circles.
        if (window.clearTrunkCylinder) window.clearTrunkCylinder();
        if (window.clearTrunkCircles) window.clearTrunkCircles();

        const geom = new THREE.BufferGeometry();
        geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(count * 3), 3));
        geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(count * 3), 3));

        const posAttr = geom.attributes.position.array;
        for (let i = 0; i < count * 3; i++) posAttr[i] = xyz[i];
        geom.computeBoundingSphere();
        geom.computeBoundingBox();

        // Points material styled like Potree point clouds:
        // - sizeAttenuation: true for 3D perspective
        // - depthTest: true and depthWrite: true so foliage points properly occlude each other in 3D
        // - onBeforeCompile shader discards fragments outside the circle and adds 3D spherical shading (EDL look)
        const ptSize = getTreePointSize();

        const mat = new THREE.PointsMaterial({
            size: ptSize,
            vertexColors: true,
            sizeAttenuation: true,
            depthTest: true,
            depthWrite: true,
            transparent: false
        });

        mat.onBeforeCompile = (shader) => {
            shader.fragmentShader = shader.fragmentShader.replace(
                '#include <color_fragment>',
                `#include <color_fragment>
                 vec2 coord = gl_PointCoord - vec2(0.5);
                 float distSq = dot(coord, coord);
                 if (distSq > 0.25) discard;
                 float nz = sqrt(max(0.0, 0.25 - distSq)) * 2.0;
                 diffuseColor.rgb *= clamp(0.55 + 0.45 * nz, 0.0, 1.0);
                `
            );
        };

        const points = new THREE.Points(geom, mat);
        points.position.set(cx, cy, cz);   // geometry is centroid-relative
        points.name = `tree_overlay_${itcValue}`;
        points.renderOrder = 10;
        points.frustumCulled = false;
        viewer.scene.scene.add(points);
        const isNewTree = treeOverlayItc !== itcValue;
        treeOverlayPoints = points;
        treeOverlayItc = itcValue;

        if (seg) {
            treeColorMode = 'itc';
        }

        updateTreeColors();

        const standTrees = getStandTreeList();
        updateStandFilterHud();

        // Target-tree bbox (world): powers the bounding box + height label,
        // and the fixed eye-level pose on tree change.
        {
            let fx0 = Infinity, fy0 = Infinity, fz0 = Infinity;
            let fx1 = -Infinity, fy1 = -Infinity, fz1 = -Infinity;
            const nT = (targetCount > 0 && !seg) ? Math.min(targetCount, count) : count;
            for (let i = 0; i < nT * 3; i += 3) {
                if (xyz[i] < fx0) fx0 = xyz[i];       if (xyz[i] > fx1) fx1 = xyz[i];
                if (xyz[i+1] < fy0) fy0 = xyz[i+1];   if (xyz[i+1] > fy1) fy1 = xyz[i+1];
                if (xyz[i+2] < fz0) fz0 = xyz[i+2];   if (xyz[i+2] > fz1) fz1 = xyz[i+2];
            }
            treeOverlayTargetBBox = {
                min: [cx + fx0, cy + fy0, cz + fz0],
                max: [cx + fx1, cy + fy1, cz + fz1]
            };

            if (isNewTree || seg || isAll) {
                const center = new THREE.Vector3(
                    cx + (fx0 + fx1) / 2,
                    cy + (fy0 + fy1) / 2,
                    cz + (fz0 + fz1) / 2);
                const radius = Math.max(fx1 - fx0, fy1 - fy0, fz1 - fz0, 4) * 0.5;
                const fov = (viewer.getFOV ? viewer.getFOV() : 60) * Math.PI / 180;
                const dist = (radius / Math.tan(fov * 0.5)) * 1.3;
                viewer.scene.view.position.set(
                    center.x,
                    center.y - dist,
                    center.z + dist * 0.35);
                viewer.scene.view.lookAt(center);
            }
        }
        showTreeBBox();

        viewer.render();
        const savedNote = ff3dLas ? ` · saved ${ff3dLas.split(/[\\/]/).pop()}` : '';
        if (ff3dTrees > 1) {
            showToast(`ForestFormer3D: ${ff3dTrees} trees found — colours show the split. Inspect, then Merge.${savedNote}`, 7000);
        } else if (ff3dTrees === 1) {
            showToast(`ForestFormer3D: 1 tree — the cloud is a single tree (no split).${savedNote}`, 6000);
        } else if (isAll) {
            if (totalDatasetPoints && totalDatasetPoints > count) {
                showToast(`All Points — ${(count / 1e6).toFixed(1)}M displayed (${(totalDatasetPoints / 1e6).toFixed(1)}M in RAM for selection & filter)`);
            } else {
                showToast(`All Points — ${count.toLocaleString()} pts loaded in full density`);
            }
        } else if (isIndexingActive) {
            showToast(`Tree #${itcValue} stand rendered via streaming fallback (background indexing continues)...`, 4000);
        } else if (neighborCount > 0) {
            const fullNote = isFullNeigh ? ' · full neighbor trees' : '';
            showToast(`Tree #${itcValue} (${targetCount.toLocaleString()} pts) + ${neighborCount.toLocaleString()} neighbor pts (${standRadius}m stand${fullNote})`);
        } else {
            showToast(`Tree #${itcValue} — ${count.toLocaleString()} pts (full density)`);
        }

        if (seg) {
            postJSON('/api/event', {
                event: 'segmentation_step',
                step: 5, total: 5, stage: 'complete',
                category: 'COMPLETE',
                msg: `3D viewport rendered with ${ff3dTrees} tree instances (${count.toLocaleString()} points). Ready to confirm & split!`,
                itc: num, trees: ff3dTrees
            }).catch(() => {});
        }

        postJSON('/api/event', {
            event: 'tree_loaded',
            itc: isAll ? 0 : itcValue,
            count: count,
            total_points: totalDatasetPoints,
            target_count: targetCount,
            neighbor_count: neighborCount,
            radius: standRadius,
            full_neighbors: isFullNeigh,
            trees: standTrees,
            ff3d_trees: ff3dTrees,
            ff3d_las: ff3dLas,
            is_segmented: seg,
            is_all_points: isAll,
            keep_tree_ids: activeKeep || null
        }).catch(() => {});

        if (neighborCount > 0 || (seg && ff3dTrees > 0) || isAll) {
            postJSON('/api/event', {
                event: 'tree_stand_loaded',
                target_itc: isAll ? 0 : itcValue,
                count: count,
                total_points: totalDatasetPoints,
                target_count: targetCount,
                neighbor_count: neighborCount,
                radius: standRadius,
                full_neighbors: isFullNeigh,
                trees: standTrees,
                is_all_points: isAll
            }).catch(() => {});
        }
    } catch (e) {
        console.error('Tree view failed:', e);
        showToast('Tree view failed: ' + e.message);
        showTreeContext();
    }
};

window.viewAllPoints = function () {
    return window.viewTreeById(0, null, null, 0, 'all', 0, '/api/get_all_points');
};

// Segment the displayed tree/stand with ForestFormer3D: the overlay rebuilds
// coloured per detected instance (green = tree 1, 48-stop palette per tree).
window.segmentTreeById = function (itcValue, hintX, hintY, radius, neighborMode, groundRadius, keepTreeIds, fullNeighbors) {
    let keep = keepTreeIds;
    if (!keep && treeFilterActive && treeFilterSelectedIds && treeFilterSelectedIds.size > 0) {
        keep = Array.from(treeFilterSelectedIds);
    }
    const isFullNeigh = (fullNeighbors !== undefined && fullNeighbors !== null)
        ? Boolean(fullNeighbors)
        : treeFullNeighborsDefault;
    return window.viewTreeById(itcValue, hintX, hintY, radius, neighborMode, groundRadius,
                               '/api/segment_tree', keep, isFullNeigh);
};

window.currentTreeViewItc = function () {
    return treeOverlayItc;
};

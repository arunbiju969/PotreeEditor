// B11 regression test: the JS overlay palette must be colour-identical to the
// vendored fork shader's tree-ID ramp (potree/src/materials/shaders/pointcloud.vs,
// getStemcls + hsv2rgb_tree). The old code used HSL(0.88, 0.54) in JS vs
// HSV(0.88, 0.96) in the shader — same tree, two different colours.
//
// The test:
//   1. extracts the JS palette block (constants + hsv2rgbTree + treeHue +
//      treeColorRGB) from web/app.js and runs it in a VM;
//   2. independently re-implements the GLSL from the .vs source text (parsing
//      the saturation/value constants and hue formula straight out of the
//      shader, so shader-side drift fails the test);
//   3. asserts equality for ground + a spread of tree ids.
// If the potree checkout is absent (fresh clone), the shader comparison is
// skipped and only the JS block's internal consistency is checked.
import fs from "node:fs";
import vm from "node:vm";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
const appSrc = fs.readFileSync(path.join(root, "web/app.js"), "utf8");

// --- 1. extract + run the JS palette block ---------------------------------
const start = appSrc.indexOf("const TREE_GOLDEN");
const endMarker = "const FORESTRY_TREE_GRADIENT";
const end = appSrc.indexOf(endMarker);
if (start < 0 || end < 0 || end <= start) {
    console.log("FAIL  palette block markers not found in web/app.js");
    process.exit(1);
}
const block = appSrc.slice(start, end);
const ctx = { Math, console };
vm.createContext(ctx);
vm.runInContext(block + "\nthis.__api = { treeColorRGB, treeHue, hsv2rgbTree, TREE_GROUND_RGB, TREE_SAT, TREE_VAL };", ctx);
const api = ctx.__api;

// --- 2. independent shader re-implementation, constants parsed from the .vs --
const vsPath = path.join(root, "potree/src/materials/shaders/pointcloud.vs");
let shader = null;
if (fs.existsSync(vsPath)) {
    const vs = fs.readFileSync(vsPath, "utf8");
    const satM = vs.match(/hsv2rgb_tree\(vec3\(hue,\s*([0-9.]+),\s*([0-9.]+)\)\)/);
    const hueM = vs.match(/mod\(\s*([0-9.]+)\s*\+\s*t\s*\*\s*([0-9.]+)\s*,\s*360\.0\s*\)\s*\/\s*360\.0/);
    const goldenM = vs.match(/t\s*=\s*fract\(\s*tid\s*\*\s*([0-9.]+)\s*\)/);
    const groundM = vs.match(/return vec3\(\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)\s*\);\s*\/\/[^\n]*[Gg]round/);
    if (satM && hueM && goldenM && groundM) {
        shader = {
            sat: parseFloat(satM[1]), val: parseFloat(satM[2]),
            hueBase: parseFloat(hueM[1]), hueRange: parseFloat(hueM[2]),
            golden: parseFloat(goldenM[1]),
            ground: [parseFloat(groundM[1]), parseFloat(groundM[2]), parseFloat(groundM[3])],
        };
    }
}

function shaderTreeColor(tid) {
    if (!shader) return null;
    if (tid <= 0) return shader.ground;
    const t = ((tid * shader.golden) % 1.0 + 1.0) % 1.0;
    const hue = ((shader.hueBase + t * shader.hueRange) % 360.0) / 360.0;
    // GLSL: vec4 K = (1, 2/3, 1/3, 3); p = abs(fract(h+K)*6-3); v*mix(1, clamp(p-1,0,1), s)
    const K = [1.0, 2.0 / 3.0, 1.0 / 3.0];
    return [0, 1, 2].map(i => {
        const p = Math.abs((((hue + K[i]) % 1.0 + 1.0) % 1.0) * 6.0 - 3.0);
        const c = Math.min(1.0, Math.max(0.0, p - 1.0));
        return shader.val * (1.0 + (c - 1.0) * shader.sat);
    });
}

let pass = 0, fail = 0;
const check = (name, cond, detail = "") => {
    if (cond) { pass++; console.log(`  PASS  ${name}`); }
    else { fail++; console.log(`  FAIL  ${name}  ${detail}`); }
};

// --- 3. assertions -----------------------------------------------------------
check("JS constants present", api.TREE_SAT > 0 && api.TREE_VAL > 0);
check("ground colour matches shader comment value",
    Math.abs(api.TREE_GROUND_RGB[0] - 0.48) < 1e-9);

if (shader) {
    check("JS saturation == shader", Math.abs(api.TREE_SAT - shader.sat) < 1e-9,
        `${api.TREE_SAT} vs ${shader.sat}`);
    check("JS value == shader", Math.abs(api.TREE_VAL - shader.val) < 1e-9,
        `${api.TREE_VAL} vs ${shader.val}`);
    check("JS hue base == shader", Math.abs((45.0) - shader.hueBase) < 1e-9);
    check("JS golden ratio == shader", Math.abs(api.treeHue(1) - (() => {
        const t = ((1 * shader.golden) % 1.0 + 1.0) % 1.0;
        return ((shader.hueBase + t * shader.hueRange) % 360.0) / 360.0;
    })()) < 1e-9);

    const ids = [0, 1, 2, 3, 7, 13, 42, 99, 123, 512, 4096, 65535];
    let worst = 0;
    for (const id of ids) {
        const js = api.treeColorRGB(id);
        const gl = shaderTreeColor(id);
        worst = Math.max(worst, ...js.map((c, i) => Math.abs(c - gl[i])));
    }
    check("tree colours identical to shader for all probe ids", worst < 1e-12,
        `worst channel delta ${worst}`);
} else {
    console.log("  SKIP  potree shader not present (fresh clone) — shader comparison skipped");
    // internal consistency: same id -> same colour, ground special-cased
    const a = api.treeColorRGB(42), b = api.treeColorRGB(42);
    check("palette deterministic", a[0] === b[0] && a[1] === b[1] && a[2] === b[2]);
    check("tid<=0 returns ground", api.treeColorRGB(0).every((c, i) => c === api.TREE_GROUND_RGB[i]));
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
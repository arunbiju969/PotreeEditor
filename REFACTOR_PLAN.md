# Monolith Refactor Plan (P2#14/#15) — status & next steps

_Last updated: 2026-12-05, after the first extraction wave._

## Done (this wave)

| Step | Result |
|---|---|
| Worker classes | `workers.py` (241 L): BridgeSignaler + CommitWorker, SegmentationWorker, CrownExtractionWorker, TrunkFitWorker, CircleStackWorker |
| Modal dialogs | `dialogs.py` (313 L): ConfirmSplitDialog, EditHistoryDialog |
| JS execution gate | `viewer_bridge.py` (36 L): ViewerBridge owns page-ready + queue; `MainWindow._run_js` is a thin delegate (all ~90 call sites unchanged) |
| Trunk pipeline | single `trunk_flatten.build_circle_stack` used by worker + standalone viewer |
| Style literals | `theme.py` — 55 duplicated setStyleSheet literals migrated |
| Logging | `applog.py` — 53 print() calls converted (ff3d `##FF3D##` protocol prints intentionally kept) |
| Bridge surface | `BRIDGE_CONTRACT.md` — mechanically generated inventory of endpoints, `window.*` targets, and dead JS exports |

`app_window.py`: 7,870 → 7,346 L. Full suite (113 tests) green after every step.

## Remaining (ordered, each independently shippable)

All remaining extractions follow the same pattern the review prescribed:
**mechanical "pass `self` into a controller object" moves first, verify with
the offscreen Qt suite, rename/consolidate later.** Never move a method
body without running `pytest` — the suite constructs MainWindow in six test
modules and exercises ribbon clicks, the console drawer, and the staged-edit
table.

1. **`ui/console_drawer.py` (~300 L)** — `_create_console_panel`,
   `_set_console_open`, `log_console` + the color map. `log_console` has 69
   call sites; keep a delegating method on MainWindow. The console-drawer
   test (`test_console_and_pill_visibility`) is the gate.
2. **`ui/trunk_panel.py` (~250 L)** — reconstruction tab widgets +
   TrunkFit/CircleStack action handlers (the workers already live in
   `workers.py`).
3. **`ui/ribbon.py` (~1,450 L)** — `create_ribbon_bar` + the 8 page builders
   + ribbon handlers. Shared widget-factory closures (`_lbl/_spin/_group`)
   move with it; this also kills the duplicated factory pattern.
4. **`ui/segmentation_panel.py` (~1,150 L)** — `create_delineation_tab`,
   seg ribbon page, seg action handlers.
5. **`forestry_actions.py` (~1,000 L)** — tree view/segment/confirm/extract
   actions (the confirm/split flow already delegates to `dialogs.py`).
6. **`ui/layer_panel.py` (~700 L)** and **`ui/crown_panel.py` (~500 L)** —
   last, lowest risk.

### app.js (P2#15)

The 4,175-line module is **not** split yet: there is no browser-level test
harness, and the review's own alternative ("documented bridge contract") is
now in place (`BRIDGE_CONTRACT.md`). Before any split:
1. Add a minimal DOM-stub harness (like `test_forestry_context.mjs`) covering
   `showTreeOverlayContext`/`showMainCloudContext`/tree cache paths.
2. Split by feature (tree-view / crown-map / measure / layers / trunk) with
   an explicit `window.*` export list per module.
3. Prune the 25 exports listed in BRIDGE_CONTRACT.md §3 that nothing calls.

## Invariants to preserve

- `from app_window import X` keeps working for every extracted class
  (re-exported at the top of app_window.py).
- `MainWindow._run_js(script, callback=None)` signature is frozen — 90
  call sites depend on it.
- Worker signal names/shapes are frozen — tests and closeEvent depend on them.
- The offscreen suite must stay green after every move:
  `QT_QPA_PLATFORM=offscreen python -m pytest -q` (113 tests, ~10 s).

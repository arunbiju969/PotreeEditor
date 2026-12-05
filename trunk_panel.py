"""Trunk-reconstruction panel controller (P2#14 migration step 2).

Extracted from app_window.py: the Reconstruction review tab (cylinder fit +
circle-stack controls) and its five handlers. Follows the same
"pass self into a controller" pattern as ConsoleDrawer — the controller
reaches window-owned state (manager, the Forestry tab's tree-ID spinbox,
log_console, _run_js) through `win`, and keeps the two QThread workers as
attributes of `win` so closeEvent's shutdown loop and the lifecycle tests
continue to see them where they expect.

MainWindow.create_reconstruction_tab() delegates to build_tab(); every
other call site is unchanged.
"""
import json

from PyQt6.QtWidgets import (
    QWidget, QLabel, QPushButton, QDoubleSpinBox, QVBoxLayout, QHBoxLayout,
    QGridLayout,
)
from PyQt6.QtCore import Qt

import theme
from workers import TrunkFitWorker, CircleStackWorker


class TrunkPanel:
    def __init__(self, win):
        self.win = win
        self.btn_fit_trunk: QPushButton | None = None
        self.btn_show_circles: QPushButton | None = None
        self.spin_slab_height: QDoubleSpinBox | None = None
        self.spin_rmin: QDoubleSpinBox | None = None
        self.spin_rmax: QDoubleSpinBox | None = None
        self.lbl_recon_status: QLabel | None = None
        self._recon_labels: dict = {}

    # ------------------------------------------------------------------ #
    def build_tab(self) -> QWidget:
        """Reconstruction tools for the current tree. First step: fit a cylinder to
        the trunk (wood) points the segmentation model labelled."""
        win = self.win
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(8)

        lbl = QLabel("TRUNK RECONSTRUCTION")
        lbl.setStyleSheet(
            "color: #38bdf8; font-size: 11px; font-weight: 700; letter-spacing: 0.06em;")
        v.addWidget(lbl)

        info = QLabel(
            "Fit a right circular cylinder to the current tree's trunk (wood) points. "
            "View a tree in the Forestry tab, then fit to recover radius, height and axis.")
        info.setStyleSheet(theme.HINT)
        info.setWordWrap(True)
        v.addWidget(info)

        self.btn_fit_trunk = QPushButton("Fit Trunk Cylinder")
        self.btn_fit_trunk.setObjectName("btnSuccess")
        self.btn_fit_trunk.setStyleSheet(theme.BTN_WIDE)
        self.btn_fit_trunk.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_fit_trunk.clicked.connect(self.fit_trunk_cylinder_action)
        v.addWidget(self.btn_fit_trunk)

        slab_row = QHBoxLayout()
        slab_lbl = QLabel("Slab height (m):")
        slab_lbl.setStyleSheet(theme.HINT)
        self.spin_slab_height = QDoubleSpinBox()
        self.spin_slab_height.setRange(0.1, 20.0)
        self.spin_slab_height.setSingleStep(0.5)
        self.spin_slab_height.setValue(1.0)
        self.spin_slab_height.setDecimals(2)
        slab_row.addWidget(slab_lbl)
        slab_row.addWidget(self.spin_slab_height)
        v.addLayout(slab_row)

        rad_row = QHBoxLayout()
        rmin_lbl = QLabel("Radius min (m):")
        rmin_lbl.setStyleSheet(theme.HINT)
        self.spin_rmin = QDoubleSpinBox()
        self.spin_rmin.setRange(0.0, 50.0); self.spin_rmin.setSingleStep(0.05)
        self.spin_rmin.setValue(0.0); self.spin_rmin.setDecimals(2)
        rmax_lbl = QLabel("max:")
        rmax_lbl.setStyleSheet(theme.HINT)
        self.spin_rmax = QDoubleSpinBox()
        self.spin_rmax.setRange(0.0, 50.0); self.spin_rmax.setSingleStep(0.05)
        self.spin_rmax.setValue(0.0); self.spin_rmax.setDecimals(2)
        self.spin_rmax.setSpecialValueText("∞")  # 0 = no upper limit
        rad_row.addWidget(rmin_lbl); rad_row.addWidget(self.spin_rmin)
        rad_row.addWidget(rmax_lbl); rad_row.addWidget(self.spin_rmax)
        v.addLayout(rad_row)

        self.btn_show_circles = QPushButton("Generate Circle Stack")
        self.btn_show_circles.setObjectName("btnSuccess")
        self.btn_show_circles.setStyleSheet(theme.BTN_WIDE)
        self.btn_show_circles.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_show_circles.clicked.connect(self.show_circle_stack_action)
        v.addWidget(self.btn_show_circles)

        self.lbl_recon_status = QLabel("No fit yet.")
        self.lbl_recon_status.setStyleSheet(theme.HINT)
        self.lbl_recon_status.setWordWrap(True)
        v.addWidget(self.lbl_recon_status)

        grid = QGridLayout()
        grid.setSpacing(4)
        self._recon_labels = {}
        rows = [
            ("radius", "Radius"),
            ("height", "Height"),
            ("diameter", "Diameter (DBH-style)"),
            ("axis", "Axis (x, y, z)"),
            ("verticality", "Verticality"),
            ("rmse", "Radial RMSE"),
            ("n_points", "Trunk points"),
        ]
        for i, (key, text) in enumerate(rows):
            k = QLabel(text)
            k.setStyleSheet(theme.HINT)
            val = QLabel("—")
            val.setStyleSheet("color: #f8fafc; font-size: 11px; font-weight: 600;")
            val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(k, i, 0)
            grid.addWidget(val, i, 1)
            self._recon_labels[key] = val
        v.addLayout(grid)
        v.addStretch()
        return page

    # ------------------------------------------------------------------ #
    # Handlers
    # ------------------------------------------------------------------ #
    def _tree_id(self) -> int:
        win = self.win
        return int(win.spin_tree_view.value()) if hasattr(win, "spin_tree_view") else 0

    def show_circle_stack_action(self):
        """Fit a circle to each trunk slab (height from spin_slab_height) and render in 3D."""
        win = self.win
        if not win.manager.las_path and win.manager.las_data is None:
            self.lbl_recon_status.setText("Open a LAS/LAZ cloud first.")
            win.log_console("RECON", "Circle stack: open a LAS/LAZ cloud first.", level="warn")
            return
        itc = self._tree_id()
        if itc <= 0:
            self.lbl_recon_status.setText("Enter a tree ID first.")
            return
        if getattr(win, "_circle_worker", None) is not None and win._circle_worker.isRunning():
            return
        band = float(self.spin_slab_height.value()) if self.spin_slab_height else 1.0
        rmin = float(self.spin_rmin.value()) if self.spin_rmin else 0.0
        rmax_v = float(self.spin_rmax.value()) if self.spin_rmax else 0.0
        rmax = rmax_v if rmax_v > 0 else 1e9
        self.btn_show_circles.setEnabled(False)
        self.lbl_recon_status.setText(f"Fitting {band:g} m slab circles for Tree #{itc}…")
        win.log_console("RECON", f"Circle stack: fitting {band:g} m slabs for Tree #{itc}…", level="info")
        # Worker lives on the window so closeEvent's shutdown loop sees it.
        win._circle_worker = CircleStackWorker(win.manager, itc, band=band, rmin=rmin, rmax=rmax)
        win._circle_worker.finished.connect(self.on_circle_stack_finished)
        win._circle_worker.error.connect(self.on_trunk_fit_error)
        win._circle_worker.start()

    def on_circle_stack_finished(self, result: dict):
        self.btn_show_circles.setEnabled(True)
        win = self.win
        bands = result.get("bands", [])
        axis = result.get("axis")
        itc = result.get("itc")
        n_circles = sum(1 for b in bands if b.get("circle_world"))
        if not bands:
            self.lbl_recon_status.setText(f"Tree #{itc}: no trunk points to slice.")
            return
        self.lbl_recon_status.setText(
            f"Tree #{itc}: {n_circles}/{len(bands)} slab circles fitted.")
        win.log_console("RECON", f"Tree #{itc}: {n_circles}/{len(bands)} slab circles fitted.", level="success")
        # The viewport draws rings from circle_world/branch flags only; the
        # per-slab point clouds, UV pairs, intensity traces and density grids
        # (pts/uv/int/grid/mask) are viewer-only payloads — serializing them
        # into runJavaScript costs megabytes per tree for nothing.
        HEAVY = ("pts", "uv", "int", "grid", "mask")
        light_bands = [{k: v for k, v in b.items() if k not in HEAVY} for b in bands]
        win._run_js(f"if (window.showTrunkCircles) window.showTrunkCircles({json.dumps(light_bands)}, {json.dumps(axis if axis else [0, 0, 1])});")

    def fit_trunk_cylinder_action(self):
        """Kick off a trunk cylinder fit for the tree currently in the Forestry view."""
        win = self.win
        if not win.manager.las_path and win.manager.las_data is None:
            self.lbl_recon_status.setText("Open a LAS/LAZ cloud first.")
            win.log_console("RECON", "Trunk fit: open a LAS/LAZ cloud first.", level="warn")
            return
        itc = self._tree_id()
        if itc <= 0:
            self.lbl_recon_status.setText("Enter a tree ID (Forestry tab) first.")
            win.log_console("RECON", "Trunk fit: enter or view a tree ID in the Forestry tab first.", level="warn")
            return
        if getattr(win, "_trunk_fit_worker", None) is not None and win._trunk_fit_worker.isRunning():
            return
        self.btn_fit_trunk.setEnabled(False)
        self.lbl_recon_status.setText(f"Fitting trunk cylinder for Tree #{itc}…")
        win.log_console("RECON", f"Trunk fit started for Tree #{itc} — extracting wood points…", level="info")
        # Worker lives on the window so closeEvent's shutdown loop sees it.
        win._trunk_fit_worker = TrunkFitWorker(win.manager, itc)
        win._trunk_fit_worker.finished.connect(self.on_trunk_fit_finished)
        win._trunk_fit_worker.error.connect(self.on_trunk_fit_error)
        win._trunk_fit_worker.start()

    def on_trunk_fit_finished(self, result: dict):
        self.btn_fit_trunk.setEnabled(True)
        win = self.win
        fit = result.get("fit")
        itc = result.get("itc")
        if not fit:
            self.lbl_recon_status.setText(
                f"Tree #{itc}: no trunk points found (need a segmented wood label).")
            for lab in self._recon_labels.values():
                lab.setText("—")
            win.log_console("RECON", f"Tree #{itc}: no trunk (wood) points found — nothing to fit.", level="warn")
            win._run_js("if (window.clearTrunkCylinder) window.clearTrunkCylinder();")
            return
        ax = fit["axis"]
        self._recon_labels["radius"].setText(f"{fit['radius']:.3f} m")
        self._recon_labels["height"].setText(f"{fit['height']:.2f} m")
        self._recon_labels["diameter"].setText(f"{2*fit['radius']:.3f} m")
        self._recon_labels["axis"].setText(f"{ax[0]:.2f}, {ax[1]:.2f}, {ax[2]:.2f}")
        self._recon_labels["verticality"].setText(f"{fit['verticality']:.3f}")
        self._recon_labels["rmse"].setText(f"{fit['rmse']:.4f} m")
        self._recon_labels["n_points"].setText(f"{fit['n_points']:,}")
        self.lbl_recon_status.setText(
            f"Tree #{itc}: cylinder fitted to {fit['n_points']:,} trunk points.")
        win.log_console("RECON", f"Trunk cylinder Tree #{itc}: r={fit['radius']:.3f} m, "
                         f"h={fit['height']:.2f} m, RMSE={fit['rmse']:.4f} m", level="success")
        # Render the fitted cylinder in the 3D viewport (absolute coords, same
        # frame as the tree overlay).
        params = {"center": fit["center"], "axis": fit["axis"],
                  "radius": fit["radius"], "height": fit["height"]}
        win._run_js(f"if (window.showTrunkCylinder) window.showTrunkCylinder({json.dumps(params)});")

    def on_trunk_fit_error(self, msg: str):
        self.btn_fit_trunk.setEnabled(True)
        self.lbl_recon_status.setText(f"Fit failed: {msg}")
        self.win.log_console("RECON", f"Trunk fit failed: {msg}", level="error")
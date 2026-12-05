"""
Main Application Window for Potree Hybrid Viewer.
Combines:
- QWebEngineView hosting the Potree WebGL streaming renderer.
- Native PyQt6 sidebar with Optimistic Visual Staging, ITC assignment, noise tagging, and deferred LAS commit.
- Top Ribbon Category Bar (File, Point, Settings) with quick tools and HUD integration.
- High-performance streaming deferred commit for massive 200M+ point clouds.
"""

import os
import re
import sys
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional, Dict, Any, List

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QFileDialog, QMessageBox, QProgressBar, QSplitter,
    QFrame, QComboBox, QCheckBox, QSpinBox, QDoubleSpinBox, QSlider, QGroupBox, QStatusBar,
    QListWidget, QListWidgetItem, QPlainTextEdit, QLineEdit,
    QScrollArea, QStackedWidget, QButtonGroup, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QProgressDialog, QSizePolicy, QTabWidget, QGridLayout,
    QDialog
)
from PyQt6.QtCore import Qt, QUrl, QByteArray, pyqtSignal, QObject, QThread, QTimer
from PyQt6.QtGui import QFont, QIcon, QColor, QAction, QActionGroup, QPixmap
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWebEngineCore import QWebEngineSettings

from pointcloud_manager import PointCloudManager
from server import HybridServer
from settings_store import SettingsStore
from workspace import Workspace
from conversion_dialog import ConversionDialog, find_potree_converter
from reconstruction import fit_trunk_cylinder


def _fmt_duration(seconds: float) -> str:
    """Seconds as a compact, readable duration for progress lines."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours} h {minutes:02d} m"
    if minutes:
        return f"{minutes} m {secs:02d} s"
    return f"{secs} s"


class BridgeSignaler(QObject):
    selection_changed = pyqtSignal(dict)
    point_picked = pyqtSignal(dict)
    tree_view_requested = pyqtSignal(dict)
    tree_loaded = pyqtSignal(dict)
    tree_stand_loaded = pyqtSignal(dict)
    tree_filter_selection_changed = pyqtSignal(dict)
    tree_filter_mode_toggled = pyqtSignal(dict)
    edit_applied = pyqtSignal(dict)
    edit_staged = pyqtSignal(dict)
    edit_removed = pyqtSignal(dict)
    edits_cleared = pyqtSignal(dict)
    indexing_event = pyqtSignal(dict)
    segmentation_step = pyqtSignal(dict)
    console_log = pyqtSignal(dict)
    measurement_completed = pyqtSignal(dict)
    crown_map_toggled = pyqtSignal(dict)


class CommitWorker(QThread):
    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, manager: PointCloudManager, input_path: str, output_path: str):
        super().__init__()
        self.manager = manager
        self.input_path = input_path
        self.output_path = output_path

    def run(self):
        import time
        try:
            def cb(processed: int, total: int, msg: str):
                self.progress.emit(processed, total, msg)

            # Write beside the target with the same extension (laspy picks the
            # compressor from it), then swap, so an interrupted commit cannot
            # leave a half-written committed.laz behind.
            base, ext = os.path.splitext(self.output_path)
            tmp_path = f"{base}.writing{int(time.time() * 1000) % 100000}{ext or '.laz'}"

            result = self.manager.commit_staged_edits(
                self.input_path,
                tmp_path,
                progress_cb=cb,
                chunk_size=1_000_000
            )
            os.replace(tmp_path, self.output_path)
            result["output_path"] = self.output_path
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


class SegmentationWorker(QThread):
    """Runs one whole-file ForestFormer3D pass off the GUI thread.

    mode="tract" tiles + merges + stitches; mode="single" is one cylinder pass.
    The ForestFormer3D worker subprocess is shared with the Forestry tab, so
    runs queue behind each other instead of fighting over the GPU.
    """
    progress = pyqtSignal(str)
    log = pyqtSignal(str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, module, in_las: str, out_dir: str, mode: str,
                 tile_size: float, overlap: float, roi=None, model: dict = None,
                 workers: int = 1, look_ahead: int = 1):
        super().__init__()
        self.module = module
        # How many future tiles the engine builds before it needs them. 1 means
        # it blocks on a tile's slices right before that tile's inference.
        self.look_ahead = max(1, int(look_ahead or 1))
        self.in_las = in_las
        self.out_dir = out_dir
        self.mode = mode
        self.tile_size = tile_size
        self.overlap = overlap
        self.roi = roi
        self.model = model
        self.workers = workers
        self._is_stopped = False

    def stop(self):
        self._is_stopped = True
        try:
            if self.module:
                self.module.stop()
        except Exception:
            pass

    def run(self):
        import time
        t0 = time.time()
        w_txt = f" with {self.workers} worker(s)" if self.mode == "tract" and self.workers > 1 else ""
        label = f"tiled tract (tiles + merge + seam stitch){w_txt}" if self.mode == "tract" else "single-cloud cylinder pass"
        self.progress.emit(f"ForestFormer3D {label} on {os.path.basename(self.in_las)}...")
        try:
            kw = {
                "tile_size": self.tile_size,
                "overlap": self.overlap,
                "roi": self.roi,
                "model": self.model,
                "on_output": self.log.emit,
            }
            import inspect
            sig = inspect.signature(self.module.predict_file)
            if "workers" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                kw["workers"] = self.workers
            res = self.module.predict_file(self.in_las, self.out_dir, mode=self.mode, **kw)
            res["elapsed_seconds"] = time.time() - t0
            res["mode"] = self.mode
            self.finished.emit(res)
        except Exception as e:
            if self._is_stopped:
                self.finished.emit({"stopped": True, "elapsed_seconds": time.time() - t0, "mode": self.mode})
            else:
                self.error.emit(str(e))


class CrownExtractionWorker(QThread):
    """Runs semantic-guided crown polygon extraction off the GUI thread."""
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, las_path: Optional[str], las_data: Any = None, *,
                 semantic_mode: str = "leaf", method: str = "concave",
                 alpha: float = 1.5, min_points: int = 15,
                 simplify_tol: float = 0.15):
        super().__init__()
        self.las_path = las_path
        self.las_data = las_data
        self.semantic_mode = semantic_mode
        self.method = method
        self.alpha = alpha
        self.min_points = min_points
        self.simplify_tol = simplify_tol
        self._cancel_event = threading.Event()

    def stop(self):
        self._cancel_event.set()

    def run(self):
        from crown_extractor import CrownExtractionCancelled, extract_crowns_from_las
        try:
            res = extract_crowns_from_las(
                self.las_path,
                las_data=self.las_data,
                semantic_mode=self.semantic_mode,
                method=self.method,
                alpha=self.alpha,
                min_points=self.min_points,
                simplify_tol=self.simplify_tol,
                progress_cb=lambda pct, msg: self.progress.emit(int(pct), str(msg)),
                cancel_check=self._cancel_event.is_set,
            )
            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.finished.emit(res)
        except CrownExtractionCancelled:
            self.cancelled.emit()
        except Exception as e:
            self.error.emit(str(e))


class TrunkFitWorker(QThread):
    """Extract the current tree's trunk points and fit a cylinder, off the GUI thread."""
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, manager: PointCloudManager, itc: int):
        super().__init__()
        self.manager = manager
        self.itc = int(itc)

    def run(self):
        try:
            pts = self.manager.get_trunk_points(self.itc)
            if pts is None or len(pts) == 0:
                self.finished.emit({"itc": self.itc, "fit": None})
                return
            fit = fit_trunk_cylinder(pts)
            self.finished.emit({"itc": self.itc, "fit": fit})
        except Exception as e:
            self.error.emit(str(e))


class CircleStackWorker(QThread):
    """Slice the tree's trunk into slabs of `band` metres and fit a circle to each."""
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, manager: PointCloudManager, itc: int, band: float = 1.0,
                 rmin: float = 0.0, rmax: float = 1e9):
        super().__init__()
        self.manager = manager
        self.itc = int(itc)
        self.band = float(band)
        self.rmin = float(rmin)
        self.rmax = float(rmax)

    def run(self):
        try:
            from trunk_flatten import slice_by_bands, flatten_to_plane
            pts = self.manager.get_trunk_points(self.itc, with_intensity=True)
            if pts is None or len(pts) == 0:
                self.finished.emit({"itc": self.itc, "bands": [], "axis": None})
                return
            # Drop weak returns (intensity < 15000) before fitting, same as 2D view.
            if pts.shape[1] > 3:
                pts = pts[pts[:, 3] >= 15000]
            if len(pts) == 0:
                self.finished.emit({"itc": self.itc, "bands": [], "axis": None})
                return
            flat = flatten_to_plane(pts[:, :3])
            bands = slice_by_bands(pts, band=self.band, ground=None, grid_size=0.05, min_intensity=0)
            from trunk_flatten import detect_branches
            bands = detect_branches(bands)
            bands = [b for b in bands if not b.get("circle_world")
                     or (self.rmin <= b["circle_world"]["radius"] <= self.rmax)]
            axis = flat["axis"].tolist() if flat else None
            self.finished.emit({"itc": self.itc, "bands": bands, "axis": axis})
        except Exception as e:
            self.error.emit(str(e))


class ConfirmSplitDialog(QDialog):
    """Dialog to review and confirm individual Tree IDs when ForestFormer3D splits a tree or segments unassigned stand points."""
    def __init__(self, parent, target_itc: int, n_trees: int, seg_las_path: str, max_itc: int, is_target_included: bool = True):
        super().__init__(parent)
        self.setWindowTitle(f"Confirm ForestFormer3D Tree Split: Tree #{target_itc}" if is_target_included else "Confirm ForestFormer3D Segmentation: New Trees")
        self.resize(460, 360)
        self.target_itc = target_itc
        self.n_trees = n_trees
        self.seg_las_path = seg_las_path
        self.max_itc = max_itc
        self.is_target_included = is_target_included
        self.id_spinners = []
        self.action_choice = "cancel"
        self.init_ui()

    def init_ui(self):
        v = QVBoxLayout(self)
        v.setSpacing(12)

        if self.is_target_included:
            lbl_title = QLabel(f"<b>ForestFormer3D Split: Tree #{self.target_itc}</b>")
            lbl_title.setStyleSheet("font-size: 13px; color: #10b981;")
            v.addWidget(lbl_title)

            lbl_desc = QLabel(
                f"ForestFormer3D detected <b>{self.n_trees} individual trees</b> in Tree #{self.target_itc}.<br>"
                "Assign Tree IDs below to update the master point cloud:"
            )
        else:
            lbl_title = QLabel(f"<b>ForestFormer3D Segmentation: New Trees (Stand Points)</b>")
            lbl_title.setStyleSheet("font-size: 13px; color: #10b981;")
            v.addWidget(lbl_title)

            lbl_desc = QLabel(
                f"ForestFormer3D detected <b>{self.n_trees} new individual trees</b> in the selected stand points near Tree #{self.target_itc}.<br>"
                "Assign new Tree IDs below to update the master point cloud:"
            )
        lbl_desc.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        v.addWidget(lbl_desc)

        grp = QGroupBox("Tree ID Assignments")
        v_grp = QVBoxLayout(grp)
        v_grp.setSpacing(8)

        for i in range(self.n_trees):
            h = QHBoxLayout()
            lbl = QLabel(f"Tree {i + 1} (Cluster {i}):")
            lbl.setStyleSheet("font-weight: 600; color: #f8fafc;")
            spin = QSpinBox()
            spin.setRange(1, 9999999)
            if i == 0 and self.is_target_included:
                spin.setValue(self.target_itc)
            else:
                offset = i if self.is_target_included else (i + 1)
                spin.setValue(self.max_itc + offset)
            spin.setStyleSheet("padding: 4px 8px; font-size: 12px;")
            self.id_spinners.append(spin)
            h.addWidget(lbl)
            h.addWidget(spin)
            v_grp.addLayout(h)

        lbl_ground = QLabel("• Surrounding non-tree points will be classified as Ground (Class 2, ITC 0)")
        lbl_ground.setStyleSheet("color: #94a3b8; font-size: 10px; font-style: italic;")
        v_grp.addWidget(lbl_ground)

        v.addWidget(grp)

        h_btns = QHBoxLayout()
        btn_cancel = QPushButton("Cancel")
        btn_cancel.setStyleSheet("padding: 6px 12px; font-size: 11px;")
        btn_cancel.clicked.connect(self.reject)

        self.btn_stage = QPushButton("Stage for LAS Commit")
        self.btn_stage.setStyleSheet("padding: 6px 12px; background-color: #334155; color: #e2e8f0; font-size: 11px; border-radius: 4px;")
        self.btn_stage.setToolTip("Add this split to the Staged Edits list to review and commit later.")
        self.btn_stage.clicked.connect(lambda: self._finish("stage"))

        self.btn_commit_octree = QPushButton("Commit to Octree Now (Instant)")
        self.btn_commit_octree.setStyleSheet("padding: 6px 14px; background-color: #0284c7; color: white; font-weight: 700; font-size: 11px; border-radius: 4px;")
        self.btn_commit_octree.setToolTip("Patch octree.bin and metadata.json in place immediately (~2s) and refresh viewer.")
        self.btn_commit_octree.clicked.connect(lambda: self._finish("octree"))

        self.btn_commit_both = QPushButton("Commit to File & Octree...")
        self.btn_commit_both.setStyleSheet("padding: 6px 14px; background-color: #059669; color: white; font-weight: 700; font-size: 11px; border-radius: 4px;")
        self.btn_commit_both.setToolTip("Save new LAS/LAZ file AND update the loaded Potree octree in place.")
        self.btn_commit_both.clicked.connect(lambda: self._finish("both"))

        h_btns.addWidget(btn_cancel)
        h_btns.addStretch()
        h_btns.addWidget(self.btn_stage)
        h_btns.addWidget(self.btn_commit_octree)
        h_btns.addWidget(self.btn_commit_both)
        v.addLayout(h_btns)

    def _finish(self, choice: str):
        self.action_choice = choice
        self.accept()

    def get_id_mapping(self) -> dict:
        mapping = {}
        for i, spin in enumerate(self.id_spinners):
            mapping[i] = spin.value()
        return mapping


class EditHistoryDialog(QDialog):
    """Dialog to review logged edits and revert/undo changes in the active dataset."""

    def __init__(self, parent, settings_store: SettingsStore, potree_dir: Optional[str] = None):
        super().__init__(parent)
        self.setWindowTitle("Edit History & Undo / Revert")
        self.resize(820, 500)
        self.settings_store = settings_store
        self.potree_dir = potree_dir
        self.selected_edit = None
        self.edits = []
        self.init_ui()
        self.load_history()

    def init_ui(self):
        v = QVBoxLayout(self)
        v.setSpacing(10)

        lbl_title = QLabel("<b>Point Cloud Edit History (Database Log)</b>")
        lbl_title.setStyleSheet("font-size: 14px; color: #10b981;")
        v.addWidget(lbl_title)

        lbl_desc = QLabel(
            "Below is the persistent log of all tree splits and octree edits recorded in <code>settings.db</code>.<br>"
            "You can review previous actions and revert any committed split in-place."
        )
        lbl_desc.setStyleSheet("color: #94a3b8; font-size: 11px;")
        v.addWidget(lbl_desc)

        self.table = QTableWidget()
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels([
            "ID", "Timestamp", "Type", "Target Tree", "Assigned IDs", "Points Changed", "Status"
        ])
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        v.addWidget(self.table)

        self.lbl_details = QLabel("Select an edit above to view details.")
        self.lbl_details.setStyleSheet("font-size: 11px; color: #cbd5e1; background-color: #1e293b; padding: 8px; border-radius: 4px;")
        self.lbl_details.setWordWrap(True)
        v.addWidget(self.lbl_details)

        h_btns = QHBoxLayout()
        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.clicked.connect(self.load_history)
        h_btns.addWidget(self.btn_refresh)

        h_btns.addStretch()

        self.btn_revert = QPushButton("Revert Selected Edit in Octree")
        self.btn_revert.setStyleSheet("padding: 6px 14px; background-color: #dc2626; color: white; font-weight: 700; border-radius: 4px;")
        self.btn_revert.setEnabled(False)
        self.btn_revert.clicked.connect(self._revert_selected)
        h_btns.addWidget(self.btn_revert)

        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        h_btns.addWidget(btn_close)

        v.addLayout(h_btns)

    def load_history(self):
        self.edits = self.settings_store.get_edit_history(self.potree_dir)
        self.table.setRowCount(len(self.edits))
        for row, rec in enumerate(self.edits):
            self.table.setItem(row, 0, QTableWidgetItem(f"#{rec.get('id')}"))
            self.table.setItem(row, 1, QTableWidgetItem(str(rec.get("timestamp", ""))[:19]))
            self.table.setItem(row, 2, QTableWidgetItem(str(rec.get("edit_type", ""))))
            self.table.setItem(row, 3, QTableWidgetItem(f"Tree #{rec.get('target_itc')}" if rec.get("target_itc") else "-"))
            assigned = rec.get("assigned_itcs", [])
            self.table.setItem(row, 4, QTableWidgetItem(str(assigned)))
            pts = rec.get("points_affected", 0)
            self.table.setItem(row, 5, QTableWidgetItem(f"{pts:,}"))

            status = rec.get("status", "committed")
            item_status = QTableWidgetItem(status.capitalize())
            if status == "committed":
                item_status.setForeground(QColor("#10b981"))
            else:
                item_status.setForeground(QColor("#94a3b8"))
            self.table.setItem(row, 6, item_status)

        self.btn_revert.setEnabled(False)
        self.lbl_details.setText(f"Loaded {len(self.edits)} edit records from database.")

    def _on_row_selected(self):
        rows = self.table.selectedIndexes()
        if not rows:
            self.btn_revert.setEnabled(False)
            return
        row = rows[0].row()
        if 0 <= row < len(self.edits):
            rec = self.edits[row]
            self.selected_edit = rec
            status = rec.get("status", "committed")
            self.btn_revert.setEnabled(status == "committed")
            seg_path = rec.get("segmented_las_path", "")
            self.lbl_details.setText(
                f"<b>Edit #{rec.get('id')}</b> | Timestamp: {rec.get('timestamp')}<br>"
                f"• Target Tree: #{rec.get('target_itc')} &rarr; Assigned IDs: {rec.get('assigned_itcs')}<br>"
                f"• Points Changed: {rec.get('points_affected', 0):,} | Status: <b>{status}</b><br>"
                f"• Segmented LAS: <code>{os.path.basename(seg_path) if seg_path else 'None'}</code>"
            )

    def _revert_selected(self):
        if not self.selected_edit:
            return
        rec = self.selected_edit
        edit_id = rec.get("id")
        target_itc = rec.get("target_itc")
        target_desc = f"Tree #{target_itc}" if target_itc else "Stand Segmentation (Unassigned Points)"
        reply = QMessageBox.question(
            self,
            "Confirm Revert",
            f"Are you sure you want to revert Edit #{edit_id} ({target_desc})?\n\n"
            f"This will restore the original points in the octree in-place and mark this edit as reverted.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        parent = self.parent()
        potree_dir = self.potree_dir or getattr(parent, "current_potree_dir", None)
        if not potree_dir or not os.path.isdir(potree_dir):
            QMessageBox.warning(self, "No Octree", "No active Potree octree folder loaded to revert.")
            return

        try:
            parent.log_console("OCTREE", f"Reverting Edit #{edit_id} ({target_desc}) in octree...", level="info")
            res = parent.manager.revert_potree_octree(potree_dir, rec)
            rev_pts = res.get("reverted_points", 0)
            self.settings_store.mark_edit_reverted(edit_id)
            self.settings_store.revert_tree_edits_by_edit_id(edit_id)
            if target_itc:
                self.settings_store.revert_tree_edits_by_parent_itc(target_itc)
                parent.manager.clear_tree_cache(target_itc)
                parent._run_js(f"if (window.invalidateTreeCache) window.invalidateTreeCache({target_itc});")

            # Invalidate caches in Python and JavaScript
            for a_id in rec.get("assigned_itcs", []):
                parent.manager.clear_tree_cache(int(a_id))
                parent._run_js(f"if (window.invalidateTreeCache) window.invalidateTreeCache({int(a_id)});")
            parent.manager.sync_tree_edits_from_db(self.settings_store)

            # Remove from staged edits if currently present
            parent.manager.staged_edits = [
                e for e in parent.manager.staged_edits
                if e.get("db_edit_id") != edit_id and (target_itc is None or e.get("target_itc") != target_itc)
            ]
            parent.refresh_staged_edits_table()
            if target_itc:
                # One awaited script: reloadCurrentPointCloud ends with
                # viewer.zoomTo(pc); firing viewTreeById unawaited in parallel
                # let the zoom land AFTER the tree camera placement.
                parent._run_js(
                    "(async () => { await window.reloadCurrentPointCloud();"
                    f" window.viewTreeById({target_itc}); }})();")
            else:
                parent._run_js("window.reloadCurrentPointCloud();")

            parent.log_console("OCTREE", f"✓ Reverted {rev_pts:,} points in octree.bin for Edit #{edit_id}.", level="success")
            parent.log_console("DB", f"✓ Marked Edit #{edit_id} as reverted in settings.db.", level="success")

            QMessageBox.information(
                self,
                "Revert Complete",
                f"Successfully reverted Edit #{edit_id} in-place!\n\n"
                f"• Tree #{target_itc} restored ({rev_pts:,} points updated).\n"
                f"• Octree reloaded in viewer."
            )
            self.load_history()
        except Exception as e:
            QMessageBox.critical(self, "Revert Failed", f"Failed to revert edit in octree:\n\n{e}")


class MainWindow(QMainWindow):
    def __init__(self, server: HybridServer, manager: PointCloudManager, potree_dir: str,
                 initial_path: Optional[str] = None):
        super().__init__()
        self.server = server
        self.manager = manager
        self.potree_dir = potree_dir

        self.current_las_path: Optional[str] = None
        self.current_potree_url: Optional[str] = None
        self.current_potree_dir: Optional[str] = None
        self.workspace: Optional[Workspace] = None
        # ForestFormer3D full-pipeline tab state
        self.seg_worker: Optional[SegmentationWorker] = None
        self._seg_result: Optional[str] = None
        self._seg_run_dir: Optional[str] = None
        self._seg_advanced: Dict[str, str] = {}
        self._seg_closing = False
        self._seg_tiles_logged = 0
        self._seg_timer = QTimer(self)
        self._seg_timer.setInterval(1200)
        self._seg_timer.timeout.connect(self._on_seg_tick)
        # Crown Extraction tab state
        self.crown_worker: Optional[CrownExtractionWorker] = None
        self._crown_result: Optional[Dict[str, Any]] = None
        self.commit_dialog: Optional[QProgressDialog] = None
        self.commit_worker: Optional[CommitWorker] = None
        self.conversion_dialog: Optional[ConversionDialog] = None
        self._active_tool = "nav"
        self._tool_buttons: dict = {}

        # Persisted settings (SQLite key/value in the project folder)
        potree_dir_abs = os.path.abspath(potree_dir) if potree_dir else os.getcwd()
        self._settings_store = SettingsStore(
            os.path.join(os.path.dirname(potree_dir_abs), "settings.db"))
        self._settings_applied = False
        self._settings_timer = QTimer(self)
        self._settings_timer.setSingleShot(True)
        self._settings_timer.setInterval(450)
        self._settings_timer.timeout.connect(self._save_settings)

        self.signaler = BridgeSignaler()
        self.signaler.selection_changed.connect(self.on_selection_changed)
        self.signaler.point_picked.connect(self.on_point_picked)
        self.signaler.tree_view_requested.connect(self.on_tree_view_requested)
        self.signaler.tree_loaded.connect(self.on_tree_loaded)
        self.signaler.tree_stand_loaded.connect(self._on_tree_stand_loaded)
        self.signaler.tree_filter_selection_changed.connect(self._on_tree_filter_selection_changed)
        self.signaler.tree_filter_mode_toggled.connect(self._on_tree_filter_mode_toggled_from_hud)
        self.signaler.edit_applied.connect(self.on_edit_applied)
        self.signaler.edit_staged.connect(self.on_edit_staged)
        self.signaler.edit_removed.connect(self.on_edit_removed)
        self.signaler.edits_cleared.connect(self.on_edits_cleared)
        self.signaler.indexing_event.connect(self.on_indexing_event)
        self.signaler.segmentation_step.connect(self._on_segmentation_step)
        self.signaler.console_log.connect(self._on_console_log_event)
        self.signaler.crown_map_toggled.connect(self._on_crown_map_toggled_from_web)

        # Wire server events to Qt signals (thread-safe UI updates)
        self.server.on_event(self._on_server_event)

        # Register manager background indexing callback
        self.manager.add_indexing_callback(lambda data: self.signaler.indexing_event.emit(data))
        self.manager.set_settings_store(self.settings_store)

        self.init_ui()
        self._wire_settings_persistence()

        # Auto-load a cloud given on the command line (runs after the viewer
        # page exists; _run_js queues JS until loadFinished).
        if initial_path:
            QTimer.singleShot(500, lambda: self._load_initial_path(initial_path))

    @property
    def settings_store(self) -> SettingsStore:
        # A bound master owns its own workspace database (edits.db inside
        # <stem>.potreeedit/); the potree-folder settings.db is the fallback
        # for cloud folders opened without a LAS.
        ws = getattr(self, "workspace", None)
        if ws is not None:
            if getattr(self, "_settings_store", None) is not ws.store:
                self._settings_store = ws.store
            return ws.store
        potree_dir = getattr(self, "current_potree_dir", None) or getattr(self, "potree_dir", None)
        if potree_dir and os.path.exists(potree_dir):
            db_dir = os.path.dirname(os.path.abspath(potree_dir))
        else:
            db_dir = os.path.dirname(os.path.abspath(__file__))
        db_path = os.path.join(db_dir, "settings.db")
        if not hasattr(self, "_settings_store") or self._settings_store.path != db_path:
            self._settings_store = SettingsStore(db_path)
        return self._settings_store

    @settings_store.setter
    def settings_store(self, store: SettingsStore):
        self._settings_store = store

    def _attach_workspace(self, las_path: str):
        """Bind the sidecar workspace of a master LAS/LAZ.

        <stem>.potreeedit/ holds this dataset's edit database, ForestFormer3D
        split files and the cumulative committed.laz. Attaching also restores
        staged edits left over from a previous session.
        """
        try:
            ws = Workspace(las_path).ensure()
        except OSError as e:
            self.workspace = None
            self.status_bar.showMessage(f"Workspace unavailable ({e}); using default settings.db")
            return None
        self.workspace = ws
        self.settings_store = ws.store
        self.manager.workspace = ws
        if hasattr(self.manager, "set_settings_store"):
            self.manager.set_settings_store(ws.store)

        restored = 0
        try:
            saved = ws.load_staged()
        except Exception as e:
            print(f"[MainWindow] Could not read staged edits snapshot: {e}")
            saved = []
        if saved:
            self.manager.clear_staged_edits()
            for e in saved:
                self.manager.add_staged_edit(e)
            restored = len(saved)
            self.refresh_staged_edits_table()
        if hasattr(self, "lbl_save_status") and restored:
            self.lbl_save_status.setText(
                f"Status: <span style='color:#f59e0b;'>{restored} Uncommitted Edits</span>")
        self.log_console(
            "WORKSPACE",
            f"Attached {os.path.basename(ws.root)} "
            f"({'committed cloud present' if ws.has_committed else 'no committed cloud yet'})"
            + (f" · restored {restored} staged edit(s)" if restored else ""),
            level="info")
        return ws

    def open_edit_history_dialog(self):
        """Open the Edit History & Revert dialog."""
        potree_dir = getattr(self, "current_potree_dir", None) or getattr(self, "potree_dir", None)
        dlg = EditHistoryDialog(self, self.settings_store, potree_dir)
        dlg.exec()

    def _load_initial_path(self, path: str):
        path = os.path.abspath(path)
        if os.path.isdir(path):
            for entry in ("metadata.json", "cloud.js"):
                if os.path.exists(os.path.join(path, entry)):
                    self.open_potree_path(os.path.join(path, entry))
                    return
            # Search immediate subdirectories for converted cloud
            try:
                for sub in sorted(os.listdir(path)):
                    sub_path = os.path.join(path, sub)
                    if os.path.isdir(sub_path):
                        for entry in ("metadata.json", "cloud.js"):
                            if os.path.exists(os.path.join(sub_path, entry)):
                                self.open_potree_path(os.path.join(sub_path, entry))
                                return
                # Search for LAS/LAZ files in folder
                for f in sorted(os.listdir(path)):
                    if f.lower().endswith((".laz", ".las")):
                        self.open_las_path(os.path.join(path, f), offer_conversion=False)
                        return
            except Exception as e:
                print(f"[MainWindow] Error reading directory {path}: {e}")
        elif os.path.isfile(path):
            self.open_las_path(path, offer_conversion=False)

    def _on_server_event(self, event_name: str, data: dict):
        if event_name == "selection_changed":
            self.signaler.selection_changed.emit(data)
        elif event_name == "point_picked":
            self.signaler.point_picked.emit(data)
        elif event_name in ("tree_view_requested", "view_tree_requested"):
            self.signaler.tree_view_requested.emit(data)
        elif event_name == "tree_loaded":
            self.signaler.tree_loaded.emit(data)
        elif event_name == "tree_stand_loaded":
            self.signaler.tree_stand_loaded.emit(data)
        elif event_name == "tree_filter_selection_changed":
            self.signaler.tree_filter_selection_changed.emit(data)
        elif event_name == "tree_filter_mode_toggled":
            self.signaler.tree_filter_mode_toggled.emit(data)
        elif event_name == "edit_applied":
            self.signaler.edit_applied.emit(data)
        elif event_name == "edit_staged":
            self.signaler.edit_staged.emit(data)
        elif event_name == "edit_removed":
            self.signaler.edit_removed.emit(data)
        elif event_name == "edits_cleared":
            self.signaler.edits_cleared.emit(data)
        elif event_name == "segmentation_step":
            self.signaler.segmentation_step.emit(data)
        elif event_name == "console_log":
            self.signaler.console_log.emit(data)
        elif event_name == "crown_map_toggled":
            self.signaler.crown_map_toggled.emit(data)
        elif event_name in ("measurement_completed", "measure_completed", "measurement"):
            self.signaler.measurement_completed.emit(data)
            msg = data.get("msg", "")
            if not msg:
                d3d = data.get("distance_3d", 0.0)
                dxy = data.get("distance_xy", 0.0)
                dz = data.get("delta_z", 0.0)
                p1 = data.get("p1", {})
                p2 = data.get("p2", {})
                msg = f"Measured: 3D = {d3d:.3f} m | Horiz (ΔXY) = {dxy:.3f} m | Vert (ΔZ) = {dz:.3f} m | P1: ({p1.get('x', 0):.2f}, {p1.get('y', 0):.2f}, {p1.get('z', 0):.2f}) → P2: ({p2.get('x', 0):.2f}, {p2.get('y', 0):.2f}, {p2.get('z', 0):.2f})"
            # This handler runs on the HTTP serve thread — never touch Qt
            # widgets here; route the console line through the queued signal.
            self.signaler.console_log.emit(
                {"category": "MEASURE", "msg": msg, "level": "success"})

    def init_ui(self):
        self.setWindowTitle("Potree Hybrid Editor (LOD Streaming + Optimistic Visual Staging)")
        self.resize(1440, 920)

        # Build application menu bar (hidden in favor of top Ribbon Category Bar)
        self.init_menu_bar()
        self.menuBar().setVisible(False)

        # Dark theme styling
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e24;
                color: #e2e8f0;
            }
            QMenuBar {
                background-color: #111827;
                color: #e2e8f0;
                border-bottom: 1px solid #334155;
                padding: 3px 6px;
                font-size: 13px;
            }
            QMenuBar::item {
                background: transparent;
                padding: 4px 10px;
                border-radius: 4px;
            }
            QMenuBar::item:selected {
                background-color: #1e293b;
                color: #60a5fa;
            }
            QMenu {
                background-color: #181f2a;
                color: #f1f5f9;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 4px;
            }
            QMenu::item {
                padding: 5px 22px 5px 12px;
                border-radius: 4px;
            }
            QMenu::item:selected {
                background-color: #2563eb;
                color: #ffffff;
            }
            QMenu::separator {
                height: 1px;
                background-color: #334155;
                margin: 4px 8px;
            }
            QGroupBox {
                border: 1px solid #334155;
                border-radius: 10px;
                margin-top: 16px;
                padding: 26px 10px 12px 10px;
                font-weight: 700;
                color: #60a5fa;
                font-size: 10px;
                letter-spacing: 1px;
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #1a212e, stop:1 #161b22);
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                top: -3px;
                padding: 0 6px;
                background-color: transparent;
            }
            QPushButton {
                background-color: #2563eb;
                color: #ffffff;
                border: 1px solid #3b82f6;
                border-radius: 6px;
                padding: 7px 14px;
                font-weight: 500;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #1d4ed8;
            }
            QPushButton:pressed {
                background-color: #1e40af;
            }
            QPushButton#btnSecondary {
                background-color: #374151;
                border-color: #4b5563;
                color: #e5e7eb;
            }
            QPushButton#btnSecondary:hover {
                background-color: #4b5563;
            }
            QPushButton#btnDanger {
                background-color: #b91c1c;
                border-color: #dc2626;
                color: #fef2f2;
            }
            QPushButton#btnDanger:hover {
                background-color: #991b1b;
            }
            QPushButton#btnSuccess {
                background-color: #059669;
                border-color: #10b981;
                color: #ffffff;
                font-weight: bold;
            }
            QPushButton#btnSuccess:hover {
                background-color: #047857;
            }
            QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #0f172a;
                border: 1px solid #334155;
                border-radius: 5px;
                color: #f1f5f9;
                padding: 4px 8px;
                font-size: 13px;
            }
            QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
                border-color: #3b82f6;
            }
            QSlider::groove:horizontal {
                height: 5px;
                background: #334155;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: #3b82f6;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #60a5fa;
                width: 14px;
                margin-top: -5px;
                margin-bottom: -5px;
                border-radius: 7px;
            }
            QStatusBar {
                background-color: #0f172a;
                color: #94a3b8;
                border-top: 1px solid #1e293b;
                font-size: 12px;
            }
            /* Ribbon Category Header Bar */
            QFrame#ribbonCategoryBar {
                background-color: #0b0f17;
                border-bottom: 1px solid #1e293b;
                min-height: 30px;
                max-height: 30px;
            }
            QPushButton.ribbonCategoryTab {
                background-color: transparent;
                border: none;
                border-bottom: 2px solid transparent;
                color: #94a3b8;
                font-size: 12px;
                font-weight: 600;
                padding: 4px 14px;
                border-radius: 0px;
            }
            QPushButton.ribbonCategoryTab:hover {
                color: #f8fafc;
                background-color: rgba(255, 255, 255, 0.04);
            }
            QPushButton.ribbonCategoryTab:checked {
                color: #38bdf8;
                border-bottom: 2px solid #38bdf8;
                background-color: #161f30;
            }
            /* Ribbon Content Stack */
            QStackedWidget#ribbonStack {
                background-color: #131b26;
                border-bottom: 1px solid #233147;
                min-height: 92px;
                max-height: 92px;
            }
            QFrame.ribbonGroup {
                background-color: #182232;
                border: 1px solid #283952;
                border-radius: 6px;
            }
            QLabel.ribbonTitle {
                font-size: 10px;
                font-weight: 700;
                color: #64748b;
                letter-spacing: 0.06em;
            }
            QLabel.ribbonLabel {
                font-size: 11px;
                color: #94a3b8;
                font-weight: 500;
            }
            QComboBox.ribbonCombo {
                background-color: #0b111c;
                border: 1px solid #2b3d56;
                border-radius: 4px;
                color: #f8fafc;
                padding: 2px 6px;
                font-size: 11px;
                min-width: 85px;
                max-height: 22px;
            }
            QComboBox.ribbonCombo:hover {
                border-color: #38bdf8;
            }
            QDoubleSpinBox.ribbonSpin {
                background-color: #0b111c;
                border: 1px solid #2b3d56;
                border-radius: 4px;
                color: #f8fafc;
                padding: 2px 4px;
                font-size: 11px;
                max-height: 22px;
            }
            /* QSpinBox does not inherit the QDoubleSpinBox type selector above, and the
               untyped global rule (13px font, 4px padding) made it 33px tall -- taller
               than the ribbon page can spare. */
            QSpinBox.ribbonSpin {
                background-color: #0b111c;
                border: 1px solid #2b3d56;
                border-radius: 4px;
                color: #f8fafc;
                padding: 2px 4px;
                font-size: 11px;
                max-height: 22px;
            }
            QLineEdit.ribbonEdit {
                background-color: #0b111c;
                border: 1px solid #2b3d56;
                border-radius: 4px;
                color: #f8fafc;
                padding: 2px 6px;
                font-size: 11px;
                max-height: 22px;
            }
            QPushButton.ribbonToolBtn {
                background-color: #1f2c40;
                border: 1px solid #334764;
                color: #f1f5f9;
                font-size: 11px;
                font-weight: 500;
                padding: 4px 10px;
                border-radius: 4px;
            }
            QPushButton.ribbonToolBtn:hover {
                background-color: #2b3e5a;
                border-color: #38bdf8;
            }
            QPushButton.ribbonToolBtn:checked {
                background-color: #155e75;
                border-color: #38bdf8;
                color: #ffffff;
            }
            QCheckBox {
                color: #e2e8f0;
                font-size: 11px;
                spacing: 6px;
            }
            QCheckBox::indicator {
                width: 14px;
                height: 14px;
                border-radius: 3px;
                border: 1px solid #475569;
                background-color: #0f172a;
            }
            QCheckBox::indicator:hover {
                border-color: #38bdf8;
            }
            QCheckBox::indicator:checked {
                background-color: #0284c7;
                border-color: #38bdf8;
            }
            /* Staged Edits Table */
            QTableWidget {
                background-color: #0f172a;
                border: 1px solid #334155;
                border-radius: 8px;
                gridline-color: #1e293b;
                color: #cbd5e1;
                font-size: 12px;
                padding: 2px;
            }
            QTableWidget::item {
                padding: 3px 4px;
                border-radius: 4px;
            }
            QTableWidget::item:hover {
                background-color: #1e293b;
            }
            QTableWidget::item:selected {
                background-color: #1d4ed8;
                color: #ffffff;
            }
            QHeaderView::section {
                background-color: transparent;
                color: #64748b;
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 0.5px;
                border: none;
                border-bottom: 1px solid #1e293b;
                padding: 4px;
            }
            /* Sidebar TabWidget */
            QTabWidget::pane {
                border: 1px solid #30363d;
                background-color: #111827;
                border-radius: 6px;
            }
            QTabBar::tab {
                background-color: #0d1117;
                color: #8b949e;
                padding: 6px 12px;
                font-weight: 600;
                font-size: 11px;
                border: 1px solid #30363d;
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background-color: #1e293b;
                color: #58a6ff;
                border-bottom: 2px solid #38bdf8;
            }
            QTabBar::tab:hover:!selected {
                background-color: #161f2e;
                color: #c9d1d9;
            }
        """)

        # Main Central Container with Ribbon on Top
        central_widget = QWidget()
        central_layout = QVBoxLayout(central_widget)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)

        # 1. Top Ribbon Bar (Fixed height, never stretches vertically)
        ribbon_bar = self.create_ribbon_bar()
        central_layout.addWidget(ribbon_bar, 0)

        # 2. Splitter (Sidebar + Potree WebGL Viewport)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter = splitter

        sidebar = self.create_sidebar()
        sidebar.setMinimumWidth(340)
        sidebar.setMaximumWidth(450)

        # QWebEngineView setup
        self.web_view = QWebEngineView()
        self._page_ready = False
        self._js_queue: list = []
        settings = self.web_view.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)

        # Point WebEngine to the local hybrid server
        viewer_url = f"http://127.0.0.1:{self.server.port}/index.html"
        self.web_view.loadFinished.connect(self._on_page_load_finished)
        self.web_view.load(QUrl(viewer_url))

        # Right-hand review panel (Filter + Auto Review). It belongs to the tree
        # overlay being inspected, so it mirrors the main sidebar across the viewport
        # instead of competing for tabs with the dataset pages.
        self.review_panel = self.create_review_panel()
        self.review_panel.setMinimumWidth(300)
        self.review_panel.setMaximumWidth(460)
        # The Filter / Auto Review panel belongs to the Forestry tab only; it is
        # shown/hidden by _on_sidebar_tab_changed. The sidebar opens on Layers, so
        # start hidden.
        self.review_panel.setVisible(False)

        splitter.addWidget(sidebar)
        splitter.addWidget(self.web_view)
        splitter.addWidget(self.review_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)   # the 3D view takes the slack
        splitter.setStretchFactor(2, 0)
        splitter.setCollapsible(0, True)
        splitter.setCollapsible(1, False)
        splitter.setCollapsible(2, True)
        # Open with both panels at full width (persisted sizes take over after
        # the first relaunch).
        splitter.setSizes([420, 900, 380])

        # Main vertical splitter: top is sidebar+webview, bottom is resizable console drawer
        self.main_vsplitter = QSplitter(Qt.Orientation.Vertical)
        self.main_vsplitter.setObjectName("mainVSplitter")
        self.main_vsplitter.addWidget(splitter)

        # Activity & Console Log Panel
        self.console_panel = self._create_console_panel()
        self.main_vsplitter.addWidget(self.console_panel)

        self.main_vsplitter.setStretchFactor(0, 1)
        self.main_vsplitter.setStretchFactor(1, 0)
        self.main_vsplitter.setCollapsible(0, False)
        self.main_vsplitter.setCollapsible(1, True)
        # The console is the window into long-running processes (indexing, AI
        # segmentation), so it opens with the app; the drawer keeps its height.
        self.console_panel.setVisible(True)
        self.main_vsplitter.setSizes([780, 200])

        central_layout.addWidget(self.main_vsplitter, 1)
        central_layout.setStretchFactor(ribbon_bar, 0)
        central_layout.setStretchFactor(self.main_vsplitter, 1)
        self.setCentralWidget(central_widget)

        # Status Bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

        self.btn_toggle_console = QPushButton("▲ Console")
        self.btn_toggle_console.setObjectName("btnToggleConsole")
        self.btn_toggle_console.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_console.setToolTip("Show activity & AI segmentation console logs (resizable)")
        self.btn_toggle_console.setStyleSheet("""
            QPushButton#btnToggleConsole {
                background-color: #1e293b;
                color: #38bdf8;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 2px 10px;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#btnToggleConsole:hover {
                background-color: #334155;
                color: #f8fafc;
                border-color: #0284c7;
            }
        """)
        self.btn_toggle_console.clicked.connect(self.toggle_console_panel)
        self.status_bar.addWidget(self.btn_toggle_console)
        self._set_console_open(True)     # starts open; the saved choice wins later

        self.lbl_status_live_msg = QLabel("Ready. Open a point cloud or Potree dataset to begin.")
        self.lbl_status_live_msg.setStyleSheet("color: #94a3b8; font-size: 11px; padding-left: 8px;")
        self.status_bar.addWidget(self.lbl_status_live_msg, 1)

        # Indexing Indicator Pill (only visible when actively indexing)
        self._init_indexing_pill()

    # -------------------------------------------------------------------------
    # Activity & AI Segmentation Console
    # -------------------------------------------------------------------------
    def _create_console_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("consolePanel")
        panel.setStyleSheet("""
            QFrame#consolePanel {
                background-color: #0b0f19;
                border-top: 2px solid #1e293b;
            }
        """)
        v = QVBoxLayout(panel)
        v.setContentsMargins(8, 4, 8, 4)
        v.setSpacing(4)

        # Header toolbar
        h_head = QHBoxLayout()
        h_head.setContentsMargins(4, 2, 4, 2)
        h_head.setSpacing(8)

        lbl_icon = QLabel("📟")
        lbl_icon.setStyleSheet("font-size: 13px; background: transparent;")

        lbl_title = QLabel("Activity & AI Segmentation Console")
        lbl_title.setStyleSheet("font-size: 12px; font-weight: 700; color: #f8fafc; background: transparent;")

        self.lbl_console_status = QLabel("Ready")
        self.lbl_console_status.setStyleSheet("""
            background-color: #1e293b;
            color: #38bdf8;
            border-radius: 3px;
            padding: 2px 6px;
            font-size: 10px;
            font-weight: 600;
        """)

        h_head.addWidget(lbl_icon)
        h_head.addWidget(lbl_title)
        h_head.addWidget(self.lbl_console_status)
        h_head.addStretch()

        btn_copy = QPushButton("Copy")
        btn_copy.setToolTip("Copy entire console log to clipboard")
        btn_copy.setStyleSheet("""
            QPushButton {
                background-color: #1e293b;
                color: #94a3b8;
                border: 1px solid #334155;
                border-radius: 3px;
                padding: 2px 8px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #334155;
                color: #f8fafc;
            }
        """)
        btn_copy.clicked.connect(self._copy_console_logs)

        btn_clear = QPushButton("Clear")
        btn_clear.setToolTip("Clear console history")
        btn_clear.setStyleSheet("""
            QPushButton {
                background-color: #1e293b;
                color: #94a3b8;
                border: 1px solid #334155;
                border-radius: 3px;
                padding: 2px 8px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #334155;
                color: #f8fafc;
            }
        """)
        btn_clear.clicked.connect(self._clear_console_logs)

        self.chk_autoscroll = QCheckBox("Auto-scroll")
        self.chk_autoscroll.setChecked(True)
        self.chk_autoscroll.setStyleSheet("color: #94a3b8; font-size: 11px;")

        btn_expand = QPushButton("⤢")
        btn_expand.setToolTip("Expand console height")
        btn_expand.setStyleSheet("""
            QPushButton {
                background: transparent;
                color: #94a3b8;
                font-size: 13px;
                font-weight: bold;
                border: none;
                padding: 0 4px;
            }
            QPushButton:hover {
                color: #38bdf8;
            }
        """)
        btn_expand.clicked.connect(self._toggle_console_expand)

        btn_close = QPushButton("✕")
        btn_close.setToolTip("Collapse console panel (drag splitter or click ▲ Console to restore)")
        btn_close.setStyleSheet("""
            QPushButton {
                background: transparent;
                color: #94a3b8;
                font-size: 13px;
                font-weight: bold;
                border: none;
                padding: 0 4px;
            }
            QPushButton:hover {
                color: #ef4444;
            }
        """)
        btn_close.clicked.connect(self.toggle_console_panel)

        h_head.addWidget(self.chk_autoscroll)
        h_head.addWidget(btn_copy)
        h_head.addWidget(btn_clear)
        h_head.addWidget(btn_expand)
        h_head.addWidget(btn_close)
        v.addLayout(h_head)

        # Log Text Area
        self.txt_console = QPlainTextEdit()
        self.txt_console.setReadOnly(True)
        self.txt_console.setMaximumBlockCount(2000)
        self.txt_console.setStyleSheet("""
            QPlainTextEdit {
                background-color: #060911;
                color: #e2e8f0;
                border: 1px solid #1e293b;
                border-radius: 4px;
                font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', 'Courier New', monospace;
                font-size: 11px;
                padding: 4px 6px;
            }
        """)
        v.addWidget(self.txt_console)

        return panel

    def _set_console_open(self, is_open: bool):
        """Show/hide the console drawer and keep the status-bar button in sync."""
        if not hasattr(self, "console_panel"):
            return
        self.console_panel.setVisible(bool(is_open))
        self._unread_logs = 0
        if is_open:
            self.btn_toggle_console.setText("▼ Hide Console")
            self.btn_toggle_console.setStyleSheet("""
                QPushButton#btnToggleConsole {
                    background-color: #334155;
                    color: #f8fafc;
                    border: 1px solid #64748b;
                    border-radius: 4px;
                    padding: 2px 10px;
                    font-size: 11px;
                    font-weight: 700;
                }
            """)
            sizes = self.main_vsplitter.sizes()
            if len(sizes) >= 2 and sizes[1] < 140:
                total = sum(sizes) or 900
                self.main_vsplitter.setSizes([max(total - 200, 200), 200])
        else:
            self.btn_toggle_console.setText("▲ Console")
            self.btn_toggle_console.setStyleSheet("""
                QPushButton#btnToggleConsole {
                    background-color: #1e293b;
                    color: #38bdf8;
                    border: 1px solid #334155;
                    border-radius: 4px;
                    padding: 2px 10px;
                    font-size: 11px;
                    font-weight: 700;
                }
                QPushButton#btnToggleConsole:hover {
                    background-color: #334155;
                    color: #f8fafc;
                    border-color: #0284c7;
                }
            """)

    def toggle_console_panel(self):
        """Toggle the console drawer; the choice is remembered with the settings."""
        if not hasattr(self, "console_panel"):
            return
        self._set_console_open(not self.console_panel.isVisible())
        self._schedule_save_settings()

    def _toggle_console_expand(self):
        if not hasattr(self, "main_vsplitter"):
            return
        sizes = self.main_vsplitter.sizes()
        if len(sizes) >= 2:
            total_h = sum(sizes) or 800
            current_h = sizes[1]
            new_h = 320 if current_h < 220 else 140
            self.main_vsplitter.setSizes([total_h - new_h, new_h])

    def _copy_console_logs(self):
        if hasattr(self, "txt_console"):
            text = self.txt_console.toPlainText()
            QApplication.clipboard().setText(text)
            self.status_bar.showMessage("Copied console logs to clipboard.", 3000)

    def _clear_console_logs(self):
        if hasattr(self, "txt_console"):
            self.txt_console.clear()
            self.lbl_console_status.setText("Ready")
            self.lbl_console_status.setStyleSheet("background-color: #1e293b; color: #94a3b8; border-radius: 3px; padding: 2px 6px; font-size: 10px; font-weight: 600;")

    def log_console(self, category: str, message: str, level: str = "info", step: Optional[int] = None, total: Optional[int] = None):
        """Append a formatted entry to the Activity & Segmentation Console and update the bottom bar."""
        from datetime import datetime
        now_str = datetime.now().strftime("%H:%M:%S")

        color_map = {
            "FF3D": "#10b981",      # emerald
            "STITCH": "#a855f7",    # purple
            "TILE": "#06b6d4",      # cyan
            "MEM": "#64748b",       # slate blue
            "MEASURE": "#facc15",   # yellow
            "QUERY": "#38bdf8",     # sky blue
            "STAND": "#06b6d4",     # cyan
            "AI": "#a855f7",        # purple
            "GPU": "#f59e0b",       # amber
            "EXPORT": "#10b981",    # emerald
            "OCTREE": "#0284c7",    # blue
            "RECON": "#f97316",     # orange (reconstruction)
            "DB": "#6366f1",        # indigo
            "INDEX": "#3b82f6",     # royal blue
            "COMPLETE": "#10b981",  # emerald
            "WARN": "#fbbf24",      # amber
            "ERROR": "#ef4444",     # red
            "SUCCESS": "#10b981",   # emerald
            "SYSTEM": "#94a3b8",    # slate
            "INFO": "#94a3b8"       # slate
        }
        badge_color = color_map.get(category.upper(), "#94a3b8")
        step_str = f"[{step}/{total}] " if (step and total) else ""
        line = f"[{now_str}] [{category.upper()}] {step_str}{message}"

        if hasattr(self, "txt_console"):
            self.txt_console.appendPlainText(line)
            if hasattr(self, "chk_autoscroll") and self.chk_autoscroll.isChecked():
                self.txt_console.verticalScrollBar().setValue(
                    self.txt_console.verticalScrollBar().maximum()
                )

        if hasattr(self, "lbl_console_status"):
            short_msg = message if len(message) <= 60 else f"{message[:57]}..."
            self.lbl_console_status.setText(f"{category.upper()}: {step_str}{short_msg}")
            self.lbl_console_status.setStyleSheet(f"""
                background-color: rgba(30, 41, 59, 0.9);
                color: {badge_color};
                border: 1px solid {badge_color};
                border-radius: 3px;
                padding: 2px 6px;
                font-size: 10px;
                font-weight: 600;
            """)

        # Update bottom status bar live step message
        if hasattr(self, "lbl_status_live_msg"):
            self.lbl_status_live_msg.setText(f"<b><span style='color:{badge_color}'>[{category.upper()}]</span></b> {step_str}{message}")
        elif hasattr(self, "status_bar"):
            self.status_bar.showMessage(f"[{category.upper()}] {step_str}{message}", 8000)

        # Notify unread count on toggle button if console panel is closed
        if hasattr(self, "console_panel") and not self.console_panel.isVisible():
            if hasattr(self, "btn_toggle_console"):
                self._unread_logs = getattr(self, "_unread_logs", 0) + 1
                self.btn_toggle_console.setText(f"▲ Console ({self._unread_logs})")
                self.btn_toggle_console.setStyleSheet("""
                    QPushButton#btnToggleConsole {
                        background-color: #0284c7;
                        color: white;
                        border: 1px solid #38bdf8;
                        border-radius: 4px;
                        padding: 2px 10px;
                        font-size: 11px;
                        font-weight: 700;
                    }
                    QPushButton#btnToggleConsole:hover {
                        background-color: #0369a1;
                    }
                """)

    def _on_segmentation_step(self, data: dict):
        step = data.get("step")
        total = data.get("total")
        cat = data.get("category", "AI")
        msg = data.get("msg", "")
        stage = data.get("stage", "")
        level = "error" if stage == "error" else ("success" if stage in ("inference_done", "complete", "export_done") else "info")
        self.log_console(cat, msg, level=level, step=step, total=total)

    def _on_console_log_event(self, data: dict):
        cat = data.get("category", "INFO")
        msg = data.get("msg", "")
        level = data.get("level", "info")
        self.log_console(cat, msg, level=level)

    # -------------------------------------------------------------------------
    # Background Indexing UI Notification & Status Indicator
    # -------------------------------------------------------------------------
    def _init_indexing_pill(self):
        """Create background indexing status badge in the status bar (only visible when indexing)."""
        self.indexing_pill = QFrame()
        self.indexing_pill.setObjectName("indexingPill")
        self.indexing_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        pill_layout = QHBoxLayout(self.indexing_pill)
        pill_layout.setContentsMargins(10, 2, 10, 2)
        pill_layout.setSpacing(6)

        self.lbl_indexing_icon = QLabel("⚡")
        self.lbl_indexing_icon.setStyleSheet("font-size: 13px; background: transparent;")

        self.lbl_indexing_text = QLabel("Spatial Index: Ready")
        self.lbl_indexing_text.setStyleSheet("font-size: 11px; font-weight: 600; background: transparent;")

        self.indexing_progress_bar = QProgressBar()
        self.indexing_progress_bar.setRange(0, 100)
        self.indexing_progress_bar.setValue(0)
        self.indexing_progress_bar.setFixedSize(70, 10)
        self.indexing_progress_bar.setTextVisible(False)
        self.indexing_progress_bar.setStyleSheet("""
            QProgressBar {
                background-color: #1e293b;
                border: 1px solid #334155;
                border-radius: 4px;
            }
            QProgressBar::chunk {
                background-color: #38bdf8;
                border-radius: 3px;
            }
        """)
        self.indexing_progress_bar.setVisible(False)

        pill_layout.addWidget(self.lbl_indexing_icon)
        pill_layout.addWidget(self.lbl_indexing_text)
        pill_layout.addWidget(self.indexing_progress_bar)

        self.indexing_pill.mousePressEvent = lambda e: self.show_indexing_details_dialog()
        self._set_indexing_pill_tooltip()
        self.status_bar.addPermanentWidget(self.indexing_pill)
        self._update_indexing_pill_style("idle", "Spatial Index: Ready")
        # Hidden by default - only shown when actively indexing!
        self.indexing_pill.setVisible(False)

    def _set_indexing_pill_tooltip(self, extra_info: str = ""):
        tip = (
            "<b>Automatic Background Indexing:</b><br>"
            "As soon as any LAS/LAZ file is opened or converted, spatial chunk bounding boxes "
            "and tree index sidecars are automatically built in a background thread without freezing the UI.<br><br>"
            "<b>Zero-Dependency Streaming Fallback:</b><br>"
            "Even on a brand-new file before the background index finishes, get_tree_points streams "
            "chunks directly using the target tree's spatial centroid. Neighbor queries always bring "
            "in surrounding trees immediately on any file."
        )
        if extra_info:
            tip += f"<br><br><b>Status:</b> {extra_info}"
        tip += "<br><br><i>(Click to inspect indexing engine details)</i>"
        self.indexing_pill.setToolTip(tip)

    def _update_indexing_pill_style(self, state: str, text: str, percent: int = 0):
        self.lbl_indexing_text.setText(text)
        if state == "indexing":
            self.lbl_indexing_icon.setText("⚡" if percent <= 50 else "🌲")
            self.indexing_pill.setStyleSheet("""
                QFrame#indexingPill {
                    background-color: rgba(2, 132, 199, 0.20);
                    border: 1px solid #0284c7;
                    border-radius: 6px;
                }
            """)
            self.lbl_indexing_text.setStyleSheet("color: #38bdf8; font-size: 11px; font-weight: 600; background: transparent;")
            self.indexing_progress_bar.setValue(percent)
            self.indexing_progress_bar.setVisible(True)
        elif state == "ready":
            self.lbl_indexing_icon.setText("✓")
            self.indexing_pill.setStyleSheet("""
                QFrame#indexingPill {
                    background-color: rgba(16, 185, 129, 0.18);
                    border: 1px solid #059669;
                    border-radius: 6px;
                }
            """)
            self.lbl_indexing_text.setStyleSheet("color: #34d399; font-size: 11px; font-weight: 600; background: transparent;")
            self.indexing_progress_bar.setVisible(False)
        elif state == "error":
            self.lbl_indexing_icon.setText("⚠")
            self.indexing_pill.setStyleSheet("""
                QFrame#indexingPill {
                    background-color: rgba(239, 68, 68, 0.18);
                    border: 1px solid #dc2626;
                    border-radius: 6px;
                }
            """)
            self.lbl_indexing_text.setStyleSheet("color: #f87171; font-size: 11px; font-weight: 600; background: transparent;")
            self.indexing_progress_bar.setVisible(False)
        else:  # idle
            self.lbl_indexing_icon.setText("⚡")
            self.indexing_pill.setStyleSheet("""
                QFrame#indexingPill {
                    background-color: #1e293b;
                    border: 1px solid #334155;
                    border-radius: 6px;
                }
            """)
            self.lbl_indexing_text.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: 600; background: transparent;")
            self.indexing_progress_bar.setVisible(False)

    def on_indexing_event(self, data: dict):
        """Handle background indexing lifecycle events dispatched from PointCloudManager."""
        if not hasattr(self, "indexing_pill"):
            return
        ev_type = data.get("type")
        stage = data.get("stage")
        msg = data.get("msg", "")

        # Forward status to Potree 3D WebGL HUD
        try:
            self._run_js(f"window.updateIndexingStatus({json.dumps(data)});")
        except Exception:
            pass

        if ev_type == "started":
            self.indexing_pill.setVisible(True)
            if data.get("reused"):
                # Second load of the same master: the scan is already running.
                # Do not start the pill animation or log a second "started" line.
                self._set_indexing_pill_tooltip(msg)
                return
            if stage == "chunks":
                self._update_indexing_pill_style("indexing", "⚡ Indexing Spatial Layout (0%)...", 0)
                self.log_console("INDEX", "Automatic Background Indexing started: scanning spatial chunks (streaming fallback active)...", level="info")
            elif stage == "trees":
                self._update_indexing_pill_style("indexing", "🌲 Indexing Tree Layout...", 0)
                self.log_console("INDEX", "Automatic Background Indexing: scanning tree boundaries...", level="info")
            self._set_indexing_pill_tooltip(msg)

        elif ev_type == "progress":
            self.indexing_pill.setVisible(True)
            pct = data.get("percent", 0)
            curr = data.get("current", 0)
            tot = data.get("total", 1)
            if stage == "chunks":
                self._update_indexing_pill_style("indexing", f"⚡ Chunks {curr}/{tot} ({pct}%)", pct)
            elif stage == "trees":
                trees_cnt = data.get("trees_found", 0)
                self._update_indexing_pill_style("indexing", f"🌲 Trees in Chunk {curr}/{tot} ({trees_cnt:,} trees)", pct)
            self._set_indexing_pill_tooltip(msg)

        elif ev_type in ("completed", "ready"):
            trees = data.get("trees", 0)
            chunks = data.get("chunks", 0)
            ready_text = (
                f"✓ Tree Spatial Index Ready ({trees:,} trees)"
                if trees > 0 else f"✓ Spatial Index Ready ({chunks} chunks)"
            )
            self._update_indexing_pill_style("ready", ready_text)
            self._set_indexing_pill_tooltip(msg)
            if ev_type == "completed":
                self.indexing_pill.setVisible(True)
                self.log_console("INDEX", f"✓ Background indexing complete — {trees:,} trees indexed for instant queries.", level="success")
                # Auto-hide the pill after 5 seconds so it does not permanently clutter the bottom bar!
                QTimer.singleShot(5000, self._hide_indexing_pill_if_idle)
            elif ev_type == "ready":
                # Precomputed sidecar was loaded at start, stay hidden unless indexing is happening
                self.indexing_pill.setVisible(False)

        elif ev_type == "error":
            self.indexing_pill.setVisible(True)
            err = data.get("error", "Unknown")
            self._update_indexing_pill_style("error", "⚠ Streaming Fallback Active")
            self._set_indexing_pill_tooltip(f"Indexing Warning: {err}\nStand queries continue using zero-dependency streaming fallback.")
            self.log_console("INDEX", f"Indexing Warning: {err} — streaming fallback active.", level="warn")

    def _hide_indexing_pill_if_idle(self):
        """Hide the indexing indicator badge when no indexing is in progress."""
        if not hasattr(self, "indexing_pill"):
            return
        status = self.manager.get_indexing_status() if hasattr(self, "manager") and self.manager else {}
        if not status.get("is_indexing", False):
            self.indexing_pill.setVisible(False)

    def show_indexing_details_dialog(self):
        """Show information dialog explaining Automatic Background Indexing and streaming fallback."""
        status = self.manager.get_indexing_status()
        active_las = self.manager.las_path or (self.current_las_path or "No file loaded")
        is_indexing = status.get("is_indexing", False)
        chunk_cnt = status.get("chunk_count", 0)
        tree_cnt = status.get("tree_count", 0)

        status_str = (
            "<span style='color:#38bdf8; font-weight:bold;'>Active (Building in Background)</span>"
            if is_indexing else
            "<span style='color:#34d399; font-weight:bold;'>Ready (Precomputed Sidecar Available)</span>"
            if (chunk_cnt > 0 or tree_cnt > 0) else
            "<span style='color:#94a3b8;'>Idle</span>"
        )

        body = (
            f"<h3>Automatic Background Indexing & Stand Acceleration</h3>"
            f"<p><b>Active Cloud:</b> {os.path.basename(active_las)}</p>"
            f"<p><b>Indexing Engine Status:</b> {status_str}</p>"
            f"<p><b>Indexed Spatial Chunks:</b> {chunk_cnt}</p>"
            f"<p><b>Indexed Individual Trees:</b> {tree_cnt:,}</p>"
            f"<hr>"
            f"<p><b>Engine Architecture:</b></p>"
            f"<ul>"
            f"<li><b>Automatic Background Indexing:</b> As soon as any LAS/LAZ file is opened or converted, "
            f"<code>_build_chunk_index_in_background</code> automatically builds spatial chunk and tree index "
            f"sidecars in a background thread without freezing the UI.</li>"
            f"<li><b>Zero-Dependency Streaming Fallback:</b> Even on a brand-new file before the background "
            f"index finishes, <code>get_tree_points</code> streams the chunks directly using the target tree's "
            f"spatial centroid (t_cx, t_cy). Neighbor queries will always bring in the surrounding trees immediately "
            f"on any file.</li>"
            f"</ul>"
        )
        QMessageBox.information(self, "Indexing Engine Architecture & Status", body)

    # -------------------------------------------------------------------------
    # Application Menu Bar (Fallback)
    # -------------------------------------------------------------------------
    def init_menu_bar(self):
        menubar = self.menuBar()

        # 1. File Menu
        menu_file = menubar.addMenu("&File")

        act_open_potree = QAction("Open Potree Converted Dataset...", self)
        act_open_potree.setShortcut("Ctrl+O")
        act_open_potree.triggered.connect(self.open_potree_file)
        menu_file.addAction(act_open_potree)

        act_open_las = QAction("Open LAS / LAZ Point Cloud...", self)
        act_open_las.setShortcut("Ctrl+Shift+O")
        act_open_las.triggered.connect(self.open_las_file)
        menu_file.addAction(act_open_las)

        act_convert_las = QAction("Convert LAS / LAZ to Potree...", self)
        act_convert_las.setShortcut("Ctrl+Alt+C")
        act_convert_las.triggered.connect(self.convert_las_action)
        menu_file.addAction(act_convert_las)

        act_open_folder = QAction("Open Point Cloud Folder...", self)
        act_open_folder.triggered.connect(self.open_folder_dialog)
        menu_file.addAction(act_open_folder)

        menu_file.addSeparator()

        act_commit = QAction("Commit & Save to LAS/LAZ...", self)
        act_commit.setShortcut("Ctrl+Shift+S")
        act_commit.triggered.connect(self.commit_staged_edits_action)
        menu_file.addAction(act_commit)

        act_save = QAction("Save Modified LAS (In-Memory)...", self)
        act_save.setShortcut("Ctrl+S")
        act_save.triggered.connect(self.save_modified_las)
        menu_file.addAction(act_save)

        menu_file.addSeparator()

        act_exit = QAction("Exit", self)
        act_exit.setShortcut("Ctrl+Q")
        act_exit.triggered.connect(self.close)
        menu_file.addAction(act_exit)

        # 2. Edit Menu
        menu_edit = menubar.addMenu("&Edit")

        act_history = QAction("Edit History & Undo / Revert...", self)
        act_history.setShortcut("Ctrl+H")
        act_history.triggered.connect(self.open_edit_history_dialog)
        menu_edit.addAction(act_history)

        menu_edit.addSeparator()

        act_clear_staged = QAction("Clear All Staged Edits", self)
        act_clear_staged.triggered.connect(self.clear_all_staged_edits)
        menu_edit.addAction(act_clear_staged)

        # 3. Crown Menu
        menu_crown = menubar.addMenu("&Crown")

        act_crown_extract = QAction("Crown Extraction", self)
        act_crown_extract.triggered.connect(self.run_crown_extraction_action)
        menu_crown.addAction(act_crown_extract)

        act_crown_clear = QAction("Clear Crown Polygons", self)
        act_crown_clear.triggered.connect(lambda: self.clear_crown_polygons_action(silent=False))
        menu_crown.addAction(act_crown_clear)

        act_crown_export = QAction("Export Crown Polygons...", self)
        act_crown_export.triggered.connect(self.export_crown_polygons_action)
        menu_crown.addAction(act_crown_export)

    # -------------------------------------------------------------------------
    # Sidebar Construction
    # -------------------------------------------------------------------------
    def create_sidebar(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.sidebar_tabs = QTabWidget()
        self.sidebar_tabs.setObjectName("sidebarTabs")

        tab_layers = self.create_layer_manager_tab()
        tab_edit = self.create_delineation_tab()
        tab_dataset = self.create_dataset_tab()

        self.sidebar_tabs.addTab(tab_layers, "Layers")
        self.sidebar_tabs.addTab(tab_edit, "Forestry")
        self.sidebar_tabs.addTab(tab_dataset, "Dataset")
        self.sidebar_tabs.currentChanged.connect(self._on_sidebar_tab_changed)

        layout.addWidget(self.sidebar_tabs)
        return container

    def _set_stand_filter_buttons_enabled(self, enabled: bool):
        """Enable/disable the ribbon Stand Filter buttons (not just show/hide them)."""
        for name in ("btn_tree_filter_mode", "btn_top_filter", "btn_top_reset"):
            btn = getattr(self, name, None)
            if btn is not None:
                btn.setEnabled(enabled)

    def _disable_tree_filter_mode(self):
        if hasattr(self, "btn_tree_filter_mode") and self.btn_tree_filter_mode.isChecked():
            self.btn_tree_filter_mode.blockSignals(True)
            self.btn_tree_filter_mode.setChecked(False)
            self.btn_tree_filter_mode.setText("Filter Mode")
            self.btn_tree_filter_mode.blockSignals(False)
        self._run_js("if (window.setTreeFilterMode) window.setTreeFilterMode(false);")

    def start_auto_review(self):
        """Begin walking the cloud's trees in ID order, one every N seconds."""
        if not self.manager.las_path and self.manager.las_data is None:
            self.status_bar.showMessage("Open a LAS/LAZ cloud before starting auto review.")
            return
        ids = self.manager.get_tree_ids() if hasattr(self.manager, "get_tree_ids") else []
        if not ids:
            has_itc = bool((self.manager.header_info or {}).get("has_itc", False))
            if not has_itc:
                self.status_bar.showMessage(
                    "Auto review requires an ITC segmented cloud (none found).", 6000)
            else:
                self.status_bar.showMessage(
                    "Tree index not ready yet — it builds in the background just after opening a cloud.", 6000)
            return
        self._auto_active = True
        self._auto_total = len(ids)
        # Always start at the first tree so a run covers the whole tract.
        self.spin_tree_view.setValue(ids[0])
        # single_tree: show exactly this tree, not its neighbours. The walk covers
        # every tree in the cloud, so each step must be one tree's own points.
        self.view_tree_action(single_tree=True)
        self._auto_visited = 1
        self.btn_auto_start.setEnabled(False)
        self.btn_auto_stop.setEnabled(True)
        self._update_auto_status()
        self._auto_timer.start(int(self.spin_auto_delay.value() * 1000))

    def stop_auto_review(self):
        """Cancel an auto-review run (leaves the current tree on screen)."""
        if not self._auto_active:
            return
        self._auto_active = False
        self._auto_timer.stop()
        self.btn_auto_start.setEnabled(True)
        self.btn_auto_stop.setEnabled(False)
        self.lbl_auto_status.setText(
            f"Stopped after {self._auto_visited} of {self._auto_total} trees. "
            f"Showing Tree #{self.spin_tree_view.value()}.")
        self.status_bar.showMessage("Auto review stopped.", 3000)

    def _auto_step(self):
        """Advance one tree, or finish once every ID has been shown."""
        if not self._auto_active:
            return
        current = int(self.spin_tree_view.value())
        nxt = self._next_tree_id(current)
        # _next_tree_id wraps to the first ID, so a wrap means the walk is done.
        if nxt is None or nxt <= current or self._auto_visited >= self._auto_total:
            self._auto_active = False
            self.btn_auto_start.setEnabled(True)
            self.btn_auto_stop.setEnabled(False)
            self.lbl_auto_status.setText(
                f"Finished — reviewed all {self._auto_total} trees. Last shown: Tree #{current}.")
            self.status_bar.showMessage(f"Auto review finished ({self._auto_total} trees).", 5000)
            return
        self.spin_tree_view.setValue(nxt)
        self.view_tree_action(single_tree=True)
        self._auto_visited += 1
        self._update_auto_status()
        self._auto_timer.start(int(self.spin_auto_delay.value() * 1000))

    def _update_auto_status(self):
        self.lbl_auto_status.setText(
            f"Auto review: tree {self._auto_visited} of {self._auto_total} "
            f"(#{self.spin_tree_view.value()}), single tree, every "
            f"{self.spin_auto_delay.value():.1f}s.")

    def _on_auto_delay_changed(self, value: float):
        # Apply a delay change to a run in progress without restarting it.
        if self._auto_active and self._auto_timer.isActive():
            self._auto_timer.start(int(value * 1000))
            self._update_auto_status()

    def _on_sidebar_tab_changed(self, index: int):
        # Ribbon "Filter" and "AI" menus are only visible while the Forestry tab is open
        is_forestry = (index == 1)
        if hasattr(self, "btn_tab_filter"):
            self.btn_tab_filter.setVisible(is_forestry)
        if hasattr(self, "btn_tab_ai"):
            self.btn_tab_ai.setVisible(is_forestry)
        # The right-hand Filter / Auto Review panel is only shown on the Forestry tab.
        if hasattr(self, "review_panel"):
            self.review_panel.setVisible(is_forestry)
        # Keep the ribbon page in sync if currently on Filter or AI tab and leaving Forestry
        if not is_forestry and self.ribbon_stack.currentIndex() in (4, 5):
            self.ribbon_stack.setCurrentIndex(2)  # Layers page
            self.btn_tab_layers.setChecked(True)

        if index == 0:  # Returned to Layers tab
            # Restore the full point cloud context on the main layer and hide individual tree overlay
            self._run_js("if (window.showMainCloudContext) window.showMainCloudContext();")
            self._disable_tree_filter_mode()
        elif index == 1:  # Switched to Forestry tab
            # Re-show the individual tree overlay and hide the main cloud context & inspect highlights
            self._run_js("if (window.showTreeOverlayContext) window.showTreeOverlayContext(); else { if (document.getElementById('inspectCard')) document.getElementById('inspectCard').style.display = 'none'; }")
        else:
            self._disable_tree_filter_mode()

    def _layer_size_slider_row(self) -> QHBoxLayout:
        """Slider + live value badge for the Point Size quick-styling row."""
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.slider_layer_size, 1)
        row.addWidget(self.lbl_layer_size_val, 0, Qt.AlignmentFlag.AlignVCenter)
        return row

    def create_layer_manager_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        v_main = QVBoxLayout(content)
        v_main.setSpacing(28)
        v_main.setContentsMargins(10, 10, 10, 10)

        # 1. Global Toolbar Header
        h_header = QHBoxLayout()
        lbl_title = QLabel("Layer Manager")
        lbl_title.setStyleSheet("font-size: 13px; font-weight: bold; color: #f8fafc;")
        h_header.addWidget(lbl_title)
        h_header.addStretch()

        btn_show_all = QPushButton("Show All")
        btn_show_all.setObjectName("btnSecondary")
        btn_show_all.setStyleSheet("padding: 3px 8px; font-size: 11px;")
        btn_show_all.clicked.connect(self.show_all_layers)
        h_header.addWidget(btn_show_all)

        btn_hide_all = QPushButton("Hide All")
        btn_hide_all.setObjectName("btnSecondary")
        btn_hide_all.setStyleSheet("padding: 3px 8px; font-size: 11px;")
        btn_hide_all.clicked.connect(self.hide_all_layers)
        h_header.addWidget(btn_hide_all)
        v_main.addLayout(h_header)

        # 2. Point Cloud Layer Card
        grp_pc = QGroupBox("POINT CLOUD LAYER")
        v_pc = QVBoxLayout(grp_pc)
        v_pc.setSpacing(8)

        # Header row: master visibility toggle
        h_pc_title = QHBoxLayout()
        self.chk_layer_pc = QCheckBox("Visible")
        self.chk_layer_pc.setChecked(True)
        self.chk_layer_pc.setStyleSheet("font-weight: 600; color: #e2e8f0; font-size: 12px;")
        self.chk_layer_pc.toggled.connect(self.toggle_pointcloud_layer)
        h_pc_title.addWidget(self.chk_layer_pc)
        h_pc_title.addStretch()
        v_pc.addLayout(h_pc_title)

        # Active cloud identity: name (prominent) + point count (monospace badge line)
        self.lbl_layer_cloud_name = QLabel("No point cloud loaded")
        self.lbl_layer_cloud_name.setStyleSheet(
            "color: #f1f5f9; font-size: 12px; font-weight: 600; padding: 2px 4px;")
        self.lbl_layer_cloud_name.setWordWrap(True)
        v_pc.addWidget(self.lbl_layer_cloud_name)

        self.lbl_layer_cloud_pts = QLabel("- points")
        self.lbl_layer_cloud_pts.setStyleSheet(
            "color: #38bdf8; font-size: 11px; font-family: monospace; padding: 0 4px 2px 4px;")
        v_pc.addWidget(self.lbl_layer_cloud_pts)

        # Layer list.  The clouds themselves are the layers (potree's scene list is the
        # manager), so every loaded cloud gets a row: the checkbox is pc.visible, and the
        # selected row is the layer the colour, size and edit controls drive.
        self.layer_list = QListWidget()
        self.layer_list.setMaximumHeight(120)
        self.layer_list.setStyleSheet("""
            QListWidget {
                background-color: #0f172a;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 3px;
                outline: none;
            }
            QListWidget::item {
                padding: 5px 7px;
                margin: 1px 1px;
                border-radius: 5px;
                color: #cbd5e1;
                font-size: 12px;
            }
            QListWidget::item:hover {
                background-color: #1e293b;
            }
            QListWidget::item:selected {
                background-color: #1d4ed8;
                color: #ffffff;
            }
        """)
        self.layer_list.itemSelectionChanged.connect(self._on_layer_row_selected)
        self.layer_list.itemChanged.connect(self._on_layer_row_checked)
        v_pc.addWidget(self.layer_list)

        h_layer_buttons = QHBoxLayout()
        h_layer_buttons.setSpacing(6)
        btn_remove_layer = QPushButton("Remove Layer")
        btn_remove_layer.setObjectName("btnSecondary")
        btn_remove_layer.setStyleSheet("padding: 4px 10px; font-size: 11px;")
        btn_remove_layer.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_remove_layer.clicked.connect(self._on_layer_remove_clicked)
        btn_refresh_layers = QPushButton("Refresh")
        btn_refresh_layers.setObjectName("btnSecondary")
        btn_refresh_layers.setStyleSheet("padding: 4px 10px; font-size: 11px;")
        btn_refresh_layers.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_refresh_layers.clicked.connect(lambda: self.refresh_layers(0))
        h_layer_buttons.addWidget(btn_remove_layer)
        h_layer_buttons.addWidget(btn_refresh_layers)
        h_layer_buttons.addStretch()
        v_pc.addLayout(h_layer_buttons)

        # Divider into the per-layer styling controls
        h_quick = QHBoxLayout()
        h_quick.setSpacing(8)
        lbl_quick = QLabel("QUICK STYLING")
        lbl_quick.setStyleSheet("color: #64748b; font-size: 9px; font-weight: 700; letter-spacing: 1px;")
        line_quick = QFrame()
        line_quick.setFrameShape(QFrame.Shape.HLine)
        line_quick.setStyleSheet("color: #1e293b; background-color: #1e293b; max-height: 1px; border: none;")
        h_quick.addWidget(lbl_quick)
        h_quick.addWidget(line_quick, 1)
        v_pc.addSpacing(2)
        v_pc.addLayout(h_quick)

        # Guards the row rebuild: re-adding rows fires selection and check signals, and
        # those must not bounce back into the viewer as user edits.
        self._layer_sync_guard = False

        # Quick Controls inside Point Cloud card
        g_quick = QGridLayout()
        g_quick.setHorizontalSpacing(10)
        g_quick.setVerticalSpacing(6)
        g_quick.setColumnMinimumWidth(0, 72)
        g_quick.setColumnStretch(1, 1)

        lbl_c = QLabel("Color:")
        lbl_c.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.combo_layer_color = QComboBox()
        self.combo_layer_color.setCursor(Qt.CursorShape.PointingHandCursor)
        self.combo_layer_color.setStyleSheet("font-size: 11px; padding: 3px 6px;")
        self.combo_layer_color.addItem("RGBA (True Color)", "rgba")
        self.combo_layer_color.addItem("ASPRS Classification", "classification")
        self.combo_layer_color.addItem("Intensity", "intensity")
        self.combo_layer_color.addItem("Elevation", "elevation")
        self.combo_layer_color.currentIndexChanged.connect(self._on_layer_color_changed)
        g_quick.addWidget(lbl_c, 0, 0)
        g_quick.addWidget(self.combo_layer_color, 0, 1)

        lbl_s = QLabel("Point Size:")
        lbl_s.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.slider_layer_size = QSlider(Qt.Orientation.Horizontal)
        self.slider_layer_size.setRange(1, 40)
        self.slider_layer_size.setValue(10)
        self.slider_layer_size.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_layer_size_val = QLabel("1.00")
        self.lbl_layer_size_val.setStyleSheet(
            "color: #38bdf8; font-size: 11px; font-family: monospace;"
            "background-color: #0f172a; border: 1px solid #334155;"
            "border-radius: 4px; padding: 1px 5px; min-width: 30px;")
        self.lbl_layer_size_val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.slider_layer_size.valueChanged.connect(self._on_layer_size_slider_changed)
        g_quick.addWidget(lbl_s, 1, 0)
        g_quick.addLayout(self._layer_size_slider_row(), 1, 1)
        v_pc.addLayout(g_quick)

        v_main.addWidget(grp_pc)

        v_main.addStretch()
        scroll.setWidget(content)
        return scroll

    def create_delineation_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(28)
        layout.setContentsMargins(12, 12, 12, 12)

        # 1. Full-Density Tree View — queries every point of one ITC id from the
        # LAS master. Opening it isolates the tree and hides the octree context;
        # returning to Layers restores the full point cloud context.
        grp_tree = QGroupBox("VIEW TREE (FULL DENSITY)")
        v_tree = QVBoxLayout(grp_tree)
        v_tree.setSpacing(8)

        self.lbl_tree_view_status = QLabel("Ctrl+Click a tree point or enter Tree ID to view in full density.")
        self.lbl_tree_view_status.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.lbl_tree_view_status.setWordWrap(True)
        v_tree.addWidget(self.lbl_tree_view_status)

        h_tree = QHBoxLayout()
        lbl_tvid = QLabel("Tree ID:")
        lbl_tvid.setStyleSheet("color: #94a3b8; font-size: 11px;")
        h_tree.addWidget(lbl_tvid)
        self.spin_tree_view = QSpinBox()
        self.spin_tree_view.setRange(1, 999999)
        self.spin_tree_view.setValue(self.spin_ai_tree.value() if hasattr(self, "spin_ai_tree") else 1)
        self.spin_tree_view.setStyleSheet("font-size: 11px; padding: 3px 6px;")
        self.spin_tree_view.setCursor(Qt.CursorShape.PointingHandCursor)
        self.spin_tree_view.valueChanged.connect(self._on_tree_spin_changed)
        h_tree.addWidget(self.spin_tree_view)
        h_tree.addStretch()
        v_tree.addLayout(h_tree)

        # Tree-specific Color By Option
        h_tree_color = QHBoxLayout()
        lbl_tree_color = QLabel("Color by:")
        lbl_tree_color.setStyleSheet("color: #94a3b8; font-size: 11px;")
        h_tree_color.addWidget(lbl_tree_color)
        self.combo_tree_color = QComboBox()
        self.combo_tree_color.setStyleSheet("font-size: 11px; padding: 3px 6px;")
        self.combo_tree_color.setCursor(Qt.CursorShape.PointingHandCursor)
        self.combo_tree_color.addItem("Match Main Layer (Auto)", "auto")
        self.combo_tree_color.addItem("RGB / True Color", "rgba")
        self.combo_tree_color.addItem("ASPRS Classification", "classification")
        self.combo_tree_color.addItem("Elevation Gradient", "elevation")
        self.combo_tree_color.addItem("Intensity", "intensity")
        self.combo_tree_color.addItem("Tree / ITC (Segmented Stand)", "itc")
        self.combo_tree_color.addItem("Natural Foliage Green", "green")
        self.combo_tree_color.addItem("Viridis Heatmap", "viridis")
        self.combo_tree_color.currentIndexChanged.connect(self._on_tree_color_changed)
        h_tree_color.addWidget(self.combo_tree_color)
        v_tree.addLayout(h_tree_color)

        # Tree-specific Point Size Option
        h_tree_size = QHBoxLayout()
        lbl_tsize = QLabel("Point Size:")
        lbl_tsize.setStyleSheet("color: #94a3b8; font-size: 11px;")
        h_tree_size.addWidget(lbl_tsize)
        self.slider_tree_size = QSlider(Qt.Orientation.Horizontal)
        self.slider_tree_size.setRange(1, 40)
        self.slider_tree_size.setValue(10)
        self.slider_tree_size.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_tree_size_val = QLabel("1.00")
        self.lbl_tree_size_val.setStyleSheet(
            "color: #38bdf8; font-size: 11px; font-family: monospace;"
            "background-color: #0f172a; border: 1px solid #334155;"
            "border-radius: 4px; padding: 1px 5px; min-width: 30px;")
        self.lbl_tree_size_val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.slider_tree_size.valueChanged.connect(self._on_tree_size_changed)
        h_tree_size.addWidget(self.slider_tree_size)
        h_tree_size.addWidget(self.lbl_tree_size_val)
        v_tree.addLayout(h_tree_size)

        # Tree Neighbor Options
        h_neighbors = QHBoxLayout()
        self.chk_tree_neighbors = QCheckBox("Include Neighbors")
        self.chk_tree_neighbors.setStyleSheet("color: #e2e8f0; font-size: 11px; font-weight: 600;")
        self.chk_tree_neighbors.setCursor(Qt.CursorShape.PointingHandCursor)
        if hasattr(self, "chk_ai_neighbors"):
            self.chk_tree_neighbors.setChecked(self.chk_ai_neighbors.isChecked())
        self.chk_tree_neighbors.toggled.connect(self._on_tree_neighbors_toggled)
        h_neighbors.addWidget(self.chk_tree_neighbors)

        lbl_radius = QLabel("Radius:")
        lbl_radius.setStyleSheet("color: #94a3b8; font-size: 11px;")
        h_neighbors.addWidget(lbl_radius)

        self.spin_tree_radius = QDoubleSpinBox()
        self.spin_tree_radius.setRange(2.0, 100.0)
        self.spin_tree_radius.setValue(self.spin_ai_radius.value() if hasattr(self, "spin_ai_radius") else 5.0)
        self.spin_tree_radius.setSingleStep(5.0)
        self.spin_tree_radius.setSuffix(" m")
        self.spin_tree_radius.setStyleSheet("font-size: 11px; padding: 2px 4px; max-width: 65px;")
        self.spin_tree_radius.setEnabled(self.chk_tree_neighbors.isChecked())
        self.spin_tree_radius.valueChanged.connect(self._on_tree_radius_changed)
        h_neighbors.addWidget(self.spin_tree_radius)
        h_neighbors.addStretch()
        v_tree.addLayout(h_neighbors)

        h_full_neighbors = QHBoxLayout()
        self.chk_full_neighbors = QCheckBox("Full Neighbors")
        self.chk_full_neighbors.setToolTip("Bring in the complete uncropped point cloud for all neighbor trees that touch the stand radius (prevents tree crowns from being cut at the boundary).")
        self.chk_full_neighbors.setStyleSheet("color: #38bdf8; font-size: 11px; font-weight: 600;")
        self.chk_full_neighbors.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chk_full_neighbors.setEnabled(self.chk_tree_neighbors.isChecked())
        self.chk_full_neighbors.toggled.connect(self._on_full_neighbors_toggled)
        h_full_neighbors.addWidget(self.chk_full_neighbors)
        h_full_neighbors.addStretch()
        v_tree.addLayout(h_full_neighbors)

        h_nmode = QHBoxLayout()
        lbl_nmode = QLabel("Stand Mode:")
        lbl_nmode.setStyleSheet("color: #94a3b8; font-size: 11px;")
        h_nmode.addWidget(lbl_nmode)

        self.combo_neighbor_mode = QComboBox()
        self.combo_neighbor_mode.setStyleSheet("font-size: 11px; padding: 3px 6px;")
        # First entry is the default stand mode: the whole stand cylinder under
        # Include Neighbors (canopy + ground) gives ForestFormer3D full context.
        self.combo_neighbor_mode.addItem("All Stand Points (Canopy + Ground) (Recommended)", "all")
        self.combo_neighbor_mode.addItem("Neighbor Trees & Canopy", "canopy")
        self.combo_neighbor_mode.addItem("Segmented Trees Only (ITC > 0)", "trees_only")
        self.combo_neighbor_mode.setEnabled(False)
        h_nmode.addWidget(self.combo_neighbor_mode)
        v_tree.addLayout(h_nmode)

        # Ground under the tree: ASPRS class 2 points within a radius of the tree
        h_ground = QHBoxLayout()
        self.chk_tree_ground = QCheckBox("Show Ground")
        # On by default so the ground plane comes with the stand; ForestFormer3D
        # separates ground from trunks more reliably when it is present.
        self.chk_tree_ground.setChecked(True)
        self.chk_tree_ground.setStyleSheet("color: #e2e8f0; font-size: 11px; font-weight: 600;")
        self.chk_tree_ground.setCursor(Qt.CursorShape.PointingHandCursor)
        h_ground.addWidget(self.chk_tree_ground)

        lbl_grad = QLabel("Radius:")
        lbl_grad.setStyleSheet("color: #94a3b8; font-size: 11px;")
        h_ground.addWidget(lbl_grad)

        self.spin_tree_ground = QDoubleSpinBox()
        self.spin_tree_ground.setRange(2.0, 100.0)
        self.spin_tree_ground.setValue(10.0)
        self.spin_tree_ground.setSingleStep(5.0)
        self.spin_tree_ground.setSuffix(" m")
        self.spin_tree_ground.setStyleSheet("font-size: 11px; padding: 2px 4px; max-width: 65px;")
        self.spin_tree_ground.setEnabled(True)  # matches the checked default
        h_ground.addWidget(self.spin_tree_ground)
        h_ground.addStretch()
        v_tree.addLayout(h_ground)
        self.chk_tree_ground.toggled.connect(
            lambda on: (self.spin_tree_ground.setEnabled(on), self.view_tree_action()))
        self.spin_tree_ground.editingFinished.connect(self.view_tree_action)

        # Bounding box (visible by default, with tree height label) & 3D Measure tool
        h_tools = QHBoxLayout()
        self.chk_tree_bbox = QCheckBox("Bounding Box")
        self.chk_tree_bbox.setChecked(True)
        self.chk_tree_bbox.setStyleSheet("color: #e2e8f0; font-size: 11px; font-weight: 600;")
        self.chk_tree_bbox.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chk_tree_bbox.toggled.connect(
            lambda on: self._run_js(f"if (window.setTreeBBox) window.setTreeBBox({'true' if on else 'false'});"))
        h_tools.addWidget(self.chk_tree_bbox)

        self.btn_forestry_measure = QPushButton("📏 Measure")
        self.btn_forestry_measure.setToolTip("Measure 3D distance between points (Ctrl+Click 2 points to measure)")
        self.btn_forestry_measure.setCheckable(True)
        self.btn_forestry_measure.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_forestry_measure.setStyleSheet("""
            QPushButton {
                background: #334155;
                color: #e2e8f0;
                font-size: 11px;
                font-weight: 600;
                padding: 3px 8px;
                border-radius: 4px;
                border: 1px solid #475569;
            }
            QPushButton:hover {
                background: #475569;
            }
            QPushButton:checked {
                background: #0284c7;
                color: #ffffff;
                border: 1px solid #38bdf8;
            }
        """)
        self.btn_forestry_measure.clicked.connect(lambda checked=False: self.activate_web_tool("measure"))
        self._tool_buttons["forestry_measure"] = self.btn_forestry_measure
        h_tools.addWidget(self.btn_forestry_measure)

        h_tools.addStretch()
        v_tree.addLayout(h_tools)

        self.btn_view_all_points = QPushButton("View Entire Cloud (All Points)")
        self.btn_view_all_points.setObjectName("btnPrimary")
        self.btn_view_all_points.setStyleSheet("padding: 5px 10px; font-size: 11px; font-weight: 600;")
        self.btn_view_all_points.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_view_all_points.setToolTip(
            "Stream and render all points of the current cloud directly into the 3D viewport\n"
            "(works on any LAS/LAZ file, with or without ITC tree segmentation)"
        )
        self.btn_view_all_points.clicked.connect(self.view_all_points_action)
        v_tree.addWidget(self.btn_view_all_points)

        btn_view_tree = QPushButton("View Tree (All Points)")
        btn_view_tree.setObjectName("btnSuccess")
        btn_view_tree.setStyleSheet("padding: 5px 10px; font-size: 11px; font-weight: 600;")
        btn_view_tree.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_view_tree.clicked.connect(self.view_tree_action)
        self.btn_view_tree = btn_view_tree
        v_tree.addWidget(btn_view_tree)

        # Step through the tract one tree at a time: advance the Tree ID to the next
        # ID present in the cloud and render it, so a stand can be reviewed without
        # typing IDs or picking each crown in 3D.
        self.btn_next_tree = QPushButton("Next Tree")
        self.btn_next_tree.setObjectName("btnSecondary")
        self.btn_next_tree.setStyleSheet("padding: 5px 10px; font-size: 11px; font-weight: 600;")
        self.btn_next_tree.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_next_tree.setToolTip(
            "Advance the Tree ID to the next tree in the cloud and view it\n"
            "(skips IDs that do not exist; wraps to the first tree at the end)")
        self.btn_next_tree.clicked.connect(self.next_tree_action)
        v_tree.addWidget(self.btn_next_tree)

        # Export the currently displayed full-density tree/stand back to LAS/LAZ
        # (extracted straight from the master file, honoring the stand filter)
        self.btn_extract_tree = QPushButton("Extract View as COPC / LAS / LAZ...")
        self.btn_extract_tree.setObjectName("btnSecondary")
        self.btn_extract_tree.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        self.btn_extract_tree.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_extract_tree.setEnabled(False)
        self.btn_extract_tree.clicked.connect(self.extract_tree_view_action)
        v_tree.addWidget(self.btn_extract_tree)

        btn_close_tree = QPushButton("Close Tree View")
        btn_close_tree.setObjectName("btnSecondary")
        btn_close_tree.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        btn_close_tree.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_close_tree.clicked.connect(self.close_tree_view_action)
        v_tree.addWidget(btn_close_tree)

        v_tree.addSpacing(14)


        layout.addWidget(grp_tree)

        # 1. Active Selection Group
        grp_edit = QGroupBox("ACTIVE DELINEATION / SELECTION")
        v_edit = QVBoxLayout(grp_edit)
        v_edit.setSpacing(8)

        self.lbl_sel_count = QLabel("Selection: None")
        self.lbl_sel_count.setStyleSheet("font-weight: 600; color: #60a5fa; font-size: 12px;")
        v_edit.addWidget(self.lbl_sel_count)

        self.lbl_sel_classes = QLabel("Classes: -")
        self.lbl_sel_classes.setStyleSheet("color: #94a3b8; font-size: 11px;")
        v_edit.addWidget(self.lbl_sel_classes)

        self.lbl_sel_itc = QLabel("ITC IDs: -")
        self.lbl_sel_itc.setStyleSheet("color: #94a3b8; font-size: 11px;")
        v_edit.addWidget(self.lbl_sel_itc)

        # Action: Assign Tree ID (ITC)
        h_itc = QHBoxLayout()
        lbl_itc = QLabel("Tree ID:")
        lbl_itc.setStyleSheet("color: #94a3b8; font-size: 11px;")
        h_itc.addWidget(lbl_itc)
        self.spin_itc = QSpinBox()
        self.spin_itc.setRange(1, 999999)
        self.spin_itc.setValue(1)
        self.spin_itc.setStyleSheet("font-size: 11px; padding: 3px 6px;")
        self.spin_itc.setCursor(Qt.CursorShape.PointingHandCursor)
        h_itc.addWidget(self.spin_itc)
        h_itc.addStretch()
        v_edit.addLayout(h_itc)

        btn_assign_itc = QPushButton("Stage Tree ID to Polygon")
        btn_assign_itc.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        btn_assign_itc.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_assign_itc.clicked.connect(self.apply_assign_itc)
        v_edit.addWidget(btn_assign_itc)

        # Action: Mark as Noise
        btn_noise = QPushButton("Stage Selection as Noise (Class 7)")
        btn_noise.setObjectName("btnDanger")
        btn_noise.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        btn_noise.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_noise.clicked.connect(self.apply_mark_noise)
        v_edit.addWidget(btn_noise)

        # Action: Set Classification
        h_cls = QHBoxLayout()
        lbl_cls = QLabel("ASPRS Class:")
        lbl_cls.setStyleSheet("color: #94a3b8; font-size: 11px;")
        h_cls.addWidget(lbl_cls)
        self.combo_class = QComboBox()
        self.combo_class.setStyleSheet("font-size: 11px; padding: 3px 6px;")
        self.combo_class.setCursor(Qt.CursorShape.PointingHandCursor)
        self.combo_class.addItem("0: Unclassified", 0)
        self.combo_class.addItem("1: Unassigned", 1)
        self.combo_class.addItem("2: Ground", 2)
        self.combo_class.addItem("3: Low Vegetation", 3)
        self.combo_class.addItem("4: Medium Vegetation", 4)
        self.combo_class.addItem("5: High Vegetation", 5)
        self.combo_class.addItem("7: Noise", 7)
        h_cls.addWidget(self.combo_class)
        h_cls.addStretch()
        v_edit.addLayout(h_cls)

        btn_set_class = QPushButton("Stage Classification")
        btn_set_class.setObjectName("btnSecondary")
        btn_set_class.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        btn_set_class.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_set_class.clicked.connect(self.apply_set_classification)
        v_edit.addWidget(btn_set_class)

        btn_clear = QPushButton("Clear Current Delineation")
        btn_clear.setObjectName("btnSecondary")
        btn_clear.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_clear.clicked.connect(self.clear_selection)
        v_edit.addWidget(btn_clear)

        layout.addWidget(grp_edit)

        # 2. Optimistic Visual Staging & Deferred Commit Group
        grp_staged = QGroupBox("STAGED EDITS (PENDING COMMIT)")
        v_staged = QVBoxLayout(grp_staged)
        v_staged.setSpacing(8)

        self.lbl_staged_count = QLabel("Staged Edits: 0 (Ready to Commit)")
        self.lbl_staged_count.setStyleSheet("font-weight: 600; color: #10b981;")
        v_staged.addWidget(self.lbl_staged_count)

        self.table_staged = QTableWidget()
        self.table_staged.setColumnCount(4)
        self.table_staged.setHorizontalHeaderLabels(["Label", "Action", "Type", ""])
        self.table_staged.horizontalHeader().setStretchLastSection(False)
        self.table_staged.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table_staged.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table_staged.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table_staged.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.table_staged.setColumnWidth(3, 40)
        self.table_staged.setMaximumHeight(220)
        self.table_staged.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_staged.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        v_staged.addWidget(self.table_staged)

        # Commit and Save to LAS/LAZ Button
        btn_commit = QPushButton("Commit & Save to LAS/LAZ...")
        btn_commit.setObjectName("btnSuccess")
        btn_commit.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        btn_commit.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_commit.clicked.connect(self.commit_staged_edits_action)
        v_staged.addWidget(btn_commit)

        btn_clear_staged = QPushButton("Clear All Staged Edits")
        btn_clear_staged.setObjectName("btnDanger")
        btn_clear_staged.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        btn_clear_staged.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_clear_staged.clicked.connect(self.clear_all_staged_edits)
        v_staged.addWidget(btn_clear_staged)

        btn_history = QPushButton("Edit History & Undo / Revert...")
        btn_history.setStyleSheet("padding: 5px 10px; font-size: 11px; background-color: #334155; color: #e2e8f0; border-radius: 4px;")
        btn_history.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_history.setToolTip("View persistent SQLite log of all octree patches and splits, and revert changes in-place.")
        btn_history.clicked.connect(self.open_edit_history_dialog)
        v_staged.addWidget(btn_history)

        layout.addWidget(grp_staged)
        layout.addStretch()

        scroll.setWidget(content)
        return scroll

    # -------------------------------------------------------------------------
    # Right-hand review panel: neighbour trees (Filter) + Auto Review
    # -------------------------------------------------------------------------
    def create_review_panel(self) -> QWidget:
        """The right-hand side panel: Filter (neighbour trees) and Auto Review.

        These are real-time tools for the tree overlay you are inspecting, so they sit
        opposite the viewport from the main sidebar rather than buried among the
        dataset tabs.
        """
        container = QWidget()
        container.setObjectName("reviewPanel")
        v = QVBoxLayout(container)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        self.review_tabs = QTabWidget()
        self.review_tabs.setObjectName("reviewTabs")
        self.review_tabs.addTab(self._create_filter_panel(), "Filter")
        self.review_tabs.addTab(self.create_auto_review_tab(), "Auto Review")
        self.review_tabs.addTab(self.create_reconstruction_tab(), "Reconstruction")
        v.addWidget(self.review_tabs)
        return container

    def create_reconstruction_tab(self) -> QWidget:
        """Reconstruction tools for the current tree. First step: fit a cylinder to
        the trunk (wood) points the segmentation model labelled."""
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
        info.setStyleSheet("color: #94a3b8; font-size: 11px;")
        info.setWordWrap(True)
        v.addWidget(info)

        self.btn_fit_trunk = QPushButton("Fit Trunk Cylinder")
        self.btn_fit_trunk.setObjectName("btnSuccess")
        self.btn_fit_trunk.setStyleSheet("padding: 6px 10px; font-size: 11px; font-weight: 700;")
        self.btn_fit_trunk.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_fit_trunk.clicked.connect(self._fit_trunk_cylinder_action)
        v.addWidget(self.btn_fit_trunk)

        slab_row = QHBoxLayout()
        slab_lbl = QLabel("Slab height (m):")
        slab_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")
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
        rmin_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.spin_rmin = QDoubleSpinBox()
        self.spin_rmin.setRange(0.0, 50.0); self.spin_rmin.setSingleStep(0.05)
        self.spin_rmin.setValue(0.0); self.spin_rmin.setDecimals(2)
        rmax_lbl = QLabel("max:")
        rmax_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.spin_rmax = QDoubleSpinBox()
        self.spin_rmax.setRange(0.0, 50.0); self.spin_rmax.setSingleStep(0.05)
        self.spin_rmax.setValue(0.0); self.spin_rmax.setDecimals(2)
        self.spin_rmax.setSpecialValueText("∞")  # 0 = no upper limit
        rad_row.addWidget(rmin_lbl); rad_row.addWidget(self.spin_rmin)
        rad_row.addWidget(rmax_lbl); rad_row.addWidget(self.spin_rmax)
        v.addLayout(rad_row)

        self.btn_show_circles = QPushButton("Generate Circle Stack")
        self.btn_show_circles.setObjectName("btnSuccess")
        self.btn_show_circles.setStyleSheet("padding: 6px 10px; font-size: 11px; font-weight: 700;")
        self.btn_show_circles.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_show_circles.clicked.connect(self._show_circle_stack_action)
        v.addWidget(self.btn_show_circles)

        self.lbl_recon_status = QLabel("No fit yet.")
        self.lbl_recon_status.setStyleSheet("color: #94a3b8; font-size: 11px;")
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
            k.setStyleSheet("color: #94a3b8; font-size: 11px;")
            val = QLabel("—")
            val.setStyleSheet("color: #f8fafc; font-size: 11px; font-weight: 600;")
            val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(k, i, 0)
            grid.addWidget(val, i, 1)
            self._recon_labels[key] = val
        v.addLayout(grid)
        v.addStretch()
        return page

    def _show_circle_stack_action(self):
        """Fit a circle to each trunk slab (height from spin_slab_height) and render in 3D."""
        if not self.manager.las_path and self.manager.las_data is None:
            self.lbl_recon_status.setText("Open a LAS/LAZ cloud first.")
            self.log_console("RECON", "Circle stack: open a LAS/LAZ cloud first.", level="warn")
            return
        itc = int(self.spin_tree_view.value()) if hasattr(self, "spin_tree_view") else 0
        if itc <= 0:
            self.lbl_recon_status.setText("Enter / view a tree ID first.")
            return
        if getattr(self, "_circle_worker", None) is not None and self._circle_worker.isRunning():
            return
        band = float(self.spin_slab_height.value()) if hasattr(self, "spin_slab_height") else 1.0
        rmin = float(self.spin_rmin.value()) if hasattr(self, "spin_rmin") else 0.0
        rmax_v = float(self.spin_rmax.value()) if hasattr(self, "spin_rmax") else 0.0
        rmax = rmax_v if rmax_v > 0 else 1e9
        self.btn_show_circles.setEnabled(False)
        self.lbl_recon_status.setText(f"Fitting {band:g} m slab circles for Tree #{itc}…")
        self.log_console("RECON", f"Circle stack: fitting {band:g} m slabs for Tree #{itc}…", level="info")
        self._circle_worker = CircleStackWorker(self.manager, itc, band=band, rmin=rmin, rmax=rmax)
        self._circle_worker.finished.connect(self._on_circle_stack_finished)
        self._circle_worker.error.connect(self._on_trunk_fit_error)
        self._circle_worker.start()

    def _on_circle_stack_finished(self, result: dict):
        self.btn_show_circles.setEnabled(True)
        bands = result.get("bands", [])
        axis = result.get("axis")
        itc = result.get("itc")
        n_circles = sum(1 for b in bands if b.get("circle_world"))
        if not bands:
            self.lbl_recon_status.setText(f"Tree #{itc}: no trunk points to slice.")
            return
        self.lbl_recon_status.setText(
            f"Tree #{itc}: {n_circles}/{len(bands)} slab circles fitted.")
        self.log_console("RECON", f"Tree #{itc}: {n_circles}/{len(bands)} slab circles fitted.", level="success")
        # The viewport draws rings from circle_world/branch flags only; the
        # per-slab point clouds, UV pairs, intensity traces and density grids
        # (pts/uv/int/grid/mask) are viewer-only payloads — serializing them
        # into runJavaScript costs megabytes per tree for nothing.
        HEAVY = ("pts", "uv", "int", "grid", "mask")
        light_bands = [{k: v for k, v in b.items() if k not in HEAVY} for b in bands]
        self._run_js(f"if (window.showTrunkCircles) window.showTrunkCircles({json.dumps(light_bands)}, {json.dumps(axis if axis else [0, 0, 1])});")

    def _fit_trunk_cylinder_action(self):
        """Kick off a trunk cylinder fit for the tree currently in the Forestry view."""
        if not self.manager.las_path and self.manager.las_data is None:
            self.lbl_recon_status.setText("Open a LAS/LAZ cloud first.")
            self.log_console("RECON", "Trunk fit: open a LAS/LAZ cloud first.", level="warn")
            return
        itc = int(self.spin_tree_view.value()) if hasattr(self, "spin_tree_view") else 0
        if itc <= 0:
            self.lbl_recon_status.setText("Enter / view a tree ID (Forestry tab) first.")
            self.log_console("RECON", "Trunk fit: enter or view a tree ID in the Forestry tab first.", level="warn")
            return
        if getattr(self, "_trunk_fit_worker", None) is not None and self._trunk_fit_worker.isRunning():
            return
        self.btn_fit_trunk.setEnabled(False)
        self.lbl_recon_status.setText(f"Fitting trunk cylinder for Tree #{itc}…")
        self.log_console("RECON", f"Trunk fit started for Tree #{itc} — extracting wood points…", level="info")
        self._trunk_fit_worker = TrunkFitWorker(self.manager, itc)
        self._trunk_fit_worker.finished.connect(self._on_trunk_fit_finished)
        self._trunk_fit_worker.error.connect(self._on_trunk_fit_error)
        self._trunk_fit_worker.start()

    def _on_trunk_fit_finished(self, result: dict):
        self.btn_fit_trunk.setEnabled(True)
        fit = result.get("fit")
        itc = result.get("itc")
        if not fit:
            self.lbl_recon_status.setText(
                f"Tree #{itc}: no trunk points found (need a segmented wood label).")
            for lab in self._recon_labels.values():
                lab.setText("—")
            self.log_console("RECON", f"Tree #{itc}: no trunk (wood) points found — nothing to fit.", level="warn")
            self._run_js("if (window.clearTrunkCylinder) window.clearTrunkCylinder();")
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
        self.log_console("RECON", f"Trunk cylinder Tree #{itc}: r={fit['radius']:.3f} m, "
                         f"h={fit['height']:.2f} m, RMSE={fit['rmse']:.4f} m", level="success")
        # Render the fitted cylinder in the 3D viewport (absolute coords, same frame
        # as the tree overlay).
        params = {"center": fit["center"], "axis": fit["axis"],
                  "radius": fit["radius"], "height": fit["height"]}
        self._run_js(f"if (window.showTrunkCylinder) window.showTrunkCylinder({json.dumps(params)});")

    def _on_trunk_fit_error(self, msg: str):
        self.btn_fit_trunk.setEnabled(True)
        self.lbl_recon_status.setText(f"Fit failed: {msg}")
        self.log_console("RECON", f"Trunk fit failed: {msg}", level="error")

    def _create_filter_panel(self) -> QWidget:
        """Filter Mode switch plus the per-stand Filter / Reset actions."""
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(8)

        lbl = QLabel("FILTER MODE")
        lbl.setStyleSheet(
            "color: #38bdf8; font-size: 11px; font-weight: 700; letter-spacing: 0.06em;")
        v.addWidget(lbl)

        self.lbl_filter_panel_info = QLabel(
            "Turn Filter Mode on, then click trees in the 3D view to add or remove them "
            "from the selection. Use the Auto Review tab for the full tree list.")
        self.lbl_filter_panel_info.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.lbl_filter_panel_info.setWordWrap(True)
        v.addWidget(self.lbl_filter_panel_info)

        # Mirror the ribbon Filter Mode toggle on this panel.
        self.btn_review_filter_mode = QPushButton("Filter Mode")
        self.btn_review_filter_mode.setCheckable(True)
        self.btn_review_filter_mode.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_review_filter_mode.setStyleSheet("padding: 6px 10px; font-size: 11px; font-weight: 600;")
        self.btn_review_filter_mode.toggled.connect(self._on_review_filter_mode_toggled)
        v.addWidget(self.btn_review_filter_mode)

        h = QHBoxLayout()
        h.setSpacing(6)
        self.btn_review_filter = QPushButton("Filter")
        self.btn_review_filter.setObjectName("btnSuccess")
        self.btn_review_filter.setStyleSheet("padding: 5px 10px; font-size: 11px; font-weight: 700;")
        self.btn_review_filter.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_review_filter.clicked.connect(self._apply_tree_filter)
        h.addWidget(self.btn_review_filter)

        self.btn_review_reset = QPushButton("Reset")
        self.btn_review_reset.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        self.btn_review_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_review_reset.clicked.connect(self._reset_tree_filter)
        h.addWidget(self.btn_review_reset)
        self.btn_review_filter.setEnabled(False)
        self.btn_review_reset.setEnabled(False)
        v.addLayout(h)
        v.addStretch()
        return page

    def _on_review_filter_mode_toggled(self, checked: bool):
        # Drive the ribbon toggle so a single handler owns the state.
        if hasattr(self, "btn_tree_filter_mode") and self.btn_tree_filter_mode.isChecked() != checked:
            self.btn_tree_filter_mode.setChecked(checked)
        elif checked and hasattr(self, "sidebar_tabs"):
            # Already on: just surface the tree list.
            self.open_auto_review_review_tab()

    def open_auto_review_review_tab(self):
        """Switch the right-hand panel to its Auto Review page."""
        if hasattr(self, "review_tabs"):
            for i in range(self.review_tabs.count()):
                if self.review_tabs.tabText(i) == "Auto Review":
                    self.review_tabs.setCurrentIndex(i)
                    break
        self.show_review_panel()

    def show_review_panel(self):
        """Ensure the right-hand panel is visible — Forestry tab only.

        The panel belongs to the Forestry tab, so if a tree-review action asks for
        it while another tab is active, switch to Forestry (which shows the panel
        via _on_sidebar_tab_changed) rather than revealing it out of context.
        """
        panel = getattr(self, "review_panel", None)
        if panel is None:
            return
        if hasattr(self, "sidebar_tabs") and self.sidebar_tabs.currentIndex() != 1:
            self.sidebar_tabs.setCurrentIndex(1)
        else:
            panel.setVisible(True)

    def create_auto_review_tab(self) -> QWidget:
        """Full-height home for the neighbour-tree list and the one-by-one walk.

        The list used to sit inside the 92px Filter ribbon page, where it could only
        be a short scrollbox. Here it gets the whole sidebar height, next to the
        controls that step through trees.
        """
        container = QWidget()
        v = QVBoxLayout(container)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(8)

        lbl_trees = QLabel("NEIGHBOUR TREES")
        lbl_trees.setStyleSheet(
            "color: #38bdf8; font-size: 11px; font-weight: 700; letter-spacing: 0.06em;")
        v.addWidget(lbl_trees)

        self.lbl_stand_filter_info = QLabel("Filter Mode ON: click trees in 3D, or use checkboxes:")
        self.lbl_stand_filter_info.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.lbl_stand_filter_info.setWordWrap(True)
        v.addWidget(self.lbl_stand_filter_info)

        h_sel = QHBoxLayout()
        h_sel.setSpacing(4)
        for text, slot, tip in (
                ("Select All", self._on_filter_select_all, "Select every tree in the stand"),
                ("Target Only", self._on_filter_select_target_only,
                 "Select only the tree currently being viewed"),
                ("Clear", self._on_filter_select_none, "Deselect all trees")):
            btn = QPushButton(text)
            btn.setStyleSheet("font-size: 10px; padding: 3px 6px;")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(tip)
            btn.clicked.connect(slot)
            h_sel.addWidget(btn)
        v.addLayout(h_sel)

        # Full height: this is the point of moving the list out of the ribbon. The
        # object itself is shared with the manager's selection sync, so it keeps its
        # identity and only its layout changes.
        self.list_stand_trees = QListWidget()
        self.list_stand_trees.setStyleSheet("""
            QListWidget {
                background-color: #0f172a;
                border: 1px solid #334155;
                border-radius: 4px;
                color: #e2e8f0;
                font-size: 11px;
            }
            QListWidget::item {
                padding: 2px 4px;
            }
            QListWidget::item:hover {
                background-color: #1e293b;
            }
        """)
        self.list_stand_trees.itemChanged.connect(self._on_stand_tree_item_changed)
        self.list_stand_trees.setMaximumHeight(16_777_215)
        self.list_stand_trees.setMinimumHeight(140)
        v.addWidget(self.list_stand_trees, 1)

        h_factions = QHBoxLayout()
        h_factions.setSpacing(6)
        self.btn_apply_tree_filter = QPushButton("Filter")
        self.btn_apply_tree_filter.setObjectName("btnSuccess")
        self.btn_apply_tree_filter.setStyleSheet(
            "padding: 4px 10px; font-size: 11px; font-weight: 700;")
        self.btn_apply_tree_filter.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_apply_tree_filter.clicked.connect(self._apply_tree_filter)
        h_factions.addWidget(self.btn_apply_tree_filter)

        self.btn_reset_tree_filter = QPushButton("Reset")
        self.btn_reset_tree_filter.setObjectName("btnSecondary")
        self.btn_reset_tree_filter.setStyleSheet("padding: 4px 8px; font-size: 11px;")
        self.btn_reset_tree_filter.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_tree_filter.clicked.connect(self._reset_tree_filter)
        h_factions.addWidget(self.btn_reset_tree_filter)
        v.addLayout(h_factions)

        # ---- Auto mode: walk the tract one tree at a time ----
        v.addSpacing(10)
        lbl_auto = QLabel("AUTO REVIEW")
        lbl_auto.setStyleSheet(
            "color: #38bdf8; font-size: 11px; font-weight: 700; letter-spacing: 0.06em;")
        v.addWidget(lbl_auto)

        self.lbl_auto_status = QLabel("Idle — press Start to step through every tree.")
        self.lbl_auto_status.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.lbl_auto_status.setWordWrap(True)
        v.addWidget(self.lbl_auto_status)

        h_delay = QHBoxLayout()
        h_delay.setSpacing(6)
        lbl_delay = QLabel("Delay:")
        lbl_delay.setStyleSheet("color: #94a3b8; font-size: 11px;")
        h_delay.addWidget(lbl_delay)
        self.spin_auto_delay = QDoubleSpinBox()
        self.spin_auto_delay.setRange(0.5, 30.0)
        self.spin_auto_delay.setValue(2.0)
        self.spin_auto_delay.setSingleStep(0.5)
        self.spin_auto_delay.setDecimals(1)
        self.spin_auto_delay.setSuffix(" s")
        self.spin_auto_delay.setStyleSheet("font-size: 11px; padding: 2px 4px; max-width: 70px;")
        self.spin_auto_delay.valueChanged.connect(self._on_auto_delay_changed)
        h_delay.addWidget(self.spin_auto_delay)
        h_delay.addStretch()
        v.addLayout(h_delay)

        h_auto = QHBoxLayout()
        h_auto.setSpacing(6)
        self.btn_auto_start = QPushButton("Start Auto Review")
        self.btn_auto_start.setObjectName("btnSuccess")
        self.btn_auto_start.setStyleSheet(
            "padding: 5px 10px; font-size: 11px; font-weight: 700;")
        self.btn_auto_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_auto_start.setToolTip("Step through every tree in the cloud, one at a time")
        self.btn_auto_start.clicked.connect(self.start_auto_review)
        h_auto.addWidget(self.btn_auto_start)

        self.btn_auto_stop = QPushButton("Stop")
        self.btn_auto_stop.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        self.btn_auto_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_auto_stop.setEnabled(False)
        self.btn_auto_stop.clicked.connect(self.stop_auto_review)
        h_auto.addWidget(self.btn_auto_stop)
        v.addLayout(h_auto)

        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.timeout.connect(self._auto_step)
        self._auto_active = False
        self._auto_visited = 0
        self._auto_total = 0
        return container


    def create_dataset_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(28)
        layout.setContentsMargins(12, 12, 12, 12)

        # 1. Dataset Management Group
        grp_data = QGroupBox("POINT CLOUD DATASET")
        v_data = QVBoxLayout(grp_data)
        v_data.setSpacing(8)

        self.lbl_cloud_info = QLabel("No point cloud loaded.")
        self.lbl_cloud_info.setWordWrap(True)
        self.lbl_cloud_info.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        v_data.addWidget(self.lbl_cloud_info)

        btn_open_potree = QPushButton("Open Potree Converted...")
        btn_open_potree.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        btn_open_potree.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_open_potree.clicked.connect(self.open_potree_file)
        v_data.addWidget(btn_open_potree)

        btn_open_las = QPushButton("Open LAS / LAZ (Header Only)...")
        btn_open_las.setObjectName("btnSecondary")
        btn_open_las.setStyleSheet("padding: 5px 10px; font-size: 11px;")
        btn_open_las.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_open_las.clicked.connect(self.open_las_file)
        v_data.addWidget(btn_open_las)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        v_data.addWidget(self.progress_bar)

        layout.addWidget(grp_data)

        # 2. Save Status & Export
        grp_save = QGroupBox("EXPORT & STATUS")
        v_save = QVBoxLayout(grp_save)
        v_save.setSpacing(8)

        self.lbl_save_status = QLabel("Status: <span style='color:#10b981;'>Ready</span>")
        self.lbl_save_status.setStyleSheet("font-size: 11px;")
        v_save.addWidget(self.lbl_save_status)

        layout.addWidget(grp_save)
        layout.addStretch()

        scroll.setWidget(content)
        return scroll

    # -------------------------------------------------------------------------
    # Layer Manager Toggles & Synchronization
    # -------------------------------------------------------------------------
    def toggle_pointcloud_layer(self, visible: bool):
        if hasattr(self, "chk_layer_pc"):
            self.chk_layer_pc.blockSignals(True)
            self.chk_layer_pc.setChecked(visible)
            self.chk_layer_pc.blockSignals(False)
        if hasattr(self, "ribbon_chk_pc"):
            self.ribbon_chk_pc.blockSignals(True)
            self.ribbon_chk_pc.setChecked(visible)
            self.ribbon_chk_pc.blockSignals(False)
        self._run_js(f"window.setPointCloudVisibility({str(visible).lower()});")

    def toggle_staged_layer(self, visible: bool):
        if hasattr(self, "chk_layer_staged"):
            self.chk_layer_staged.blockSignals(True)
            self.chk_layer_staged.setChecked(visible)
            self.chk_layer_staged.blockSignals(False)
        if hasattr(self, "ribbon_chk_staged"):
            self.ribbon_chk_staged.blockSignals(True)
            self.ribbon_chk_staged.setChecked(visible)
            self.ribbon_chk_staged.blockSignals(False)
        self._run_js(f"window.setStagedAllVisibility({str(visible).lower()});")

    def toggle_pick_layer(self, visible: bool):
        if hasattr(self, "chk_layer_pick"):
            self.chk_layer_pick.blockSignals(True)
            self.chk_layer_pick.setChecked(visible)
            self.chk_layer_pick.blockSignals(False)
        if hasattr(self, "ribbon_chk_pick"):
            self.ribbon_chk_pick.blockSignals(True)
            self.ribbon_chk_pick.setChecked(visible)
            self.ribbon_chk_pick.blockSignals(False)
        self._run_js(f"window.setHighlightVisibility({str(visible).lower()});")

    def toggle_sel_layer(self, visible: bool):
        if hasattr(self, "chk_layer_sel"):
            self.chk_layer_sel.blockSignals(True)
            self.chk_layer_sel.setChecked(visible)
            self.chk_layer_sel.blockSignals(False)
        if hasattr(self, "ribbon_chk_sel"):
            self.ribbon_chk_sel.blockSignals(True)
            self.ribbon_chk_sel.setChecked(visible)
            self.ribbon_chk_sel.blockSignals(False)
        self._run_js(f"window.setSelectionVisibility({str(visible).lower()});")

    def show_all_layers(self):
        self.toggle_pointcloud_layer(True)
        self.toggle_staged_layer(True)
        self.toggle_pick_layer(True)
        self.toggle_sel_layer(True)
        self._run_js("window.setAllLayersVisibility(true);")

    def hide_all_layers(self):
        self.toggle_pointcloud_layer(False)
        self.toggle_staged_layer(False)
        self.toggle_pick_layer(False)
        self.toggle_sel_layer(False)
        self._run_js("window.setAllLayersVisibility(false);")

    def clear_picked_highlight(self):
        self._run_js("window.clearPickedPointHighlight();")
        if hasattr(self, "lbl_layer_pick_coords"):
            self.lbl_layer_pick_coords.setText("Position: Click a point to inspect")
        if hasattr(self, "lbl_layer_pick_attr"):
            self.lbl_layer_pick_attr.setText("Class: - | Tree ID: - | Intensity: -")
        if hasattr(self, "btn_layer_view_tree"):
            self.btn_layer_view_tree.setVisible(False)

    def _on_layer_staged_double_clicked(self, row: int, col: int):
        staged = self.manager.get_staged_edits()
        if 0 <= row < len(staged):
            edit_id = staged[row].get("id")
            if edit_id:
                self._run_js(f"window.zoomToStagedEdit({json.dumps(str(edit_id))});")

    def _on_layer_color_changed(self):
        mode = self.combo_layer_color.currentData()
        self._sync_color_combos(mode)
        self.set_color_mode(mode)

    def _on_layer_size_slider_changed(self, ival: int):
        fval = round(ival / 10.0, 2)
        if hasattr(self, "lbl_layer_size_val"):
            self.lbl_layer_size_val.setText(f"{fval:.2f}")
        if hasattr(self, "ribbon_slider_size"):
            self.ribbon_slider_size.blockSignals(True)
            self.ribbon_slider_size.setValue(ival)
            self.ribbon_slider_size.blockSignals(False)
        if hasattr(self, "ribbon_spin_size"):
            self.ribbon_spin_size.blockSignals(True)
            self.ribbon_spin_size.setValue(fval)
            self.ribbon_spin_size.blockSignals(False)
        self.set_point_size(fval)

    def toggle_single_staged_visibility(self, edit_id: str, visible: bool):
        for edit in self.manager.staged_edits:
            if edit.get("id") == edit_id:
                edit["visible"] = visible
                break
        self._run_js(f"window.setStagedItemVisibility({json.dumps(str(edit_id))}, {str(bool(visible)).lower()});")

    # -------------------------------------------------------------------------
    # Dataset Loading & Fast Header-Only Inspection
    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    # File Dialogs
    # -------------------------------------------------------------------------
    # These deliberately use the static QFileDialog helpers so the platform gets
    # to supply its *native* picker (Dolphin on KDE, Finder on macOS, the Explorer
    # shell on Windows) with the full Places sidebar, bookmarks and menus.
    #
    # Do not reintroduce `setSidebarUrls()`: that is a Qt-dialog-only API and its
    # presence silently forces DontUseNativeDialog for the whole dialog, which was
    # what turned these pickers into a bare Qt list view with no quick folders.
    # Do not instantiate QFileDialog here either, for the same reason.
    def _pick_file(self, caption: str, start_dir: str = "", filter_str: str = "All Files (*)") -> str:
        path, _ = QFileDialog.getOpenFileName(self, caption, start_dir, filter_str)
        return path or ""

    def _save_file(self, caption: str, start_file: str, filter_str: str = "") -> str:
        path, _ = QFileDialog.getSaveFileName(self, caption, start_file, filter_str)
        return path or ""

    def open_potree_file(self):
        """Open an existing Potree metadata.json / cloud.js, or a COPC (.copc.laz).

        Potree dispatches on the entry file name: *.copc.laz goes to the COPC loader
        and streams by byte range, so it opens without conversion.
        """
        file_path = self._pick_file(
            "Select Potree Converted File or COPC",
            "",
            "Potree Files (metadata.json cloud.js *.copc.laz);;LAZ/LAS (*.laz *.las);;All Files (*)"
        )
        if not file_path:
            return
        self.open_potree_path(file_path)

    def open_potree_path(self, file_path: str):
        """Programmatic half of open_potree_file — usable from CLI auto-load too."""
        entry_file = os.path.basename(file_path)
        if entry_file.lower().endswith((".las", ".laz")) and not entry_file.lower().endswith(".copc.laz"):
            self.open_las_path(file_path)
            return

        folder = os.path.dirname(os.path.abspath(file_path))
        self.current_potree_dir = folder
        if self.manager:
            self.manager.potree_dir = folder

        alias = "cloud_" + str(abs(hash(folder)) % 100000)
        self.server.register_pointcloud_dir(alias, folder)

        url = f"http://127.0.0.1:{self.server.port}/clouds/{alias}/{entry_file}"
        # Name the layer for what was opened: the folder for a converted cloud (its
        # entry file is an implementation detail), the file name for COPC/LAS.
        display_name = (os.path.basename(folder)
                        if entry_file.lower() in ("metadata.json", "cloud.js")
                        else entry_file)
        self.load_url_in_potree(url, display_name)

        if hasattr(self, "lbl_layer_cloud_name"):
            self.lbl_layer_cloud_name.setText(entry_file)
        if hasattr(self, "lbl_layer_cloud_pts"):
            self.lbl_layer_cloud_pts.setText("Streaming LOD")

        # Bind the master LAS/LAZ this converted folder was built from, so tree
        # queries hit the same z-system the viewer shows. Order: the user's
        # remembered pick for this folder, the source recorded by the converter
        # in metadata.json ("name" = master stem), folder-name conventions
        # (_converted, octree-depth tags like _d10), any LAS in the parent
        # directory; ask and remember the pick if none of those exist.
        parent_dir = os.path.dirname(folder)
        found_las = False
        candidates = []
        saved_pick = self.settings_store.get(f"master_las::{folder}")
        if saved_pick:
            candidates.append(saved_pick)
        meta_path = os.path.join(folder, "metadata.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    src_name = json.load(f).get("name", "")
                if src_name:
                    candidates.append(os.path.join(parent_dir, src_name + ".laz"))
                    candidates.append(os.path.join(parent_dir, src_name + ".las"))
            except Exception:
                pass
        base_name = os.path.basename(folder).replace("_converted", "")
        base_name = re.sub(r"_d\d+$", "", base_name)   # octree-depth suffix, e.g. _d10
        candidates += [os.path.join(parent_dir, base_name + ext) for ext in (".laz", ".las")]
        for cand in candidates:
            if cand and os.path.exists(cand):
                self.load_las_header_only(cand)
                found_las = True
                break
        if not found_las:
            # No explicit pairing: ask the user and remember the pick for this
            # folder, so the binding survives restarts and folder renames of
            # the master.
            picked = self._pick_file(
                f"Select the master LAS/LAZ for {os.path.basename(folder)}",
                parent_dir,
                "LAS/LAZ Files (*.las *.laz);;All Files (*)")
            if picked:
                self.settings_store.set(f"master_las::{folder}", picked)
                self.load_las_header_only(picked)
                self.status_bar.showMessage(f"Master file bound: {os.path.basename(picked)}")
                found_las = True
        if not found_las and os.path.isdir(parent_dir):
            for ext in (".laz", ".las"):
                for fname in sorted(os.listdir(parent_dir)):
                    if fname.lower().endswith(ext):
                        cand = os.path.join(parent_dir, fname)
                        self.load_las_header_only(cand)
                        found_las = True
                        break
                if found_las:
                    break

    def open_folder_dialog(self):
        """Open a directory containing point cloud data (either converted or LAS/LAZ)."""
        folder = QFileDialog.getExistingDirectory(self, "Select Point Cloud Folder")
        if folder:
            self._load_initial_path(folder)

    def open_las_file(self):
        """Open a raw LAS/LAZ file, load header immediately, and offer streaming view."""
        las_path = self._pick_file(
            "Select LAS / LAZ Point Cloud",
            "",
            "LAS/LAZ Files (*.las *.laz);;All Files (*)"
        )
        if not las_path:
            return
        self.open_las_path(las_path)

    def open_las_path(self, las_path: str, offer_conversion: bool = True):
        """Programmatic half of open_las_file — usable from CLI auto-load too."""
        # 1. Read header metadata instantly without memory allocation
        self.load_las_header_only(las_path)

        # 2. Check if a converted sibling directory already exists
        parent_dir = os.path.dirname(las_path)
        base_name = os.path.splitext(os.path.basename(las_path))[0]
        converted_dir = os.path.join(parent_dir, base_name + "_converted")

        meta_json = os.path.join(converted_dir, "metadata.json")
        cloud_js = os.path.join(converted_dir, "cloud.js")

        if os.path.exists(meta_json) or os.path.exists(cloud_js):
            self.current_potree_dir = converted_dir
            if self.manager:
                self.manager.potree_dir = converted_dir
            entry_file = "metadata.json" if os.path.exists(meta_json) else "cloud.js"
            alias = "cloud_" + str(abs(hash(converted_dir)) % 100000)
            self.server.register_pointcloud_dir(alias, converted_dir)
            url = f"http://127.0.0.1:{self.server.port}/clouds/{alias}/{entry_file}"
            self.load_url_in_potree(url, os.path.basename(converted_dir))
        else:
            total_pts = (getattr(self.manager, "header_info", None) or {}).get("total_points", 0)
            if offer_conversion:
                msg_box = QMessageBox(self)
                msg_box.setWindowTitle("Open Point Cloud")
                msg_box.setIcon(QMessageBox.Icon.Question)
                msg_box.setText(f"How would you like to open '{os.path.basename(las_path)}'?")
                pts_str = f" ({total_pts:,} points)" if total_pts else ""
                msg_box.setInformativeText(
                    f"This point cloud{pts_str} does not have a pre-built Potree octree.\n\n"
                    "• Convert to Octree (LOD Streaming): Runs PotreeConverter to build multi-resolution LOD tiles on disk (recommended for large 15M+ point clouds).\n\n"
                    "• Open Directly (Fast View): Streams points directly into the 3D viewport in seconds (recommended for clips, stands, and clouds up to ~15M points)."
                )
                btn_convert = msg_box.addButton("Convert to Octree (LOD)", QMessageBox.ButtonRole.AcceptRole)
                btn_direct = msg_box.addButton("Open Directly (Fast View)", QMessageBox.ButtonRole.ActionRole)
                msg_box.addButton(QMessageBox.StandardButton.Cancel)
                if total_pts and total_pts > 10_000_000:
                    msg_box.setDefaultButton(btn_convert)
                else:
                    msg_box.setDefaultButton(btn_direct)
                msg_box.exec()
                clicked = msg_box.clickedButton()
                if clicked == btn_convert:
                    self.start_conversion(las_path, converted_dir)
                elif clicked == btn_direct:
                    self.load_las_for_editing(las_path)
                    self.view_all_points_action()
            elif 0 < total_pts <= 15_000_000:
                self.load_las_for_editing(las_path)
                self.view_all_points_action()
            else:
                reply = QMessageBox.question(
                    self,
                    "Convert Point Cloud for Potree?",
                    f"'{os.path.basename(las_path)}' has {total_pts:,} points.\n"
                    f"To stream it smoothly with Potree's LOD octree, it needs conversion.\n\n"
                    f"Would you like to convert it now using PotreeConverter?\n"
                    f"(Output: {converted_dir})",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                )
                if reply == QMessageBox.StandardButton.Yes:
                    self.start_conversion(las_path, converted_dir)
                else:
                    self.load_las_for_editing(las_path)
                    self.view_all_points_action()

    def _update_non_itc_status_banner(self, has_itc: bool):
        """Update Forestry tab status prompt based on whether ITC segmentation is present."""
        if not hasattr(self, "lbl_tree_view_status"):
            return
        if has_itc:
            self.lbl_tree_view_status.setText(
                "Ctrl+Click a tree point or enter Tree ID to view in full density."
            )
        else:
            self.lbl_tree_view_status.setText(
                "Cloud has no ITC tree segmentation. Click 'View Entire Cloud' to view points, or run ForestFormer3D in the Segmentation tab."
            )

    def load_las_header_only(self, las_path: str):
        """Instantly read metadata header without loading heavy point arrays into RAM."""
        try:
            prev_path = os.path.abspath(self.current_las_path) if self.current_las_path else None
            info = self.manager.load_las_header(las_path)
            self.current_las_path = las_path
            self._attach_workspace(las_path)
            if prev_path and prev_path != os.path.abspath(las_path):
                self.clear_crown_polygons_action(silent=True)
            has_itc = bool(info.get("has_itc"))
            itc_status = "Yes (Available)" if has_itc else "No (Not segmented)"
            self.lbl_cloud_info.setText(
                f"<b>File:</b> {info['filename']}<br>"
                f"<b>Points:</b> {info['total_points']:,} (Streaming LOD)<br>"
                f"<b>ITC Field:</b> {itc_status}<br>"
                f"<b>Mode:</b> Optimistic Visual Staging"
            )
            self._update_non_itc_status_banner(has_itc)
            if hasattr(self, "lbl_layer_cloud_name"):
                self.lbl_layer_cloud_name.setText(info['filename'])
            if hasattr(self, "lbl_layer_cloud_pts"):
                self.lbl_layer_cloud_pts.setText(f"{info['total_points']:,} points (Streaming LOD)")
            dims = info.get("dimensions") or info.get("extra_dimensions") or []
            if dims:
                self._sync_color_combos(None, available_attrs=dims)
            self.status_bar.showMessage(f"Dataset '{info['filename']}' ({info['total_points']:,} points) ready for visual staging.")
        except Exception as e:
            print(f"[MainWindow] Error loading LAS header: {e}")

    def load_las_for_editing(self, las_path: str):
        """Full in-memory load for smaller clouds."""
        try:
            prev_path = os.path.abspath(self.current_las_path) if self.current_las_path else None
            info = self.manager.load_las(las_path)
            self.current_las_path = las_path
            self._attach_workspace(las_path)
            if prev_path and prev_path != os.path.abspath(las_path):
                self.clear_crown_polygons_action(silent=True)
            has_itc = bool(info.get("has_itc"))
            self.lbl_cloud_info.setText(
                f"<b>File:</b> {info['filename']}<br>"
                f"<b>Points:</b> {info['total_points']:,}<br>"
                f"<b>Classes:</b> {info.get('classes', [])}<br>"
                f"<b>Has ITC Field:</b> {'Yes' if has_itc else 'No (Not segmented)'}"
            )
            self._update_non_itc_status_banner(has_itc)
            if hasattr(self, "lbl_layer_cloud_name"):
                self.lbl_layer_cloud_name.setText(info['filename'])
            if hasattr(self, "lbl_layer_cloud_pts"):
                self.lbl_layer_cloud_pts.setText(f"{info['total_points']:,} points (In-Memory)")
            dims = info.get("dimensions") or info.get("extra_dimensions") or []
            if dims:
                self._sync_color_combos(None, available_attrs=dims)
            self.status_bar.showMessage(f"Loaded '{info['filename']}' ({info['total_points']:,} points) in memory.")
        except Exception as e:
            QMessageBox.critical(self, "Error Loading LAS", str(e))

    def convert_las_action(self):
        """Prompt user to select a LAS/LAZ file and convert it into a Potree LOD octree."""
        las_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select LAS / LAZ Point Cloud to Convert",
            "",
            "LAS/LAZ Files (*.las *.laz);;All Files (*)"
        )
        if not las_path:
            return

        parent_dir = os.path.dirname(las_path)
        base_name = os.path.splitext(os.path.basename(las_path))[0]
        default_out = os.path.join(parent_dir, base_name + "_converted")

        # Qt's directory picker keeps "Choose" DISABLED while the shown path
        # does not exist - and the suggested "<name>_converted" folder almost
        # never does, so the dialog opened with a dead button. Create it up
        # front (it is the output location anyway) and remove it again if the
        # user cancels or picks elsewhere without using it.
        created_default = False
        if not os.path.isdir(default_out):
            try:
                os.makedirs(default_out)
                created_default = True
            except OSError:
                pass

        dialog = QFileDialog(
            self,
            "Select Destination Directory for Converted Potree Dataset",
            default_out if os.path.isdir(default_out) else parent_dir,
        )
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        out_dir = ""
        if dialog.exec() == QDialog.DialogCode.Accepted:
            selected = dialog.selectedFiles()
            out_dir = selected[0] if selected else ""

        if (created_default and out_dir != default_out
                and os.path.isdir(default_out) and not os.listdir(default_out)):
            try:
                os.rmdir(default_out)
            except OSError:
                pass

        if not out_dir:
            return

        # If user picked a directory that already contains metadata.json, warn them
        if os.path.exists(os.path.join(out_dir, "metadata.json")) or os.path.exists(os.path.join(out_dir, "cloud.js")):
            reply = QMessageBox.question(
                self,
                "Overwrite Existing Potree Dataset?",
                f"Directory '{os.path.basename(out_dir)}' already contains a Potree dataset.\n\n"
                f"Are you sure you want to re-convert and overwrite it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self.start_conversion(las_path, out_dir)

    def start_conversion(self, input_las: str, out_dir: str):
        """Launch the Potree LOD octree converter with live log streaming and statistics."""
        converter_bin = find_potree_converter(self.potree_dir)
        if not converter_bin:
            QMessageBox.critical(
                self,
                "PotreeConverter Not Found",
                "Could not find the PotreeConverter executable.\n\n"
                "Please verify that PotreeConverter is built in 'tools/PC-2.1.5/build/PotreeConverter' "
                "or installed in your system PATH."
            )
            return

        # Pre-load header and initiate automatic background indexing for input LAS immediately
        try:
            self.load_las_header_only(input_las)
        except Exception as e:
            print(f"[MainWindow] Pre-conversion header read note: {e}")

        self.status_bar.showMessage(f"Converting '{os.path.basename(input_las)}' with PotreeConverter...")

        self.conversion_dialog = ConversionDialog(
            converter_bin=converter_bin,
            input_las=input_las,
            out_dir=out_dir,
            parent=self,
            auto_start=True
        )
        self.conversion_dialog.conversion_completed.connect(self._on_conversion_completed)
        self.conversion_dialog.show()

    def _on_conversion_completed(self, out_dir: str, stats: dict):
        """Handle successful conversion: register HTTP route and stream in Potree."""
        try:
            # Ensure the source LAS is set as current_las_path and indexing is active/ready
            if self.conversion_dialog and self.conversion_dialog.input_las:
                input_las = self.conversion_dialog.input_las
                if self.current_las_path != input_las:
                    self.load_las_header_only(input_las)

            alias = "cloud_" + str(abs(hash(out_dir)) % 100000)
            self.server.register_pointcloud_dir(alias, out_dir)
            entry_file = "metadata.json" if os.path.exists(os.path.join(out_dir, "metadata.json")) else "cloud.js"
            url = f"http://127.0.0.1:{self.server.port}/clouds/{alias}/{entry_file}"
            self.load_url_in_potree(url, os.path.basename(out_dir))

            pts_str = stats.get("#points", "")
            if pts_str:
                self.status_bar.showMessage(f"Successfully converted and loaded '{os.path.basename(out_dir)}' ({pts_str} points).", 8000)
            else:
                self.status_bar.showMessage(f"Successfully converted and loaded '{os.path.basename(out_dir)}'.", 8000)
        except Exception as e:
            print(f"[MainWindow] Error loading converted cloud: {e}")

    def _sync_style_widgets(self, info):
        """Point the shape, sizing-mode and size controls at the active layer's style.

        Each cloud now carries its own material style, so switching layers has to show
        that layer's values instead of whatever the controls were last moved to.
        """
        for name, key in (("ribbon_combo_shape", "pointType"),
                          ("ribbon_combo_sizing", "pointSizeType")):
            combo = getattr(self, name, None)
            value = info.get(key)
            if combo is None or value is None:
                continue
            idx = combo.findData(str(value))
            if idx >= 0:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)
                combo.setEnabled(True)
        size = info.get("pointSize")
        if size is None:
            return
        fval = max(0.10, min(4.00, float(size)))
        ival = int(round(fval * 10))
        for name in ("ribbon_spin_size", "ribbon_slider_size", "slider_layer_size"):
            widget = getattr(self, name, None)
            if widget is None:
                continue
            widget.blockSignals(True)
            widget.setValue(ival if isinstance(widget, QSlider) else fval)
            widget.blockSignals(False)
            widget.setEnabled(True)
        if hasattr(self, "lbl_layer_size_val"):
            self.lbl_layer_size_val.setText(f"{fval:.2f}")

    @staticmethod
    def _format_attribute_label(attr: str) -> str:
        mapping = {
            "rgba": "RGB / True Color",
            "rgb": "RGB / True Color",
            "color": "RGB / True Color",
            "classification": "ASPRS Classification",
            "elevation": "Elevation Gradient",
            "intensity": "Intensity",
            "intensity gradient": "Intensity Gradient",
            "itc": "ITC (Tree ID)",
            "tree_id": "Tree ID",
            "treeID": "Tree ID",
            "tree_score": "Tree Score",
            "semantic_pred": "Semantic Prediction",
            "return number": "Return Number",
            "number of returns": "Number of Returns",
            "point source id": "Point Source ID",
            "source id": "Point Source ID",
            "gps-time": "GPS Time",
            "gps_time": "GPS Time",
            "scan angle": "Scan Angle",
            "user data": "User Data",
            "classification flags": "Classification Flags",
        }
        return mapping.get(str(attr), str(attr).replace("_", " ").replace("-", " ").title())

    def _sync_color_combos(self, attr: Optional[str], available_attrs: Optional[list] = None):
        """Point both Color By dropdowns at one attribute and populate with all available scalar fields."""
        if not attr and not available_attrs:
            return

        PRIORITY_ORDER = [
            "rgba", "color", "rgb",
            "classification",
            "elevation",
            "intensity",
            "intensity gradient",
            "itc", "tree_id", "treeID",
            "tree_score",
            "semantic_pred",
            "return number",
            "number of returns",
            "point source id",
            "source id",
            "gps-time",
            "scan angle",
            "user data",
            "classification flags",
        ]

        if available_attrs:
            def attr_sort_key(name):
                try:
                    return (0, PRIORITY_ORDER.index(name))
                except ValueError:
                    return (1, str(name))

            sorted_attrs = sorted(set(available_attrs), key=attr_sort_key)

            # 1. Update Layers tab & Ribbon combos
            for combo in (getattr(self, "combo_layer_color", None),
                          getattr(self, "ribbon_combo_color", None)):
                if combo is None:
                    continue
                combo.blockSignals(True)
                current_selected = attr or combo.currentData() or "rgba"
                combo.clear()
                for a in sorted_attrs:
                    combo.addItem(self._format_attribute_label(str(a)), str(a))
                idx = combo.findData(str(current_selected))
                if idx >= 0:
                    combo.setCurrentIndex(idx)
                elif combo.count() > 0:
                    combo.setCurrentIndex(0)
                combo.blockSignals(False)
                combo.setEnabled(True)

            # 2. Update Forestry tab (individual tree view) combo with discovered scalar fields
            combo_tree = getattr(self, "combo_tree_color", None)
            if combo_tree is not None:
                combo_tree.blockSignals(True)
                cur_tree_sel = combo_tree.currentData() or "auto"
                combo_tree.clear()
                combo_tree.addItem("Match Main Layer (Auto)", "auto")
                if any(a in sorted_attrs for a in ("itc", "tree_id", "treeID")):
                    combo_tree.addItem("Tree / ITC (Segmented Stand)", "itc")
                combo_tree.addItem("Natural Foliage Green", "green")
                combo_tree.addItem("Viridis Heatmap", "viridis")
                for a in sorted_attrs:
                    if str(a) == "itc":
                        continue
                    combo_tree.addItem(self._format_attribute_label(str(a)), str(a))
                t_idx = combo_tree.findData(str(cur_tree_sel))
                if t_idx >= 0:
                    combo_tree.setCurrentIndex(t_idx)
                else:
                    combo_tree.setCurrentIndex(0)
                combo_tree.blockSignals(False)
                combo_tree.setEnabled(True)
        elif attr:
            for combo in (getattr(self, "combo_layer_color", None),
                          getattr(self, "ribbon_combo_color", None),
                          getattr(self, "combo_tree_color", None)):
                if combo is None:
                    continue
                idx = combo.findData(str(attr))
                if idx < 0:
                    combo.addItem(self._format_attribute_label(str(attr)), str(attr))
                    idx = combo.count() - 1
                if combo is not getattr(self, "combo_tree_color", None):
                    combo.blockSignals(True)
                    combo.setCurrentIndex(idx)
                    combo.blockSignals(False)
                combo.setEnabled(True)

    def refresh_layers(self, tries: int = 0):
        """Ask the viewer for its clouds and rebuild the layer rows.

        The list lives in JavaScript (viewer.scene.pointclouds is potree's own layer
        manager), so the rows are pulled, not tracked twice.  Loading is asynchronous
        and a big cloud takes a while to register, so an empty answer is retried rather
        than leaving the panel showing nothing.
        """
        def handle(result):
            if not isinstance(result, list):
                return
            if not result and tries < 12:
                QTimer.singleShot(1500, lambda: self.refresh_layers(tries + 1))
                return
            self._render_layer_rows(result)

        self._run_js("window.listLayers ? window.listLayers() : [];", handle)

    def _render_layer_rows(self, layers: list):
        """Rebuild the rows, marking the active one bold and selecting it."""
        self._layer_sync_guard = True
        try:
            self.layer_list.clear()
            active_row = -1
            active_info = None
            for row, info in enumerate(layers):
                name = str(info.get("name"))
                item = QListWidgetItem(name)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if info.get("visible")
                                   else Qt.CheckState.Unchecked)
                item.setData(Qt.ItemDataRole.UserRole, name)
                if info.get("active"):
                    active_row, active_info = row, info
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.layer_list.addItem(item)
            if active_row < 0 and layers:
                active_row, active_info = 0, layers[0]
                self.layer_list.item(0).setFont(self._bold_font(self.layer_list.item(0)))
            if active_row >= 0:
                self.layer_list.setCurrentRow(active_row)
            if active_info:
                self.lbl_layer_cloud_name.setText(f"Active layer: {active_info.get('name')}")
                self.lbl_layer_cloud_pts.setText(f"{int(active_info.get('points') or 0):,} points")
                self._sync_color_combos(active_info.get("colorAttribute"), available_attrs=active_info.get("attributes"))
                self._sync_style_widgets(active_info)
            else:
                self.lbl_layer_cloud_name.setText("No point cloud loaded")
                self.lbl_layer_cloud_pts.setText("- points")
                # Nothing to recolour: grey both dropdowns instead of pretending.
                for combo in (getattr(self, "combo_layer_color", None),
                              getattr(self, "ribbon_combo_color", None)):
                    if combo is not None:
                        combo.setEnabled(False)
        finally:
            self._layer_sync_guard = False

    @staticmethod
    def _bold_font(item):
        font = item.font()
        font.setBold(True)
        return font

    def _on_layer_row_selected(self):
        """Clicking a row makes that cloud the active layer in the viewer."""
        if self._layer_sync_guard:
            return
        item = self.layer_list.currentItem()
        if not item:
            return
        name = item.data(Qt.ItemDataRole.UserRole)
        self._run_js(
            f"window.setActiveLayer({json.dumps(name)});",
            lambda res: self._render_layer_rows(res if isinstance(res, list) else []))

    def _on_layer_row_checked(self, item):
        """The row checkbox is pc.visible, potree's own per-layer visibility flag."""
        if self._layer_sync_guard:
            return
        name = item.data(Qt.ItemDataRole.UserRole)
        visible = item.checkState() == Qt.CheckState.Checked
        self._run_js(
            f"window.setLayerVisible({json.dumps(name)}, {str(bool(visible)).lower()});")

    def _on_layer_remove_clicked(self):
        """Drop one cloud from the scene list and the graph, leaving the others alone."""
        item = self.layer_list.currentItem()
        if not item:
            return
        name = item.data(Qt.ItemDataRole.UserRole)
        self._run_js(
            f"window.removeLayer({json.dumps(name)});",
            lambda res: self._render_layer_rows(res if isinstance(res, list) else []))

    def load_url_in_potree(self, url: str, display_name: str = ""):
        """Load a cloud in the viewer as another layer.

        display_name is what the layer row shows.  It has to be passed in: the server
        mounts every cloud under a hashed alias (cloud_25662), so the URL carries
        nothing a person could read, and the cloud's own metadata name is generic.
        """
        self.current_potree_url = url
        js = f"window.loadPointCloudUrl({json.dumps(url)}, {json.dumps(display_name or '')});"
        self._run_js(js)
        # The load resolves on its own schedule; refresh_layers retries until the new
        # cloud shows up, which is what makes it a layer instead of a replacement.
        QTimer.singleShot(600, lambda: self.refresh_layers(0))

    # -------------------------------------------------------------------------
    # Selection & Optimistic Visual Staging
    # -------------------------------------------------------------------------
    def on_selection_changed(self, data: dict):
        # Polygon/box tools finish in JS (activeTool back to 'nav'); mirror that
        # in the ribbon button states. Pick Point stays active until toggled.
        if self._active_tool in ("polygon", "box"):
            self._active_tool = "nav"
            self._sync_tool_buttons()
        if data.get("mode") == "staged":
            vcount = data.get("vertex_count", 0)
            self.lbl_sel_count.setText(f"Selection: Polygon ({vcount} vertices)")
            self.lbl_sel_classes.setText("Classes: (Pending Commit)")
            self.lbl_sel_itc.setText("ITC IDs: (Pending Commit)")
            if hasattr(self, "lbl_layer_sel_info"):
                self.lbl_layer_sel_info.setText(f"Polygon ({vcount} vertices)")
            if hasattr(self, "chk_layer_sel"):
                self.chk_layer_sel.blockSignals(True)
                self.chk_layer_sel.setChecked(True)
                self.chk_layer_sel.blockSignals(False)
            if hasattr(self, "ribbon_chk_sel"):
                self.ribbon_chk_sel.blockSignals(True)
                self.ribbon_chk_sel.setChecked(True)
                self.ribbon_chk_sel.blockSignals(False)
            self.status_bar.showMessage(f"Delineated polygon with {vcount} vertices. Ready to stage Tree ID or Noise.")
            return

        count = data.get("count", 0)
        classes = data.get("classes", [])
        itc_vals = data.get("itc_values", [])

        self.lbl_sel_count.setText(f"Selected: {count:,} points")
        self.lbl_sel_classes.setText(f"Classes: {classes if classes else '-'}")
        self.lbl_sel_itc.setText(f"ITC IDs: {itc_vals[:6] if itc_vals else '-'}")
        if hasattr(self, "lbl_layer_sel_info"):
            self.lbl_layer_sel_info.setText(f"Active: {count:,} points")
        if hasattr(self, "chk_layer_sel"):
            self.chk_layer_sel.blockSignals(True)
            self.chk_layer_sel.setChecked(True)
            self.chk_layer_sel.blockSignals(False)
        if hasattr(self, "ribbon_chk_sel"):
            self.ribbon_chk_sel.blockSignals(True)
            self.ribbon_chk_sel.setChecked(True)
            self.ribbon_chk_sel.blockSignals(False)
        self.status_bar.showMessage(f"Selected {count:,} points.")

    def on_point_picked(self, data: dict):
        staged_hit = data.get("staged_hit")
        x = data.get("x", 0.0)
        y = data.get("y", 0.0)
        z = data.get("z", 0.0)
        cls_val = data.get("classification")
        itc_val = data.get("itc")
        intensity_val = data.get("intensity")

        if staged_hit:
            self.status_bar.showMessage(
                f"Picked Point: ({x:.2f}, {y:.2f}, {z:.2f}) | "
                f"Inside Staged Region: {staged_hit.get('label')} ({staged_hit.get('action')})"
            )
        else:
            self.status_bar.showMessage(
                f"Picked Point: ({x:.2f}, {y:.2f}, {z:.2f}) | "
                f"Class: {cls_val} | ITC: {itc_val}"
            )

        if hasattr(self, "lbl_layer_pick_coords"):
            self.lbl_layer_pick_coords.setText(f"XYZ: {x:.2f}, {y:.2f}, {z:.2f}")
        if hasattr(self, "lbl_layer_pick_attr"):
            cls_str = f"Class: {cls_val}" if cls_val is not None else "Class: -"
            tree_str = f"Tree ID: {itc_val}" if itc_val is not None else (f"Inside: {staged_hit.get('label')}" if staged_hit else "Tree ID: -")
            int_str = f"Int: {intensity_val}" if intensity_val is not None else "Int: -"
            parts = [cls_str, tree_str, int_str]
            extra_attrs = data.get("attributes", {})
            if isinstance(extra_attrs, dict):
                for k, v in extra_attrs.items():
                    if k in ("classification", "intensity", "itc", "tree_id", "treeID", "x", "y", "z"):
                        continue
                    v_str = f"{v:.3f}" if isinstance(v, float) else str(v)
                    k_label = self._format_attribute_label(k)
                    parts.append(f"{k_label}: {v_str}")
            self.lbl_layer_pick_attr.setText(" | ".join(parts[:5]))
        if hasattr(self, "chk_layer_pick"):
            self.chk_layer_pick.blockSignals(True)
            self.chk_layer_pick.setChecked(True)
            self.chk_layer_pick.blockSignals(False)
        if hasattr(self, "ribbon_chk_pick"):
            self.ribbon_chk_pick.blockSignals(True)
            self.ribbon_chk_pick.setChecked(True)
            self.ribbon_chk_pick.blockSignals(False)

        # Feed the picked tree into the Tree View card (Forestry tab) and quick action in Layers tab
        if itc_val is not None and int(itc_val) > 0:
            itc_int = int(itc_val)
            self._last_picked_itc = itc_int
            self._last_picked_x = float(x)
            self._last_picked_y = float(y)
            if hasattr(self, "btn_layer_view_tree"):
                self.btn_layer_view_tree.setText(f"View Tree #{itc_int} in Forestry Tab ->")
                self.btn_layer_view_tree.setVisible(True)
            if hasattr(self, "spin_tree_view"):
                self.spin_tree_view.blockSignals(True)
                self.spin_tree_view.setValue(itc_int)
                self.spin_tree_view.blockSignals(False)
            if hasattr(self, "spin_ai_tree"):
                self.spin_ai_tree.blockSignals(True)
                self.spin_ai_tree.setValue(itc_int)
                self.spin_ai_tree.blockSignals(False)
            if hasattr(self, "lbl_tree_view_status"):
                self.lbl_tree_view_status.setText(
                    f"Tree #{itc_int} picked — click View to render every point of this tree."
                )
        else:
            if hasattr(self, "btn_layer_view_tree"):
                self.btn_layer_view_tree.setVisible(False)
            if staged_hit and hasattr(self, "lbl_tree_view_status"):
                self.lbl_tree_view_status.setText(
                    f"Picked point is inside staged region “{staged_hit.get('label')}” (not committed yet)."
                )

    def on_tree_view_requested(self, data: dict):
        """Triggered when user clicks 'View Tree' from the WebGL HUD inspector or API."""
        self._run_js("if (document.getElementById('inspectCard')) document.getElementById('inspectCard').style.display = 'none';")
        itc = data.get("itc")
        if itc is not None:
            try:
                itc_int = int(itc)
                self._last_picked_itc = itc_int
                if data.get("x") is not None:
                    self._last_picked_x = float(data["x"])
                if data.get("y") is not None:
                    self._last_picked_y = float(data["y"])
                # HUD "View Tree" uses the JS defaults: single tree, no stand radius
                self._tree_view_state = {
                    "itc": itc_int, "radius": float(data.get("radius", 0.0) or 0.0),
                    "mode": str(data.get("neighbor_mode", "trees_only") or "trees_only"),
                    "ground": 0.0,
                    "x": getattr(self, "_last_picked_x", None),
                    "y": getattr(self, "_last_picked_y", None),
                }
                if hasattr(self, "spin_tree_view"):
                    self.spin_tree_view.blockSignals(True)
                    self.spin_tree_view.setValue(itc_int)
                    self.spin_tree_view.blockSignals(False)
                if hasattr(self, "spin_ai_tree"):
                    self.spin_ai_tree.blockSignals(True)
                    self.spin_ai_tree.setValue(itc_int)
                    self.spin_ai_tree.blockSignals(False)
                if hasattr(self, "lbl_tree_view_status"):
                    self.lbl_tree_view_status.setText(f"Viewing Tree #{itc_int} (full density)...")
                self.status_bar.showMessage(f"Viewing Tree #{itc_int} in Forestry tab.")
            except (TypeError, ValueError):
                pass
        if hasattr(self, "sidebar_tabs"):
            self.sidebar_tabs.setCurrentIndex(1)

    def close_tree_view_action(self):
        """Close full-density tree overlay and return to the Layers tab."""
        self._run_js("if (window.closeTreeOverlay) window.closeTreeOverlay(); else if (window.hideTreeOverlay) window.hideTreeOverlay();")
        self._tree_view_state = None
        if hasattr(self, "btn_extract_tree"):
            self.btn_extract_tree.setEnabled(False)
        if hasattr(self, "btn_confirm_segmentation"):
            self.btn_confirm_segmentation.setEnabled(False)
            self.btn_confirm_segmentation.setText("Confirm & Stage Split Edits")
        if hasattr(self, "list_stand_trees"):
            self.list_stand_trees.clear()
        if hasattr(self, "bar_stand_filter"):
            self.bar_stand_filter.setVisible(True)
            self._set_stand_filter_buttons_enabled(False)
        if hasattr(self, "btn_tree_filter_mode"):
            self.btn_tree_filter_mode.blockSignals(True)
            self.btn_tree_filter_mode.setChecked(False)
            self.btn_tree_filter_mode.setText("Filter Mode")
            self.btn_tree_filter_mode.setStyleSheet("font-size: 11px; padding: 4px; font-weight: 600;")
            self.btn_tree_filter_mode.blockSignals(False)
        if hasattr(self, "sidebar_tabs"):
            self.sidebar_tabs.setCurrentIndex(0)

    def _on_tree_color_changed(self):
        if hasattr(self, "combo_tree_color"):
            mode = self.combo_tree_color.currentData()
            self._run_js(f"if (window.setTreeColorMode) window.setTreeColorMode('{mode}');")

    def _on_tree_size_changed(self, ival: int):
        fval = round(ival / 10.0, 2)
        if hasattr(self, "lbl_tree_size_val"):
            self.lbl_tree_size_val.setText(f"{fval:.2f}")
        self._run_js(f"if (window.setTreePointSize) window.setTreePointSize({fval:.2f});")

    def _on_tree_spin_changed(self, val: int):
        if hasattr(self, "spin_ai_tree") and self.spin_ai_tree.value() != val:
            self.spin_ai_tree.blockSignals(True)
            self.spin_ai_tree.setValue(val)
            self.spin_ai_tree.blockSignals(False)
        if val > 0 and hasattr(self, "manager"):
            if not hasattr(self, "_tree_prefetch_timer"):
                self._tree_prefetch_timer = QTimer(self)
                self._tree_prefetch_timer.setSingleShot(True)
                self._tree_prefetch_timer.setInterval(200)
                self._tree_prefetch_timer.timeout.connect(self._do_prefetch_tree)
            self._pending_prefetch_itc = val
            self._tree_prefetch_timer.start()

    def _do_prefetch_tree(self):
        itc = getattr(self, "_pending_prefetch_itc", None)
        if itc and itc > 0 and hasattr(self, "manager"):
            self.manager.prefetch_tree(itc)

    def _on_tree_neighbors_toggled(self, checked: bool):
        if hasattr(self, "spin_tree_radius"):
            self.spin_tree_radius.setEnabled(checked)
        if hasattr(self, "combo_neighbor_mode"):
            self.combo_neighbor_mode.setEnabled(checked)
        if hasattr(self, "chk_full_neighbors"):
            self.chk_full_neighbors.setEnabled(checked)
        if hasattr(self, "chk_ai_neighbors") and self.chk_ai_neighbors.isChecked() != checked:
            self.chk_ai_neighbors.blockSignals(True)
            self.chk_ai_neighbors.setChecked(checked)
            self.chk_ai_neighbors.blockSignals(False)
        if hasattr(self, "spin_ai_radius"):
            self.spin_ai_radius.setEnabled(checked)
        if hasattr(self, "chk_ai_full_neighbors"):
            self.chk_ai_full_neighbors.setEnabled(checked)

    def _on_full_neighbors_toggled(self, checked: bool):
        # Neighbour trees only exist when a stand radius is queried, so asking for
        # full (uncropped) neighbours implies turning neighbours on.
        if checked and hasattr(self, "chk_tree_neighbors") and not self.chk_tree_neighbors.isChecked():
            self.chk_tree_neighbors.setChecked(True)
        if hasattr(self, "chk_ai_full_neighbors") and self.chk_ai_full_neighbors.isChecked() != checked:
            self.chk_ai_full_neighbors.blockSignals(True)
            self.chk_ai_full_neighbors.setChecked(checked)
            self.chk_ai_full_neighbors.blockSignals(False)
        if hasattr(self, "chk_ai_neighbors") and self.chk_ai_neighbors.isChecked() != checked and checked:
            self.chk_ai_neighbors.blockSignals(True)
            self.chk_ai_neighbors.setChecked(True)
            self.chk_ai_neighbors.blockSignals(False)
        self._run_js(f"if (window.setFullNeighbors) window.setFullNeighbors({'true' if checked else 'false'});")
        # Automatically re-render if currently viewing a tree with neighbors
        state = getattr(self, "_tree_view_state", None) or {}
        if state.get("itc", 0) > 0 and hasattr(self, "chk_tree_neighbors") and self.chk_tree_neighbors.isChecked():
            self.view_tree_action()

    def _on_ai_full_neighbors_toggled(self, checked: bool):
        if hasattr(self, "chk_full_neighbors") and self.chk_full_neighbors.isChecked() != checked:
            self.chk_full_neighbors.blockSignals(True)
            self.chk_full_neighbors.setChecked(checked)
            self.chk_full_neighbors.blockSignals(False)
        self._on_full_neighbors_toggled(checked)

    def _toggle_tree_measure(self, on: bool = True):
        """Measure tool toggle: click-to-click distances in 3D."""
        self.activate_web_tool("measure" if on else "nav")
        self.status_bar.showMessage(
            "Measure: Ctrl+Click 2 points to measure 3D distance (double-click to clear)" if on else "Measure: off")

    def _has_itc_segmentation(self) -> bool:
        """Return True if the active cloud has an ITC/tree ID attribute or discovered tree IDs."""
        if not self.manager:
            return False
        if (self.manager.header_info or {}).get("has_itc"):
            return True
        if hasattr(self.manager, "get_tree_ids") and self.manager.get_tree_ids():
            return True
        return False

    def view_all_points_action(self):
        """Render all points of the current cloud directly in 3D (works with or without ITC)."""
        if not self.manager or (not self.manager.las_path and self.manager.las_data is None):
            self.status_bar.showMessage("No LAS/LAZ point cloud loaded.")
            return
        if hasattr(self, "sidebar_tabs"):
            self.sidebar_tabs.setCurrentIndex(1)
        self._tree_view_state = {
            "itc": 0, "radius": 0.0, "mode": "all", "ground": 0.0,
            "full_neighbors": False, "x": None, "y": None,
            "is_all_points": True,
        }
        if hasattr(self, "lbl_tree_view_status"):
            self.lbl_tree_view_status.setText("Fetching all cloud points for 3D viewport...")
        self.status_bar.showMessage("Loading all cloud points into 3D view...", 5000)
        self._run_js("if (window.viewAllPoints) window.viewAllPoints();")

    def view_tree_action(self, single_tree: bool = False):
        """Render the full point set of one tree (queried from the LAS master)
        as an isolated cloud and switch to the Forestry tab.

        `single_tree=True` ignores the Include Neighbors / Show Ground / Full Neighbors
        settings and fetches only that tree's own points. Auto review uses it so each
        step shows exactly one tree, and so the walk does not re-query a whole stand
        for every ID it visits.
        """
        if not self.manager.las_path and self.manager.las_data is None:
            self.status_bar.showMessage("No LAS/LAZ source file is bound to query full tree points from.")
            self.lbl_tree_view_status.setText("No LAS/LAZ source file bound. Open a LAS/LAZ or converted dataset with sibling LAS.")
            return
        if not self._has_itc_segmentation():
            msg = "Cloud has no ITC tree segmentation. Use 'View Entire Cloud' or the Segmentation tab."
            self.lbl_tree_view_status.setText(msg)
            self.status_bar.showMessage(msg, 6000)
            return
        itc = int(self.spin_tree_view.value())
        if itc <= 0:
            self.status_bar.showMessage("Set a Tree ID (ITC) first, or Ctrl+Click a tree point.")
            return

        # Automatically switch to Forestry tab
        if hasattr(self, "sidebar_tabs"):
            self.sidebar_tabs.setCurrentIndex(1)

        if single_tree:
            radius, n_mode, g_rad, full_neigh = 0.0, "all", 0.0, False
        else:
            radius = float(self.spin_tree_radius.value()) if (hasattr(self, "chk_tree_neighbors") and self.chk_tree_neighbors.isChecked()) else 0.0
            n_mode = self.combo_neighbor_mode.currentData() if hasattr(self, "combo_neighbor_mode") else "all"
            g_rad = float(self.spin_tree_ground.value()) if (hasattr(self, "chk_tree_ground") and self.chk_tree_ground.isChecked()) else 0.0
            full_neigh = bool(self.chk_full_neighbors.isChecked()) if (hasattr(self, "chk_full_neighbors") and radius > 0) else False

        hint_x = f"{self._last_picked_x}" if (hasattr(self, "_last_picked_itc") and self._last_picked_itc == itc and hasattr(self, "_last_picked_x")) else "null"
        hint_y = f"{self._last_picked_y}" if (hasattr(self, "_last_picked_itc") and self._last_picked_itc == itc and hasattr(self, "_last_picked_y")) else "null"

        # Remember exactly what is being displayed so "Extract View as LAS/LAZ"
        # re-queries the identical full-density point set from the master file
        self._tree_view_state = {
            "itc": itc, "radius": radius, "mode": n_mode, "ground": g_rad,
            "full_neighbors": full_neigh,
            "x": float(self._last_picked_x) if hint_x != "null" else None,
            "y": float(self._last_picked_y) if hint_y != "null" else None,
        }

        is_indexing = getattr(self.manager, "_is_indexing", False)
        fallback_str = " via streaming fallback (background indexing in progress)" if is_indexing else ""
        full_neigh_str = " (full uncropped trees)" if full_neigh else ""

        if radius > 0:
            self.lbl_tree_view_status.setText(f"Querying Tree #{itc} and neighbors ({radius:.0f}m stand{full_neigh_str}){fallback_str}...")
            self.status_bar.showMessage(f"Viewing Tree #{itc} + neighbors within {radius:.0f}m stand{full_neigh_str}{fallback_str}...", 6000)
        else:
            self.lbl_tree_view_status.setText(f"Querying all points of Tree #{itc}{fallback_str}...")
            self.status_bar.showMessage(f"Viewing Tree #{itc} — querying full-density points{fallback_str}...", 6000)

        self._run_js(f"window.viewTreeById({itc}, {hint_x}, {hint_y}, {radius:.1f}, '{n_mode}', {g_rad:.1f}, '/api/get_tree', null, {'true' if full_neigh else 'false'});")

    def _next_tree_id(self, current: int) -> Optional[int]:
        """The smallest real tree ID greater than `current`, else the first one.

        Uses the manager's exact tree index so gaps from deleted or merged crowns are
        skipped rather than queried as empty trees. Returns None when no index exists.
        """
        ids = self.manager.get_tree_ids() if hasattr(self.manager, "get_tree_ids") else []
        if not ids:
            return None
        for tid in ids:
            if tid > current:
                return tid
        return ids[0]  # past the last tree: wrap around to the first

    def next_tree_action(self):
        """Show the tree after the current one, stepping through the tract in ID order."""
        if not self.manager.las_path and self.manager.las_data is None:
            self.status_bar.showMessage("No LAS/LAZ source file is bound to step through trees.")
            return
        if not self._has_itc_segmentation():
            msg = "No trees to step through: this cloud has no ITC segmentation."
            self.status_bar.showMessage(msg, 6000)
            if hasattr(self, "lbl_tree_view_status"):
                self.lbl_tree_view_status.setText(msg)
            return
        current = int(self.spin_tree_view.value())
        nxt = self._next_tree_id(current)
        note = ""
        if nxt is None:
            # No exact index yet (still building, or a cloud without ITC): fall back
            # to the next sequential ID and let the normal "no points" path report it.
            nxt = current + 1
            note = (f"Tree index not available yet — trying Tree #{nxt}. "
                    "It is built in the background just after opening a cloud. ")
        elif nxt <= current:
            note = f"Tree #{current} was the last tree — wrapped to Tree #{nxt}. "
        self.spin_tree_view.setValue(nxt)
        self.view_tree_action()
        # view_tree_action writes its own status line, so append the step note after it.
        if note:
            self.lbl_tree_view_status.setText(note + self.lbl_tree_view_status.text())
            self.status_bar.showMessage(note.strip(), 6000)

    def segment_tree_action(self):
        """Segment the displayed tree/stand with ForestFormer3D (separate
        torch-env subprocess) and rebuild the overlay coloured per detected
        tree instance — e.g. split a merged two-stem ITC tree for inspection."""
        itc = int(self.spin_tree_view.value())
        if itc <= 0:
            self.status_bar.showMessage("Set a Tree ID (ITC) first, or Ctrl+Click a tree point.")
            return
        if not self.manager.las_path and self.manager.las_data is None:
            self.status_bar.showMessage("No LAS/LAZ source file is bound to query full tree points from.")
            return
        if hasattr(self, "sidebar_tabs"):
            self.sidebar_tabs.setCurrentIndex(1)
        if hasattr(self, "btn_tab_ai") and hasattr(self, "ribbon_stack"):
            self.btn_tab_ai.setChecked(True)
            self.ribbon_stack.setCurrentIndex(5)

        radius = float(self.spin_tree_radius.value()) if (hasattr(self, "chk_tree_neighbors") and self.chk_tree_neighbors.isChecked()) else 0.0
        n_mode = self.combo_neighbor_mode.currentData() if hasattr(self, "combo_neighbor_mode") else "all"
        g_rad = float(self.spin_tree_ground.value()) if (hasattr(self, "chk_tree_ground") and self.chk_tree_ground.isChecked()) else 0.0
        full_neigh = bool(self.chk_full_neighbors.isChecked()) if (hasattr(self, "chk_full_neighbors") and radius > 0) else False
        hint_x = f"{self._last_picked_x}" if (hasattr(self, "_last_picked_itc") and self._last_picked_itc == itc and hasattr(self, "_last_picked_x")) else "null"
        hint_y = f"{self._last_picked_y}" if (hasattr(self, "_last_picked_itc") and self._last_picked_itc == itc and hasattr(self, "_last_picked_y")) else "null"

        # Check if Stand Filter is active with specific checked trees
        keep_ids = None
        if hasattr(self, "list_stand_trees") and self.list_stand_trees.count() > 0:
            checked = [self.list_stand_trees.item(i).data(Qt.ItemDataRole.UserRole)
                       for i in range(self.list_stand_trees.count())
                       if self.list_stand_trees.item(i).checkState() == Qt.CheckState.Checked]
            if checked and len(checked) < self.list_stand_trees.count():
                keep_ids = checked

        self._tree_view_state = {
            "itc": itc, "radius": radius, "mode": n_mode, "ground": g_rad,
            "full_neighbors": full_neigh,
            "x": float(self._last_picked_x) if hint_x != "null" else None,
            "y": float(self._last_picked_y) if hint_y != "null" else None,
            "keep_ids": keep_ids,
        }
        status_target = f"Tree #{itc}" if (keep_ids is None or itc in keep_ids) else f"selected stand points near Tree #{itc}"
        self.lbl_tree_view_status.setText(f"ForestFormer3D touch-up segmenting {status_target}... (first run loads the model, ~15 s)")
        self.status_bar.showMessage(f"ForestFormer3D touch-up (single cloud) running on {status_target} (~10 s)...", 15000)

        # Open activity console so the user sees live steps streaming
        if hasattr(self, "console_panel") and not self.console_panel.isVisible():
            self.toggle_console_panel()

        self.log_console("AI", f"Initiating ForestFormer3D touch-up segmentation (single cloud, no tiling) for {status_target} (radius={radius:.0f}m, mode={n_mode})...", level="info")
        if keep_ids:
            self.log_console("STAND", f"Stand Filter active: isolating {len(keep_ids)} selected IDs: {keep_ids}", level="info")

        keep_json = json.dumps(keep_ids) if keep_ids is not None else "null"
        self._run_js(f"window.segmentTreeById({itc}, {hint_x}, {hint_y}, {radius:.1f}, '{n_mode}', {g_rad:.1f}, {keep_json}, {'true' if full_neigh else 'false'});")

    def extract_tree_view_action(self):
        """Write the full-density tree/stand currently displayed in the Forestry tab
        to a new LAS/LAZ file. Points are extracted straight from the master
        LAS/LAZ, and an active Neighbor Stand Filter (checked trees) restricts output."""
        state = getattr(self, "_tree_view_state", None)
        if not state:
            self.status_bar.showMessage("Open a tree in full density first (View Tree / Ctrl+Click).")
            return
        if not self.manager.las_path and self.manager.las_data is None:
            self.status_bar.showMessage("No LAS/LAZ master file bound for extraction.")
            return

        # Restrict to the stand filter selection when trees are listed
        keep_ids = None
        if hasattr(self, "list_stand_trees") and self.list_stand_trees.count() > 0:
            checked = [self.list_stand_trees.item(i).data(Qt.ItemDataRole.UserRole)
                       for i in range(self.list_stand_trees.count())
                       if self.list_stand_trees.item(i).checkState() == Qt.CheckState.Checked]
            keep_ids = checked or None

        itc = int(state.get("itc", 0))
        is_all_points = bool(state.get("is_all_points", False) or itc == 0)
        radius = float(state.get("radius", 0.0))
        if is_all_points:
            suggested = os.path.join(os.path.expanduser("~"),
                                     "filtered_stand.copc.laz" if keep_ids else "all_points.copc.laz")
        elif radius > 0:
            suggested = os.path.join(os.path.expanduser("~"),
                                     f"tree_{itc}_stand_{radius:.0f}m.copc.laz")
        else:
            suggested = os.path.join(os.path.expanduser("~"), f"tree_{itc}.copc.laz")
        path, selected_filter = QFileDialog.getSaveFileName(
            self, "Extract Displayed Points as COPC / LAS / LAZ", suggested,
            "COPC LAZ Files (*.copc.laz);;LAZ Files (*.laz);;LAS Files (*.las)")
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".copc.laz" if selected_filter.startswith("COPC") else (
                ".las" if selected_filter.startswith("LAS") else ".laz")

        extract_label = "all/filtered points" if is_all_points else f"Tree #{itc}"
        self.status_bar.showMessage(f"Extracting {extract_label} full-density points from master...")
        QApplication.processEvents()
        try:
            full_neighbors = bool(state.get("full_neighbors", False))
            count = self.manager.export_tree_points(
                path, itc,
                x=state.get("x"), y=state.get("y"),
                radius=radius, neighbor_mode=state.get("mode", "all"),
                keep_tree_ids=keep_ids,
                ground_radius=float(state.get("ground", 0.0) or 0.0),
                is_all_points=is_all_points,
                full_neighbors=full_neighbors)
        except Exception as exc:
            QMessageBox.warning(self, "Extract Tree Stand", f"Extraction failed: {exc}")
            self.status_bar.showMessage(f"Extraction failed: {exc}", 6000)
            return
        if count > 0:
            self.status_bar.showMessage(f"Extracted {count:,} points to {path}", 8000)
        else:
            QMessageBox.information(self, "Extract Tree Stand",
                                    "No points found for the current tree view / filter.")

    def confirm_segmentation_action(self):
        """Review and confirm ForestFormer3D tree split, staging or committing edits to the point cloud."""
        data = getattr(self, "_last_segmented_data", None)
        if not data or not data.get("ff3d_las"):
            QMessageBox.warning(self, "No Segmentation Data", "Please run 'Segment (ForestFormer3D)' on a tree first.")
            return

        itc = int(data.get("itc", 0))
        n_trees = int(data.get("ff3d_trees", 0))
        seg_las = str(data.get("ff3d_las", ""))
        max_itc = self.manager.get_max_itc()

        keep_ids = data.get("keep_tree_ids")
        is_target_included = True
        if keep_ids is not None:
            is_target_included = (itc in [int(x) for x in keep_ids])

        dlg = ConfirmSplitDialog(self, itc, n_trees, seg_las, max_itc, is_target_included=is_target_included)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        id_map = dlg.get_id_mapping()

        # Ensure local edits directory exists and copy canonical split file
        potree_dir = getattr(self, "current_potree_dir", None) or self.potree_dir
        base_dir = os.path.dirname(os.path.abspath(potree_dir)) if potree_dir else os.getcwd()
        edits_dir = os.path.join(base_dir, "edits", "trees")
        os.makedirs(edits_dir, exist_ok=True)
        import time
        if is_target_included:
            canonical_las = os.path.join(edits_dir, f"tree_{itc}_split.las")
        else:
            canonical_las = os.path.join(edits_dir, f"stand_near_{itc}_split_{int(time.time())}.las")

        if seg_las and os.path.exists(seg_las) and os.path.abspath(seg_las) != os.path.abspath(canonical_las):
            try:
                import shutil
                shutil.copy2(seg_las, canonical_las)
                seg_las = canonical_las
            except Exception as ce:
                print(f"[MainWindow] Error copying split LAS to edits dir: {ce}")

        # Stage the edit in PointCloudManager
        edit_label = f"FF3D Split Tree #{itc} -> {list(id_map.values())}" if is_target_included else f"FF3D New Trees -> {list(id_map.values())}"
        staged_edit = {
            "type": "ff3d_split",
            "action": "ff3d_split",
            "target_itc": itc if is_target_included else None,
            "segmented_las": seg_las,
            "id_mapping": id_map,
            "label": edit_label,
            "color": "#06b6d4",
            "is_target_included": is_target_included,
        }
        # 1. Instant Octree Commit (In-place patch)
        if dlg.action_choice == "octree":
            if not potree_dir or not os.path.isdir(potree_dir):
                QMessageBox.warning(self, "No Potree Octree Loaded",
                                    "No Potree converted octree folder is currently loaded to patch.\n"
                                    "Staged the edit for LAS commit instead.")
                self.manager.add_staged_edit(staged_edit)
                self.refresh_staged_edits_table()
                return

            self.status_bar.showMessage(f"Patching Potree 2.0 octree in place for {edit_label}...", 10000)
            self.log_console("OCTREE", f"Starting in-place commit to Potree octree for {edit_label}...", level="info")
            QApplication.processEvents()
            try:
                res = self.manager.patch_potree_octree(potree_dir, [staged_edit])
                pts_changed = res.get("changed_points", 0)

                # 1. Automatically log to SQLite database for history and undo/revert
                db_id = self.settings_store.log_edit(
                    edit_type="ff3d_split",
                    potree_dir=potree_dir,
                    las_path=self.manager.las_path,
                    target_itc=itc if is_target_included else None,
                    assigned_itcs=list(id_map.values()),
                    id_mapping=id_map,
                    segmented_las_path=seg_las,
                    points_affected=pts_changed,
                    details=staged_edit
                )

                # 2. Automatically stage the edit in PointCloudManager
                staged_edit["committed_octree"] = True
                staged_edit["db_edit_id"] = db_id
                staged_edit["action"] = "ff3d_split [Octree Patched]"
                staged_edit["color"] = "#0284c7"
                staged_edit["label"] = f"{edit_label} [Octree Patched]"
                self.manager.add_staged_edit(staged_edit)
                self.refresh_staged_edits_table()

                # 3. Register tree edits in database index and manager routing
                try:
                    import laspy
                    import numpy as np
                    s_las = laspy.read(seg_las)
                    extra_d = [d.name for d in s_las.point_format.dimensions]
                    if "ff3d_tree_id" in extra_d:
                        c_arr = np.asarray(s_las.ff3d_tree_id, dtype=np.int32)
                    elif "tree_id" in extra_d:
                        c_arr = np.asarray(s_las.tree_id, dtype=np.int32)
                    else:
                        c_arr = np.zeros(len(s_las), dtype=np.int32)

                    for c_idx, assigned_id in id_map.items():
                        c_int = int(c_idx)
                        a_int = int(assigned_id)
                        pt_cnt = int((c_arr == c_int).sum())
                        parent_val = itc if is_target_included else a_int
                        self.settings_store.register_tree_edit(a_int, parent_val, c_int, db_id, seg_las, pt_cnt)
                        self.manager.register_tree_edit(a_int, parent_val, c_int, db_id, seg_las, pt_cnt, id_map)
                except Exception as reg_err:
                    print(f"[MainWindow] Error registering tree edits: {reg_err}")

                # 4. Invalidate caches so next query fetches the new single tree
                if is_target_included:
                    self.manager.clear_tree_cache(itc)
                    self._run_js(f"if (window.invalidateTreeCache) window.invalidateTreeCache({itc});")
                for assigned_id in id_map.values():
                    self.manager.clear_tree_cache(int(assigned_id))
                    self._run_js(f"if (window.invalidateTreeCache) window.invalidateTreeCache({int(assigned_id)});")

                self.status_bar.showMessage(f"Patched Potree octree ({pts_changed:,} points) and logged to database!", 8000)
                self.log_console("OCTREE", f"✓ Patched octree.bin: {pts_changed:,} points modified across ({', '.join(res.get('touched_attributes', []))}).", level="success")
                self.log_console("DB", f"✓ Logged transaction #{db_id} to settings.db history.", level="success")
                self.log_console("VIEWPORT", f"✓ Reloaded 3D octree point cloud.", level="success")
                # Refresh the tree view — chained behind the reload in one
                # awaited script so zoomTo(pc) cannot land after the camera.
                if is_target_included:
                    tree_js = f"window.viewTreeById({itc});"
                elif id_map:
                    first_id = list(id_map.values())[0]
                    tree_js = f"window.viewTreeById({first_id});"
                else:
                    tree_js = ""
                self._run_js(
                    f"(async () => {{ await window.reloadCurrentPointCloud(); {tree_js} }})();")

                if hasattr(self, "btn_confirm_segmentation"):
                    self.btn_confirm_segmentation.setEnabled(False)

                source_desc = f"• Target Tree: #{itc}\n" if is_target_included else "• Source: Stand Selection (Unassigned Points)\n"
                refresh_desc = f"The Forestry tree view has refreshed to show only Tree #{itc}." if is_target_included else f"The Forestry tree view has refreshed to show new Tree #{list(id_map.values())[0]}."

                QMessageBox.information(
                    self,
                    "Octree In-Place Commit Complete",
                    f"Successfully committed ForestFormer3D split to the active Potree Octree!\n\n"
                    f"{source_desc}"
                    f"• Assigned Tree IDs: {list(id_map.values())}\n"
                    f"• Octree Points Updated: {pts_changed:,}\n"
                    f"• Octree Folder: {os.path.basename(potree_dir)}\n"
                    f"• Database History ID: #{db_id}\n\n"
                    "The edit has been automatically staged and logged into settings.db.\n"
                    f"{refresh_desc}"
                )
            except Exception as e:
                QMessageBox.critical(self, "Octree Patch Failed", f"Failed to patch Potree octree in place:\n\n{e}")
                self.status_bar.showMessage(f"Octree patch error: {e}", 6000)

        # 2. Commit to Both (Streaming LAS/LAZ + In-place Octree Patch)
        elif dlg.action_choice in ("both", "commit"):
            self.log_console("LAS", f"Committing staged edits to LAS/LAZ and updating octree...", level="info")
            self.manager.add_staged_edit(staged_edit)
            self.refresh_staged_edits_table()
            self.commit_staged_edits_action()

        # 3. Stage Edits Only
        else:
            self.manager.add_staged_edit(staged_edit)
            self.refresh_staged_edits_table()
            self.log_console("STAGE", f"✓ Staged {edit_label} for subsequent LAS commit.", level="success")
            # Register in-memory so Forestry view displays the single tree while staged
            try:
                import laspy
                import numpy as np
                s_las = laspy.read(seg_las)
                extra_d = [d.name for d in s_las.point_format.dimensions]
                if "ff3d_tree_id" in extra_d:
                    c_arr = np.asarray(s_las.ff3d_tree_id, dtype=np.int32)
                elif "tree_id" in extra_d:
                    c_arr = np.asarray(s_las.tree_id, dtype=np.int32)
                else:
                    c_arr = np.zeros(len(s_las), dtype=np.int32)

                for c_idx, assigned_id in id_map.items():
                    c_int = int(c_idx)
                    a_int = int(assigned_id)
                    pt_cnt = int((c_arr == c_int).sum())
                    parent_val = itc if is_target_included else a_int
                    self.manager.register_tree_edit(a_int, parent_val, c_int, 0, seg_las, pt_cnt, id_map)
            except Exception:
                pass
            if is_target_included:
                self.manager.clear_tree_cache(itc)
                self._run_js(f"if (window.invalidateTreeCache) window.invalidateTreeCache({itc});")
            for assigned_id in id_map.values():
                self.manager.clear_tree_cache(int(assigned_id))
                self._run_js(f"if (window.invalidateTreeCache) window.invalidateTreeCache({int(assigned_id)});")
            if is_target_included:
                self._run_js(f"window.viewTreeById({itc});")
            elif id_map:
                first_id = list(id_map.values())[0]
                self._run_js(f"window.viewTreeById({first_id});")

            if hasattr(self, "btn_confirm_segmentation"):
                self.btn_confirm_segmentation.setEnabled(False)
            self.status_bar.showMessage(f"Staged {edit_label}", 8000)
            title_stage = f"ForestFormer3D split for Tree #{itc}" if is_target_included else "ForestFormer3D segmentation for selected stand points"
            QMessageBox.information(
                self,
                "Edits Staged",
                f"{title_stage} has been staged successfully!\n\n"
                f"Assigned Tree IDs: {list(id_map.values())}\n\n"
                "You can see it in the 'Staged Trees & Edits' list on the Layers tab.\n"
                "When ready, click 'Commit & Save to LAS/LAZ...' (or Ctrl+Shift+S) to write the updated point cloud."
            )

    def on_tree_loaded(self, data: dict):
        itc = data.get("itc")
        t_cnt = data.get("target_count", 0)
        n_cnt = data.get("neighbor_count", 0)
        rad = data.get("radius", 0.0)
        is_indexing = getattr(self.manager, "_is_indexing", False)
        fallback_notice = " via streaming fallback (indexing in background)" if is_indexing else ""

        ff3d_trees = int(data.get("ff3d_trees", 0))
        ff3d_las = data.get("ff3d_las")
        is_segmented = bool(data.get("is_segmented")) or (ff3d_trees > 0)

        if is_segmented and ff3d_trees > 0:
            self._last_segmented_data = data
            if hasattr(self, "btn_confirm_segmentation"):
                self.btn_confirm_segmentation.setEnabled(True)
                self.btn_confirm_segmentation.setText(f"Confirm & Stage Split ({ff3d_trees} Trees)")
            if hasattr(self, "btn_tab_ai") and hasattr(self, "ribbon_stack"):
                self.btn_tab_ai.setChecked(True)
                self.ribbon_stack.setCurrentIndex(5)
            if hasattr(self, "combo_tree_color"):
                t_idx = self.combo_tree_color.findData("itc")
                if t_idx >= 0:
                    self.combo_tree_color.blockSignals(True)
                    self.combo_tree_color.setCurrentIndex(t_idx)
                    self.combo_tree_color.blockSignals(False)
            if hasattr(self, "lbl_tree_view_status"):
                self.lbl_tree_view_status.setText(
                    f"ForestFormer3D: {ff3d_trees} trees detected for Tree #{itc} · Click 'Confirm & Stage Split' to apply"
                )
        elif hasattr(self, "btn_confirm_segmentation") and not is_segmented:
            self.btn_confirm_segmentation.setEnabled(False)
            self.btn_confirm_segmentation.setText("Confirm & Stage Split Edits")

        is_all_points = bool(data.get("is_all_points", False) or itc == 0)
        total_pts = data.get("total_points") or data.get("count", 0)
        disp_pts = data.get("count", 0)
        full_neigh = bool(data.get("full_neighbors", False))

        if hasattr(self, "chk_full_neighbors") and self.chk_full_neighbors.isChecked() != full_neigh:
            self.chk_full_neighbors.blockSignals(True)
            self.chk_full_neighbors.setChecked(full_neigh)
            self.chk_full_neighbors.blockSignals(False)

        # A full-density tree/stand is on screen: the Extract action can re-query it
        if itc is not None:
            prev_state = getattr(self, "_tree_view_state", None) or {}
            self._tree_view_state = {
                "itc": int(itc), "radius": float(rad or 0.0),
                "mode": prev_state.get("mode", "all"),
                "ground": float(prev_state.get("ground", 0.0) or 0.0),
                "full_neighbors": full_neigh or prev_state.get("full_neighbors", False),
                "x": getattr(self, "_last_picked_x", None) if getattr(self, "_last_picked_itc", None) == int(itc) else None,
                "y": getattr(self, "_last_picked_y", None) if getattr(self, "_last_picked_itc", None) == int(itc) else None,
                "is_all_points": is_all_points,
            }
        if hasattr(self, "btn_extract_tree"):
            self.btn_extract_tree.setEnabled(True)

        if is_all_points:
            if total_pts > disp_pts:
                if hasattr(self, "lbl_tree_view_status"):
                    self.lbl_tree_view_status.setText(
                        f"All Points: {disp_pts:,} displayed in 3D ({total_pts:,} in memory for selection & export)"
                    )
                self.status_bar.showMessage(
                    f"All points loaded ({total_pts:,} pts in memory, {disp_pts:,} displayed in 3D).", 6000
                )
            else:
                if hasattr(self, "lbl_tree_view_status"):
                    self.lbl_tree_view_status.setText(
                        f"All Points: {disp_pts:,} points loaded (full cloud)"
                    )
                self.status_bar.showMessage(
                    f"All points loaded ({disp_pts:,} points).", 6000
                )
        elif hasattr(self, "lbl_tree_view_status"):
            if n_cnt > 0:
                full_notice = " · full neighbor trees" if full_neigh else ""
                self.lbl_tree_view_status.setText(
                    f"Tree #{itc}: {t_cnt:,} target pts + {n_cnt:,} neighbor pts ({rad:.0f}m stand{full_notice}){fallback_notice}"
                )
                self.status_bar.showMessage(
                    f"Viewing Tree #{itc} ({t_cnt:,} pts) + {n_cnt:,} neighbor pts within {rad:.0f}m stand{full_notice}{fallback_notice}.", 6000
                )
            else:
                self.lbl_tree_view_status.setText(
                    f"Tree #{itc}: {t_cnt:,} target points{fallback_notice}"
                )
                self.status_bar.showMessage(
                    f"Viewing Tree #{itc} ({t_cnt:,} full-density points){fallback_notice}.", 6000
                )
        if hasattr(self, "list_stand_trees") and n_cnt <= 0 and not is_all_points:
            self.list_stand_trees.clear()
        if hasattr(self, "bar_stand_filter") and n_cnt <= 0 and not is_all_points:
            # Keep the Stand Filter buttons present on the Filter page, just not highlighted
            self.bar_stand_filter.setVisible(True)
            self._set_stand_filter_buttons_enabled(False)

    def _on_tree_stand_loaded(self, data: dict):
        target_itc = data.get("target_itc")
        n_cnt = data.get("neighbor_count", 0)
        t_cnt = data.get("target_count", 0)
        rad = data.get("radius", 0.0)
        trees = data.get("trees", [])
        is_all_points = bool(data.get("is_all_points", False) or target_itc == 0)

        if not hasattr(self, "list_stand_trees"):
            return

        if not is_all_points and ((n_cnt <= 0 and len(trees) <= 1) or not trees):
            self.list_stand_trees.clear()
            if hasattr(self, "bar_stand_filter"):
                # Buttons stay visible on the Filter page, dimmed until neighbors exist
                self.bar_stand_filter.setVisible(True)
                self._set_stand_filter_buttons_enabled(False)
            return

        num_trees = len([t for t in trees if t.get("id", 0) > 0])
        num_neighbor_trees = len([t for t in trees if not t.get("isTarget") and t.get("id", 0) > 0])
        total_pts = data.get("total_points") or data.get("count", 0)
        disp_pts = data.get("count", 0)

        if is_all_points:
            if total_pts > disp_pts:
                stand_label = f"🌲 All Points: {num_trees} trees ({disp_pts:,} displayed / {total_pts:,} total)" if num_trees > 0 else f"🌲 All Points ({disp_pts:,} displayed / {total_pts:,} total)"
                info_label = f"All Points: {len(trees)} trees ({total_pts:,} in RAM). Check trees to filter view:" if len(trees) > 1 else f"All Points: {disp_pts:,} displayed ({total_pts:,} in RAM). Ready for selection."
                if hasattr(self, "lbl_tree_view_status"):
                    self.lbl_tree_view_status.setText(f"Displaying {disp_pts:,} sampled points in 3D ({total_pts:,} points in memory for selection & export).")
            else:
                stand_label = f"🌲 All Points: {num_trees} trees ({total_pts:,} pts)" if num_trees > 0 else f"🌲 All Points ({total_pts:,} pts)"
                info_label = f"All Points: {len(trees)} items loaded. Check items to filter view:" if len(trees) > 1 else f"All Points ({total_pts:,} pts). Ready for selection and filter."
                if hasattr(self, "lbl_tree_view_status"):
                    self.lbl_tree_view_status.setText(f"Displaying all {total_pts:,} points of the cloud in full density.")
        elif n_cnt > 0:
            stand_label = f"🌲 Stand: Tree #{target_itc} ({num_neighbor_trees} neighbors, {rad:.0f}m)"
            info_label = f"Stand: {num_neighbor_trees} neighbor trees ({rad:.0f}m radius). Check trees to keep:"
        else:
            stand_label = f"🌲 Stand: {len(trees)} trees detected"
            info_label = f"Stand: {len(trees)} trees detected. Check trees to keep:"

        if hasattr(self, "bar_stand_filter"):
            self.lbl_top_stand_info.setText(stand_label)
            self.bar_stand_filter.setVisible(True)
            self._set_stand_filter_buttons_enabled(True)

        if hasattr(self, "bar_stand_filter"):
            # The pick controls live on the Auto Review sidebar tab, which the Filter
            # Mode toggle opens. Loading a tree only arms them, so it never yanks the
            # user off whatever sidebar tab they were using.
            self._set_stand_filter_buttons_enabled(True)
            if hasattr(self, "btn_tab_filter"):
                hint = "Filter Mode to pick neighbours in the 3D view."
                self.btn_tab_filter.setToolTip(f"{len(trees)} item(s) loaded — {hint}")
        self.lbl_stand_filter_info.setText(info_label)

        self.list_stand_trees.blockSignals(True)
        self.list_stand_trees.clear()
        for t in trees:
            tid = t.get("id", 0)
            cnt = t.get("count", 0)
            is_target = t.get("isTarget", False)
            is_class = t.get("isClass", False)
            if is_class:
                label = f"Class {tid}: {cnt:,} pts"
            elif is_target:
                label = f"★ Target Tree #{tid} ({cnt:,} pts)"
            elif tid > 0:
                label = f"Tree #{tid} ({cnt:,} pts)"
            else:
                label = f"Canopy / Ground ({cnt:,} pts)"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, tid)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.list_stand_trees.addItem(item)
        self.list_stand_trees.blockSignals(False)

        if hasattr(self, "btn_tree_filter_mode"):
            self.btn_tree_filter_mode.blockSignals(True)
            self.btn_tree_filter_mode.setChecked(False)
            self.btn_tree_filter_mode.setText("Filter Mode")
            self.btn_tree_filter_mode.blockSignals(False)

    def _on_tree_filter_mode_toggled(self, checked: bool):
        if hasattr(self, "btn_tree_filter_mode"):
            if checked:
                self.btn_tree_filter_mode.setText("Filter Mode ON")
                self.status_bar.showMessage("Filter mode active: Ctrl+Click or click neighbor trees in the 3D viewport to toggle selection.", 4000)
                # Bring the right-hand review panel forward with its tree list.
                self.open_auto_review_review_tab()
            else:
                self.btn_tree_filter_mode.setText("Filter Mode")
                self.status_bar.showMessage("Filter mode deactivated (Ctrl+Click picks single points).", 3000)
        self._run_js(f"if (window.setTreeFilterMode) window.setTreeFilterMode({'true' if checked else 'false'});")

    def open_auto_review(self):
        """Surface the right-hand panel's Auto Review page and start the walk."""
        self.open_auto_review_review_tab()
        self.start_auto_review()

    def _on_tree_filter_mode_toggled_from_hud(self, data: dict):
        mode = bool(data.get("filter_mode", False))
        if hasattr(self, "btn_tree_filter_mode"):
            self.btn_tree_filter_mode.blockSignals(True)
            self.btn_tree_filter_mode.setChecked(mode)
            self.btn_tree_filter_mode.setText("Filter Mode ON" if mode else "Filter Mode")
            self.btn_tree_filter_mode.blockSignals(False)

    def _on_tree_filter_selection_changed(self, data: dict):
        selected_ids = set(data.get("selected_ids", []))
        if hasattr(self, "list_stand_trees"):
            self.list_stand_trees.blockSignals(True)
            for i in range(self.list_stand_trees.count()):
                item = self.list_stand_trees.item(i)
                tid = item.data(Qt.ItemDataRole.UserRole)
                item.setCheckState(Qt.CheckState.Checked if tid in selected_ids else Qt.CheckState.Unchecked)
            self.list_stand_trees.blockSignals(False)
        t_id = data.get("toggled_id")
        is_sel = data.get("is_selected")
        if t_id is not None:
            lbl = "Canopy / Ground" if t_id == 0 else f"Tree #{t_id}"
            state_str = "selected" if is_sel else "deselected"
            self.status_bar.showMessage(f"{lbl} {state_str} for filter ({len(selected_ids)} total selected).", 3000)

    def _on_stand_tree_item_changed(self, item: QListWidgetItem):
        if not hasattr(self, "list_stand_trees"):
            return
        checked_ids = []
        for i in range(self.list_stand_trees.count()):
            it = self.list_stand_trees.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                checked_ids.append(it.data(Qt.ItemDataRole.UserRole))
        self._run_js(f"if (window.setTreeFilterSelection) window.setTreeFilterSelection({json.dumps(checked_ids)});")

    def _on_filter_select_all(self):
        if not hasattr(self, "list_stand_trees"):
            return
        self.list_stand_trees.blockSignals(True)
        all_ids = []
        for i in range(self.list_stand_trees.count()):
            it = self.list_stand_trees.item(i)
            it.setCheckState(Qt.CheckState.Checked)
            all_ids.append(it.data(Qt.ItemDataRole.UserRole))
        self.list_stand_trees.blockSignals(False)
        self._run_js(f"if (window.setTreeFilterSelection) window.setTreeFilterSelection({json.dumps(all_ids)});")
        self.status_bar.showMessage("All stand trees selected for filter.", 2500)

    def _on_filter_select_target_only(self):
        if not hasattr(self, "list_stand_trees"):
            return
        target_itc = int(self.spin_tree_view.value()) if hasattr(self, "spin_tree_view") else 1
        self.list_stand_trees.blockSignals(True)
        target_ids = []
        for i in range(self.list_stand_trees.count()):
            it = self.list_stand_trees.item(i)
            tid = it.data(Qt.ItemDataRole.UserRole)
            if tid == target_itc:
                it.setCheckState(Qt.CheckState.Checked)
                target_ids.append(tid)
            else:
                it.setCheckState(Qt.CheckState.Unchecked)
        self.list_stand_trees.blockSignals(False)
        self._run_js(f"if (window.setTreeFilterSelection) window.setTreeFilterSelection({json.dumps(target_ids)});")
        self.status_bar.showMessage(f"Only Target Tree #{target_itc} selected for filter.", 2500)

    def _on_filter_select_none(self):
        if not hasattr(self, "list_stand_trees"):
            return
        self.list_stand_trees.blockSignals(True)
        for i in range(self.list_stand_trees.count()):
            self.list_stand_trees.item(i).setCheckState(Qt.CheckState.Unchecked)
        self.list_stand_trees.blockSignals(False)
        self._run_js("if (window.setTreeFilterSelection) window.setTreeFilterSelection([]);")
        self.status_bar.showMessage("Cleared filter selection.", 2500)

    def _apply_tree_filter(self):
        if not hasattr(self, "list_stand_trees"):
            return
        checked_ids = []
        for i in range(self.list_stand_trees.count()):
            it = self.list_stand_trees.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                checked_ids.append(it.data(Qt.ItemDataRole.UserRole))
        if not checked_ids:
            QMessageBox.information(self, "Stand Filter", "Please select at least one tree to keep.")
            return
        self._run_js(f"if (window.applyTreeFilter) window.applyTreeFilter({json.dumps(checked_ids)});")
        self.status_bar.showMessage(f"Applied stand filter: keeping {len(checked_ids)} tree(s).", 4000)

    def _reset_tree_filter(self):
        self._run_js("if (window.resetTreeFilter) window.resetTreeFilter();")
        if hasattr(self, "list_stand_trees"):
            self.list_stand_trees.blockSignals(True)
            for i in range(self.list_stand_trees.count()):
                self.list_stand_trees.item(i).setCheckState(Qt.CheckState.Checked)
            self.list_stand_trees.blockSignals(False)
        self.status_bar.showMessage("Stand filter reset — all stand trees restored.", 4000)

    def on_edit_applied(self, data: dict):
        count = data.get("modified_count", 0)
        action = data.get("action")
        self.lbl_save_status.setText("Status: <span style='color:#f59e0b;'>Unsaved Changes</span>")
        self.status_bar.showMessage(f"Applied '{action}' to {count:,} points.")

    def on_edit_staged(self, data: dict):
        self.refresh_staged_edits_table()

    def on_edit_removed(self, data: dict):
        self.refresh_staged_edits_table()

    def on_edits_cleared(self, data: dict):
        self.refresh_staged_edits_table()

    def apply_assign_itc(self):
        itc_val = self.spin_itc.value()

        sel = self.manager.current_selection
        if sel and sel.get("coords") and len(sel.get("coords")) >= 3:
            coords = sel.get("coords", [])
            points_3d = sel.get("points_3d", [])
            edit = {
                "type": "polygon",
                "coords": coords,
                "points_3d": points_3d,
                "action": "assign_itc",
                "value": itc_val,
                "label": f"Tree #{itc_val}",
                "color": "#10b981"
            }
            staged = self.manager.add_staged_edit(edit)
            self._run_js(f"window.addStagedVisualPolygon({json.dumps(staged)});")
            self._run_js("window.clearSelection(false);")
            self.spin_itc.setValue(itc_val + 1)
            self.refresh_staged_edits_table()
            self.status_bar.showMessage(f"Staged Tree #{itc_val} ({len(coords)} vertices).")
            return

        if self.manager.las_data and len(self.manager.selected_indices) > 0:
            count = self.manager.assign_itc(itc_val)
            self.on_edit_applied({"action": f"assign_itc({itc_val})", "modified_count": count})
            QMessageBox.information(self, "Success", f"Assigned Tree ID (ITC) {itc_val} to {count:,} points.")
            return

        QMessageBox.information(
            self,
            "No Active Polygon",
            "Please use the Polygon Select tool in the top bar to trace a tree crown first."
        )

    def apply_mark_noise(self):
        sel = self.manager.current_selection
        if sel and sel.get("coords") and len(sel.get("coords")) >= 3:
            coords = sel.get("coords", [])
            points_3d = sel.get("points_3d", [])
            edit = {
                "type": "polygon",
                "coords": coords,
                "points_3d": points_3d,
                "action": "mark_noise",
                "value": 9999,
                "label": "Noise (7)",
                "color": "#ef4444"
            }
            staged = self.manager.add_staged_edit(edit)
            self._run_js(f"window.addStagedVisualPolygon({json.dumps(staged)});")
            self._run_js("window.clearSelection(false);")
            self.refresh_staged_edits_table()
            self.status_bar.showMessage(f"Staged Noise region ({len(coords)} vertices).")
            return

        if self.manager.las_data and len(self.manager.selected_indices) > 0:
            count = self.manager.mark_as_noise(noise_itc=9999, class_val=7)
            self.on_edit_applied({"action": "mark_noise(7, 9999)", "modified_count": count})
            QMessageBox.information(self, "Success", f"Converted {count:,} points to Noise (Class 7).")
            return

        QMessageBox.information(
            self,
            "No Active Polygon",
            "Please use the Polygon Select tool in the top bar to trace a region first."
        )

    def apply_set_classification(self):
        class_val = self.combo_class.currentData()
        class_name = self.combo_class.currentText()

        sel = self.manager.current_selection
        if sel and sel.get("coords") and len(sel.get("coords")) >= 3:
            coords = sel.get("coords", [])
            points_3d = sel.get("points_3d", [])
            edit = {
                "type": "polygon",
                "coords": coords,
                "points_3d": points_3d,
                "action": "set_classification",
                "value": class_val,
                "label": f"Class {class_val}",
                "color": "#3b82f6"
            }
            staged = self.manager.add_staged_edit(edit)
            self._run_js(f"window.addStagedVisualPolygon({json.dumps(staged)});")
            self._run_js("window.clearSelection(false);")
            self.refresh_staged_edits_table()
            self.status_bar.showMessage(f"Staged Class {class_val} ({class_name}) for {len(coords)} vertices.")
            return

        if self.manager.las_data and len(self.manager.selected_indices) > 0:
            count = self.manager.set_classification(class_val)
            self.on_edit_applied({"action": f"set_class({class_val})", "modified_count": count})
            QMessageBox.information(self, "Success", f"Updated classification to {class_val} for {count:,} points.")
            return

        QMessageBox.information(
            self,
            "No Active Polygon",
            "Please use the Polygon Select tool in the top bar to trace a region first."
        )

    def apply_delete_selection(self):
        if len(self.manager.selected_indices) == 0:
            QMessageBox.information(self, "No Selection", "No points are currently selected in memory.")
            return

        reply = QMessageBox.question(
            self,
            "Delete Points",
            f"Are you sure you want to delete {len(self.manager.selected_indices):,} points from this cloud?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            count = self.manager.delete_selected_points()
            self.on_edit_applied({"action": "delete_points", "modified_count": count})
            self.lbl_sel_count.setText("Selection: None")
            self._run_js("window.clearSelection(false);")

    def clear_selection(self):
        self.manager.current_selection = None
        self._run_js("window.clearSelection(true);")
        self.lbl_sel_count.setText("Selection: None")
        self.lbl_sel_classes.setText("Classes: -")
        self.lbl_sel_itc.setText("ITC IDs: -")
        if hasattr(self, "lbl_layer_sel_info"):
            self.lbl_layer_sel_info.setText("Selection: None")

    # -------------------------------------------------------------------------
    # Staged Edits Table & Removal Actions
    # -------------------------------------------------------------------------
    def _snapshot_staged(self, staged: list):
        """Persist the staged registry into the workspace database so the
        sidebar table is still there the next time this master is opened."""
        ws = getattr(self, "workspace", None)
        if ws is None:
            return
        try:
            ws.save_staged(staged)
        except Exception as e:
            print(f"[MainWindow] Could not snapshot staged edits: {e}")

    def refresh_staged_edits_table(self):
        staged = self.manager.get_staged_edits()
        count = len(staged)
        self._snapshot_staged(staged)

        self.lbl_staged_count.setText(f"Staged Edits: {count} (Ready to Commit)")
        if count > 0:
            self.lbl_save_status.setText(f"Status: <span style='color:#f59e0b;'>{count} Uncommitted Edits</span>")
        else:
            self.lbl_save_status.setText("Status: <span style='color:#10b981;'>Ready</span>")

        self.table_staged.setRowCount(count)
        for row, edit in enumerate(staged):
            edit_id = edit.get("id")
            label_text = edit.get("label", f"Edit #{row+1}")
            action_text = f"{edit.get('action')} ({edit.get('value')})" if "value" in edit else edit.get("action")
            coords_len = len(edit.get("coords", []))
            if edit.get("committed_octree"):
                type_text = "Octree Patched"
            elif edit.get("type") == "polygon":
                type_text = f"Poly ({coords_len} pts)"
            else:
                type_text = edit.get("type")

            item_lbl = QTableWidgetItem(label_text)
            item_act = QTableWidgetItem(action_text)
            item_type = QTableWidgetItem(type_text)

            if edit.get("committed_octree"):
                item_lbl.setForeground(QColor("#38bdf8"))
                item_act.setForeground(QColor("#38bdf8"))
                item_type.setForeground(QColor("#10b981"))

            self.table_staged.setItem(row, 0, item_lbl)
            self.table_staged.setItem(row, 1, item_act)
            self.table_staged.setItem(row, 2, item_type)

            btn_del = QPushButton("X")
            btn_del.setStyleSheet("""
                QPushButton {
                    background-color: transparent;
                    border: none;
                    color: #ef4444;
                    font-weight: bold;
                    font-size: 11px;
                }
                QPushButton:hover {
                    color: #f87171;
                    background-color: rgba(239, 68, 68, 0.2);
                    border-radius: 3px;
                }
            """)
            btn_del.clicked.connect(lambda checked, eid=edit_id: self.remove_single_staged_edit(eid))
            self.table_staged.setCellWidget(row, 3, btn_del)

        # 2. Update Layer Manager Tab's Staged Overlays Table & Counter
        if hasattr(self, "lbl_layer_staged_count"):
            self.lbl_layer_staged_count.setText(f"{count} staged edits (ready to commit)")

        if hasattr(self, "table_layer_staged"):
            self.table_layer_staged.setRowCount(count)
            for row, edit in enumerate(staged):
                edit_id = edit.get("id")
                label_text = edit.get("label", f"Edit #{row+1}")
                action_text = f"{edit.get('action')} ({edit.get('value')})" if "value" in edit else edit.get("action")
                is_visible = edit.get("visible", True)
                color_hex = edit.get("color", "#10b981")

                # Column 0: Visibility Checkbox
                chk_container = QWidget()
                chk_lay = QHBoxLayout(chk_container)
                chk_lay.setContentsMargins(0, 0, 0, 0)
                chk_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
                chk = QCheckBox()
                chk.setChecked(is_visible)
                chk.toggled.connect(lambda state, eid=edit_id: self.toggle_single_staged_visibility(eid, state))
                chk_lay.addWidget(chk)
                self.table_layer_staged.setCellWidget(row, 0, chk_container)

                # Column 1: Color Swatch + Label
                pix = QPixmap(10, 10)
                pix.fill(QColor(color_hex))
                item_label = QTableWidgetItem(QIcon(pix), label_text)
                if edit.get("committed_octree"):
                    item_label.setForeground(QColor("#38bdf8"))
                self.table_layer_staged.setItem(row, 1, item_label)

                # Column 2: Action
                item_act = QTableWidgetItem(action_text)
                self.table_layer_staged.setItem(row, 2, item_act)

                # Column 3: Delete Button
                btn_del_lm = QPushButton("X")
                btn_del_lm.setStyleSheet("""
                    QPushButton {
                        background-color: transparent;
                        border: none;
                        color: #ef4444;
                        font-weight: bold;
                        font-size: 11px;
                    }
                    QPushButton:hover {
                        color: #f87171;
                        background-color: rgba(239, 68, 68, 0.2);
                        border-radius: 3px;
                    }
                """)
                btn_del_lm.clicked.connect(lambda checked, eid=edit_id: self.remove_single_staged_edit(eid))
                self.table_layer_staged.setCellWidget(row, 3, btn_del_lm)

    def remove_single_staged_edit(self, edit_id: str):
        edit = next((e for e in self.manager.staged_edits if e.get("id") == edit_id), None)
        if edit and edit.get("committed_octree"):
            potree_dir = getattr(self, "current_potree_dir", None)
            reply = QMessageBox.question(
                self,
                "Revert Octree Edit?",
                f"This edit was already committed to the active Potree Octree in-place:\n\n"
                f"• {edit.get('label', edit_id)}\n\n"
                "Would you like to revert this edit in the Potree Octree now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes
            )
            if reply == QMessageBox.StandardButton.Cancel:
                return
            if reply == QMessageBox.StandardButton.Yes:
                if potree_dir and os.path.isdir(potree_dir):
                    try:
                        self.manager.revert_potree_octree(potree_dir, edit)
                        db_id = edit.get("db_edit_id")
                        target_itc = edit.get("target_itc")
                        if db_id:
                            self.settings_store.mark_edit_reverted(db_id)
                        if target_itc:
                            self.settings_store.revert_tree_edits_by_parent_itc(target_itc)
                            self.manager.clear_tree_cache(target_itc)
                            self._run_js(f"if (window.invalidateTreeCache) window.invalidateTreeCache({target_itc});")
                            for a_id in edit.get("id_mapping", {}).values():
                                self.manager.clear_tree_cache(int(a_id))
                                self._run_js(f"if (window.invalidateTreeCache) window.invalidateTreeCache({int(a_id)});")
                            self.manager.sync_tree_edits_from_db(self.settings_store)
                        if target_itc:
                            # reload first, tree camera second — one awaited
                            # script (the old order let zoomTo overwrite it).
                            self._run_js(
                                "(async () => { await window.reloadCurrentPointCloud();"
                                f" window.viewTreeById({target_itc}); }})();")
                        else:
                            self._run_js("window.reloadCurrentPointCloud();")
                        self.status_bar.showMessage(f"Reverted octree edit for Tree #{target_itc}", 6000)
                    except Exception as e:
                        QMessageBox.critical(self, "Revert Failed", f"Failed to revert octree edit:\n\n{e}")
                        return

        self.manager.remove_staged_edit(edit_id)
        self._run_js(f"window.removeStagedVisualPolygon({json.dumps(str(edit_id))});")
        self.refresh_staged_edits_table()
        self.status_bar.showMessage(f"Removed staged edit: {edit_id}")

    def clear_all_staged_edits(self):
        self.manager.clear_staged_edits()
        self._run_js("window.clearAllStagedVisuals();")
        self.refresh_staged_edits_table()
        self.status_bar.showMessage("Cleared all staged edits.")

    # -------------------------------------------------------------------------
    # High-Performance Deferred Commit Operation
    # -------------------------------------------------------------------------
    def commit_staged_edits_action(self):
        """Execute high-performance deferred commit in a background thread."""
        if not self.manager.staged_edits:
            QMessageBox.information(
                self,
                "No Staged Edits",
                "There are no staged edits to commit.\n\n"
                "Trace tree crowns or noise regions with the polygon tool, "
                "then click 'Stage Tree ID' or 'Stage Noise'."
            )
            return

        if not self.current_las_path or not os.path.exists(self.current_las_path):
            file_path = self._pick_file(
                "Select Source LAS/LAZ File to Commit Edits Into",
                "",
                "LAS/LAZ Files (*.las *.laz);;All Files (*)"
            )
            if not file_path:
                return
            self.current_las_path = file_path

        ws = getattr(self, "workspace", None)
        base, ext = os.path.splitext(self.current_las_path)
        # One cumulative cloud per master: commits stack onto committed.laz
        # instead of each restarting from the master file.
        default_out = ws.committed_laz if ws else f"{base}_edited{ext}"
        save_path = self._save_file(
            "Save Committed Point Cloud",
            default_out,
            "LAZ Files (*.laz);;LAS Files (*.las);;All Files (*)"
        )
        if not save_path:
            return

        input_path = self.current_las_path
        stacking = bool(ws) and os.path.abspath(save_path) == os.path.abspath(ws.committed_laz)
        if stacking and ws.has_committed:
            input_path = ws.committed_laz

        total_pts = self.manager.header_info.get("total_points", 100) if self.manager.header_info else 100
        self.commit_dialog = QProgressDialog("Committing staged edits...", "Cancel", 0, total_pts, self)
        self.commit_dialog.setWindowTitle("Committing Point Cloud Edits")
        self.commit_dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self.commit_dialog.setAutoClose(True)
        self.commit_dialog.setAutoReset(False)
        self.commit_dialog.setValue(0)
        self.commit_dialog.show()

        self.commit_worker = CommitWorker(self.manager, input_path, save_path)
        self.commit_worker.progress.connect(self._on_commit_progress)
        self.commit_worker.finished.connect(self._on_commit_finished)
        self.commit_worker.error.connect(self._on_commit_error)
        self.commit_worker.start()

    def _on_commit_progress(self, processed: int, total: int, msg: str):
        if self.commit_dialog:
            self.commit_dialog.setValue(processed)
            self.commit_dialog.setLabelText(msg)
        self.status_bar.showMessage(msg)

    def _on_commit_finished(self, result: dict):
        if self.commit_dialog:
            self.commit_dialog.close()

        count = result.get("edits_count", 0)
        pts = result.get("total_points", 0)
        mod_pts = result.get("modified_points", 0)
        sec = result.get("elapsed_seconds", 0.0)
        out = result.get("output_path", "")

        msg = (
            f"Successfully committed {count} staged edits across {pts:,} points in {sec:.1f}s!\n\n"
            f"Modified points: {mod_pts:,}\n"
            f"Saved output: {out}\n\n"
            f"Would you like to keep the 3D visual outlines visible in the viewport?"
        )
        reply = QMessageBox.question(
            self,
            "Commit Complete",
            msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.No:
            self.clear_all_staged_edits()
        else:
            self.refresh_staged_edits_table()

        # Auto-patch the active Potree 2.0 octree so it stays synchronized with the committed LAS file!
        potree_dir = getattr(self, "current_potree_dir", None)
        committed_edits = result.get("committed_edits", [])
        if potree_dir and os.path.isdir(potree_dir) and committed_edits:
            try:
                self.status_bar.showMessage("Syncing committed edits to active Potree 2.0 octree in place...", 6000)
                oct_res = self.manager.patch_potree_octree(potree_dir, committed_edits)
                print(f"[MainWindow] Auto-patched Potree octree {potree_dir}: {oct_res}")
                # Ensure committed edits are logged to database
                for e in committed_edits:
                    if not e.get("db_edit_id"):
                        try:
                            db_id = self.settings_store.log_edit(
                                edit_type=e.get("type", "edit"),
                                potree_dir=potree_dir,
                                las_path=out,
                                target_itc=e.get("target_itc"),
                                assigned_itcs=list(e.get("id_mapping", {}).values()) if e.get("id_mapping") else None,
                                id_mapping=e.get("id_mapping"),
                                segmented_las_path=e.get("segmented_las"),
                                points_affected=oct_res.get("changed_points", 0),
                                details=e
                            )
                            e["db_edit_id"] = db_id
                        except Exception as log_err:
                            print(f"[MainWindow] Error logging edit: {log_err}")

                    if e.get("type") == "ff3d_split" and e.get("segmented_las"):
                        try:
                            import laspy
                            import numpy as np
                            s_las = laspy.read(e["segmented_las"])
                            extra_d = [d.name for d in s_las.point_format.dimensions]
                            c_arr = np.asarray(s_las.ff3d_tree_id if "ff3d_tree_id" in extra_d else (s_las.tree_id if "tree_id" in extra_d else np.zeros(len(s_las))), dtype=np.int32)
                            is_inc = e.get("is_target_included", e.get("target_itc") is not None)
                            raw_target = e.get("target_itc")
                            p_itc = int(raw_target) if (raw_target is not None and is_inc) else 0
                            id_map = e.get("id_mapping", {})
                            for c_idx, assigned_id in id_map.items():
                                c_int = int(c_idx)
                                a_int = int(assigned_id)
                                pt_cnt = int((c_arr == c_int).sum())
                                parent_val = p_itc if is_inc else a_int
                                self.settings_store.register_tree_edit(a_int, parent_val, c_int, e.get("db_edit_id", 0), e["segmented_las"], pt_cnt)
                                self.manager.register_tree_edit(a_int, parent_val, c_int, e.get("db_edit_id", 0), e["segmented_las"], pt_cnt, id_map)
                        except Exception as tree_err:
                            print(f"[MainWindow] Error registering tree edit on commit: {tree_err}")
                self._run_js("window.reloadCurrentPointCloud();")
            except Exception as pe:
                print(f"[MainWindow] Warning: Failed to patch Potree octree after LAS commit: {pe}")

        ws = getattr(self, "workspace", None)
        if ws is not None and os.path.abspath(out) == os.path.abspath(ws.committed_laz):
            try:
                ws.record_commit(out, count, mod_pts, sec, getattr(self, "current_potree_dir", None))
            except OSError as me:
                print(f"[MainWindow] Could not update workspace manifest: {me}")
            self.lbl_save_status.setText(
                f"Status: <span style='color:#10b981;'>Committed · workspace up to date</span>")
            self.status_bar.showMessage(
                f"Committed {count} edits ({mod_pts:,} points) onto {os.path.basename(out)} "
                f"· next commit continues from it")
            return

        self.lbl_save_status.setText(f"Status: <span style='color:#10b981;'>Committed to {os.path.basename(out)}</span>")
        self.status_bar.showMessage(f"Committed {count} edits in {sec:.1f}s. Saved: {os.path.basename(out)}")

    def _on_commit_error(self, err_msg: str):
        if self.commit_dialog:
            self.commit_dialog.close()
        QMessageBox.critical(self, "Commit Failed", f"An error occurred while committing staged edits:\n\n{err_msg}")
        self.status_bar.showMessage(f"Commit error: {err_msg}")

    def save_modified_las(self):
        """In-memory save fallback."""
        if not self.manager.las_data:
            self.commit_staged_edits_action()
            return

        default_name = os.path.splitext(self.current_las_path or "edited_cloud.las")[0] + "_edited.las"
        save_path = self._save_file(
            "Save Modified Point Cloud",
            default_name,
            "LAS Files (*.las);;LAZ Files (*.laz)"
        )
        if not save_path:
            return

        try:
            self.manager.save_las(save_path)
            self.lbl_save_status.setText("Status: <span style='color:#10b981;'>All changes saved</span>")
            QMessageBox.information(self, "Saved", f"Point cloud successfully saved to:\n{save_path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))

    # -------------------------------------------------------------------------
    # Render & Visual Settings Actions
    # -------------------------------------------------------------------------
    # Viewer JS Bridge (queued until the page is live)
    # -------------------------------------------------------------------------
    def _on_page_load_finished(self, ok: bool):
        self._page_ready = bool(ok)
        if ok and self._js_queue:
            for script, callback in self._js_queue:
                if callback is None:
                    self.web_view.page().runJavaScript(script)
                else:
                    self.web_view.page().runJavaScript(script, callback)
            self._js_queue = []
        if ok and not self._settings_applied:
            self._settings_applied = True
            self._apply_loaded_settings()

    # -------------------------------------------------------------------------
    # Settings Persistence (SQLite)
    # -------------------------------------------------------------------------
    def _collect_settings(self) -> dict:
        """Snapshot every persisted viewer setting from the ribbon widgets."""
        settings = {
            "render_mode": self.ribbon_combo_render_mode.currentData(),
            "shape": self.ribbon_combo_shape.currentData(),
            "sizing": self.ribbon_combo_sizing.currentData(),
            "point_size": self.ribbon_spin_size.value(),
            "splat": self.ribbon_combo_splat.currentData(),
            "budget": self.ribbon_combo_budget.currentData(),
            "node": self.ribbon_combo_node.currentData(),
            "color": self.ribbon_combo_color.currentData(),
            "bg": self.ribbon_combo_bg.currentData(),
            "edl_enabled": self.ribbon_chk_edl.isChecked(),
            "edl_radius": self.ribbon_spin_radius.value(),
            "edl_strength": self.ribbon_spin_strength.value(),
            "edl_opacity": self.ribbon_spin_opacity.value(),
            "seg_mode": self.combo_seg_mode.currentData(),
            "seg_radius": self.spin_seg_radius.value(),
            "seg_step": self.spin_seg_step.value(),
            "seg_score": self.spin_seg_score.value(),
            "seg_workers": self.spin_seg_workers.value(),
            "seg_tile": self.spin_seg_tile.value(),
            "seg_overlap": self.spin_seg_overlap.value(),
            "seg_roi_on": self.chk_seg_roi.isChecked(),
            "seg_xmin": self.spin_seg_xmin.value(),
            "seg_xmax": self.spin_seg_xmax.value(),
            "seg_ymin": self.spin_seg_ymin.value(),
            "seg_ymax": self.spin_seg_ymax.value(),
            "seg_advanced": dict(getattr(self, "_seg_advanced", {})),
            "console_open": self.console_panel.isVisible(),
            "console_split": list(self.main_vsplitter.sizes()),
        }
        return settings

    def _schedule_save_settings(self, *_):
        self._settings_timer.start()

    def _save_settings(self):
        try:
            self.settings_store.set_many(self._collect_settings())
            self.settings_store.set("geometry",
                                    bytes(self.saveGeometry().toHex().data()).decode())
            # Horizontal splitter sizes are intentionally NOT persisted: the
            # sidebar always opens fully expanded (see _apply_loaded_settings).
        except Exception as e:  # persistence must never break editing
            print(f"[Settings] save failed: {e}")

    def _apply_loaded_settings(self):
        """Restore the persisted settings after the page is live.

        Order matters: the render-mode preset writes the shape/size/budget
        defaults in JS, so it goes first and the individual settings win on top.
        """
        s = self.settings_store

        def set_combo(widget, key):
            val = s.get(key)
            if val is None:
                return
            idx = widget.findData(val)
            if idx >= 0:
                widget.blockSignals(True)
                widget.setCurrentIndex(idx)
                widget.blockSignals(False)

        def set_spin(widget, key):
            val = s.get(key)
            if val is None:
                return
            widget.blockSignals(True)
            if isinstance(widget, QSpinBox):
                widget.setValue(int(float(val)))
            else:
                widget.setValue(float(val))
            widget.blockSignals(False)

        if s.get("render_mode") is not None:
            set_combo(self.ribbon_combo_render_mode, "render_mode")
            self._on_ribbon_render_mode_changed()
        if s.get("shape") is not None:
            set_combo(self.ribbon_combo_shape, "shape")
            self._on_ribbon_shape_changed()
        if s.get("sizing") is not None:
            set_combo(self.ribbon_combo_sizing, "sizing")
            self._on_ribbon_sizing_changed()
        if s.get("point_size") is not None:
            set_spin(self.ribbon_spin_size, "point_size")
            self._on_ribbon_size_spin_changed(self.ribbon_spin_size.value())
        if s.get("splat") is not None:
            set_combo(self.ribbon_combo_splat, "splat")
            self._on_ribbon_splat_changed()
        if s.get("budget") is not None:
            set_combo(self.ribbon_combo_budget, "budget")
            self._on_ribbon_budget_changed()
        if s.get("node") is not None:
            set_combo(self.ribbon_combo_node, "node")
            self.set_min_node_size(self.ribbon_combo_node.currentData())
        if s.get("color") is not None:
            set_combo(self.ribbon_combo_color, "color")
            self._on_ribbon_color_changed()
        if s.get("bg") is not None:
            set_combo(self.ribbon_combo_bg, "bg")
            self._on_ribbon_bg_changed()
        edl = s.get("edl_enabled")
        if edl is not None:
            self.ribbon_chk_edl.blockSignals(True)
            self.ribbon_chk_edl.setChecked(bool(edl))
            self.ribbon_chk_edl.blockSignals(False)
            self.set_edl_enabled(bool(edl))
        for widget, key, setter in (
                (self.ribbon_spin_radius, "edl_radius", self.set_edl_radius),
                (self.ribbon_spin_strength, "edl_strength", self.set_edl_strength),
                (self.ribbon_spin_opacity, "edl_opacity", self.set_edl_opacity)):
            if s.get(key) is not None:
                set_spin(widget, key)
                setter(widget.value())

        # ForestFormer3D pipeline parameters (Segmentation tab)
        set_combo(self.combo_seg_mode, "seg_mode")
        for widget, key in ((self.spin_seg_radius, "seg_radius"),
                            (self.spin_seg_step, "seg_step"),
                            (self.spin_seg_score, "seg_score"),
                            (self.spin_seg_workers, "seg_workers"),
                            (self.spin_seg_tile, "seg_tile"),
                            (self.spin_seg_overlap, "seg_overlap"),
                            (self.spin_seg_xmin, "seg_xmin"),
                            (self.spin_seg_xmax, "seg_xmax"),
                            (self.spin_seg_ymin, "seg_ymin"),
                            (self.spin_seg_ymax, "seg_ymax")):
            set_spin(widget, key)
        roi_on = s.get("seg_roi_on")
        if roi_on is not None:
            self.chk_seg_roi.blockSignals(True)
            self.chk_seg_roi.setChecked(bool(roi_on))
            self.chk_seg_roi.blockSignals(False)
            self._on_seg_roi_toggled(bool(roi_on))
        adv = s.get("seg_advanced")
        if isinstance(adv, dict):
            self._seg_advanced = dict(adv)

        # Console drawer: remembered height and open/collapsed state.
        split = s.get("console_split")
        if isinstance(split, (list, tuple)) and len(split) == 2 and sum(split) > 0:
            self.main_vsplitter.setSizes([int(v) for v in split])
        console_open = s.get("console_open")
        if console_open is not None:
            self._set_console_open(bool(console_open))

        geometry = s.get("geometry")
        if geometry:
            self.restoreGeometry(QByteArray.fromHex(geometry.encode()))
        # The sidebar always opens FULLY EXPANDED at its maximum width. It can
        # still be dragged within its 340-450 px range during the session; that
        # choice is no longer persisted. (Older builds stored it under the
        # "splitter" key - deliberately ignored here.)
        #
        # The splitter holds three panes: main sidebar, 3D viewport, review panel.
        # Passing only two sizes would leave the third (review panel) at zero width,
        # which is invisible and looks like the feature is missing -- always give
        # every pane a size.
        sidebar = self.splitter.widget(0)
        full = sidebar.maximumWidth()
        total = sum(self.splitter.sizes()) or self.width()
        review = getattr(self, "review_panel", None)
        review_w = review.maximumWidth() if review is not None else 0
        # Keep the review panel at its preferred width and give the viewport the rest.
        self.splitter.setSizes([full, max(total - full - review_w, 400), review_w])

    def _wire_settings_persistence(self):
        """Every ribbon setting change schedules a debounced save."""
        for combo in (self.ribbon_combo_shape, self.ribbon_combo_sizing,
                      self.ribbon_combo_splat, self.ribbon_combo_budget,
                      self.ribbon_combo_node, self.ribbon_combo_color,
                      self.ribbon_combo_bg, self.ribbon_combo_render_mode):
            combo.currentIndexChanged.connect(self._schedule_save_settings)
        for spin in (self.ribbon_spin_size, self.ribbon_spin_radius,
                     self.ribbon_spin_strength, self.ribbon_spin_opacity):
            spin.valueChanged.connect(self._schedule_save_settings)
        self.ribbon_slider_size.valueChanged.connect(self._schedule_save_settings)
        self.ribbon_chk_edl.toggled.connect(self._schedule_save_settings)

    def closeEvent(self, event):
        # Final flush so a change made <450 ms before closing is not lost.
        self._save_settings()
        # ForestFormer3D runs in its own interpreter, so a pass started seconds
        # before quitting keeps the CUDA child — and the GPU — alive after the
        # window is gone. Cancel the pass, then stop the child.
        self._seg_closing = True
        self._seg_timer.stop()
        worker = getattr(self, "seg_worker", None)
        running = worker is not None and worker.isRunning()
        if running:
            self.log_console("FF3D", "Window closing — cancelling the running "
                                     "ForestFormer3D pass", level="warning")
        try:
            from ff3d_module import shutdown as ff3d_shutdown
            ff3d_shutdown()          # closing the pipe unblocks the pending read
        except Exception:
            pass
        if running:
            worker.wait(5000)
        crown_w = getattr(self, "crown_worker", None)
        if crown_w is not None and crown_w.isRunning():
            crown_w.stop()
            crown_w.wait(3000)
        # Commit + trunk-reconstruction workers: never destroy a running
        # QThread ("QThread: Destroyed while thread is still running" aborts
        # the process and can leave a half-written committed.laz behind).
        for attr in ("commit_worker", "_trunk_fit_worker", "_circle_worker"):
            w = getattr(self, attr, None)
            if w is not None and w.isRunning():
                if hasattr(w, "stop"):
                    w.stop()
                w.requestInterruption()
                if not w.wait(5000):
                    self.log_console("LIFECYCLE",
                                     f"{attr} still running after 5 s — quitting "
                                     "may truncate its output file", level="warning")
        self.settings_store.close()
        super().closeEvent(event)

    def _run_js(self, script: str, callback=None):
        """Run JS in the viewer page, queueing it while the page is still loading.

        web/app.js is a type=module script, so its window.* API surface only
        exists after loadFinished; calling the setters — and the reader calls
        that pass callbacks — earlier silently drops the requested value.
        """
        if self._page_ready:
            if callback is None:
                self.web_view.page().runJavaScript(script)
            else:
                self.web_view.page().runJavaScript(script, callback)
        else:
            self._js_queue.append((script, callback))

    def set_point_shape(self, shape: str):
        self._run_js(f"window.setPointShape('{shape}');")

    def set_point_size_type(self, stype: str):
        self._run_js(f"window.setPointSizeType('{stype}');")

    def set_point_size(self, size: float):
        self._run_js(f"window.setPointSize({size:.2f});")

    def set_splat_quality(self, quality: str):
        self._run_js(f"window.setSplatQuality('{quality}');")

    def set_edl_enabled(self, enabled: bool):
        val = "true" if enabled else "false"
        self._run_js(f"window.setEDLEnabled({val});")

    def set_edl_radius(self, radius: float):
        self._run_js(f"window.setEDLRadius({radius:.1f});")

    def set_edl_strength(self, strength: float):
        self._run_js(f"window.setEDLStrength({strength:.1f});")

    def set_point_budget(self, budget: int):
        self._run_js(f"window.setPointBudget({budget});")

    def set_color_mode(self, mode: str):
        self._run_js(f"window.setColorAttribute('{mode}');")

    def toggle_in_viewport_settings(self):
        self._run_js("window.toggleSettingsMenu();")

    def set_edl_opacity(self, opacity: float):
        self._run_js(f"window.setEDLOpacity({opacity:.2f});")

    def set_min_node_size(self, size: int):
        self._run_js(f"window.setMinNodeSize({size});")

    def set_background(self, bg: str):
        self._run_js(f"window.setBackground('{bg}');")

    # -------------------------------------------------------------------------
    # Top Tabbed Ribbon Bar
    # -------------------------------------------------------------------------
    def create_ribbon_bar(self) -> QWidget:
        ribbon_container = QWidget()
        ribbon_container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        ribbon_container.setFixedHeight(134)
        v_main = QVBoxLayout(ribbon_container)
        v_main.setContentsMargins(0, 6, 0, 6)
        v_main.setSpacing(0)

        # Top Row: Category Tabs (File, Point, Settings)
        category_bar = QFrame()
        category_bar.setObjectName("ribbonCategoryBar")
        category_bar.setFixedHeight(30)
        h_tabs = QHBoxLayout(category_bar)
        h_tabs.setContentsMargins(8, 0, 8, 0)
        h_tabs.setSpacing(2)

        self.ribbon_tab_group = QButtonGroup(self)
        self.ribbon_tab_group.setExclusive(True)

        self.btn_tab_file = QPushButton("File")
        self.btn_tab_file.setCheckable(True)
        self.btn_tab_file.setProperty("class", "ribbonCategoryTab")

        # Labelled "Appearance": this page is the look of the cloud (shape, size, colour,
        # LOD/EDL), not point editing. The attribute/block id stay `btn_tab_point` / 1.
        self.btn_tab_point = QPushButton("Appearance")
        self.btn_tab_point.setCheckable(True)
        self.btn_tab_point.setChecked(True)
        self.btn_tab_point.setProperty("class", "ribbonCategoryTab")

        self.btn_tab_layers = QPushButton("Layers")
        self.btn_tab_layers.setCheckable(True)
        self.btn_tab_layers.setProperty("class", "ribbonCategoryTab")

        self.btn_tab_settings = QPushButton("Settings")
        self.btn_tab_settings.setCheckable(True)
        self.btn_tab_settings.setProperty("class", "ribbonCategoryTab")

        # Stand Filter category (active only while the Forestry sidebar tab is open)
        self.btn_tab_filter = QPushButton("Filter")
        self.btn_tab_filter.setCheckable(True)
        self.btn_tab_filter.setProperty("class", "ribbonCategoryTab")
        self.btn_tab_filter.setVisible(False)  # Shown only while the Forestry sidebar tab is open

        # AI category (active only while the Forestry sidebar tab is open, like Filter)
        self.btn_tab_ai = QPushButton("AI")
        self.btn_tab_ai.setCheckable(True)
        self.btn_tab_ai.setProperty("class", "ribbonCategoryTab")
        self.btn_tab_ai.setVisible(False)  # Shown only while the Forestry sidebar tab is open

        # Full-pipeline ForestFormer3D runs on any point cloud (always available)
        self.btn_tab_segmentation = QPushButton("Segmentation")
        self.btn_tab_segmentation.setCheckable(True)
        self.btn_tab_segmentation.setProperty("class", "ribbonCategoryTab")

        # Crown Extraction category (uses semantic_pred + segmentation tree IDs)
        self.btn_tab_crown = QPushButton("Crown")
        self.btn_tab_crown.setCheckable(True)
        self.btn_tab_crown.setProperty("class", "ribbonCategoryTab")

        self.ribbon_tab_group.addButton(self.btn_tab_file, 0)
        self.ribbon_tab_group.addButton(self.btn_tab_point, 1)
        self.ribbon_tab_group.addButton(self.btn_tab_layers, 2)
        self.ribbon_tab_group.addButton(self.btn_tab_settings, 3)
        self.ribbon_tab_group.addButton(self.btn_tab_filter, 4)
        self.ribbon_tab_group.addButton(self.btn_tab_ai, 5)
        self.ribbon_tab_group.addButton(self.btn_tab_segmentation, 6)
        self.ribbon_tab_group.addButton(self.btn_tab_crown, 7)

        h_tabs.addWidget(self.btn_tab_file)
        h_tabs.addWidget(self.btn_tab_point)
        h_tabs.addWidget(self.btn_tab_layers)
        # Filter and AI sit next to the editing tabs; Settings is pushed to the far
        # right corner of the bar so it reads as app-wide configuration, apart from
        # the per-dataset tools.
        h_tabs.addWidget(self.btn_tab_filter)
        h_tabs.addWidget(self.btn_tab_ai)
        h_tabs.addWidget(self.btn_tab_segmentation)
        h_tabs.addWidget(self.btn_tab_crown)
        h_tabs.addStretch()
        h_tabs.addWidget(self.btn_tab_settings)

        v_main.addWidget(category_bar)

        # Bottom Row: QStackedWidget switching pages based on active tab
        self.ribbon_stack = QStackedWidget()
        self.ribbon_stack.setObjectName("ribbonStack")
        self.ribbon_stack.setFixedHeight(92)

        page_file = self._create_ribbon_file_page()
        page_point = self._create_ribbon_point_page()
        page_layers = self._create_ribbon_layers_page()
        page_settings = self._create_ribbon_settings_page()
        page_filter = self._create_ribbon_filter_page()
        page_ai = self._create_ribbon_ai_page()
        page_segmentation = self._create_ribbon_segmentation_page()
        page_crown = self._create_ribbon_crown_page()

        self.ribbon_stack.addWidget(page_file)       # Index 0
        self.ribbon_stack.addWidget(page_point)      # Index 1
        self.ribbon_stack.addWidget(page_layers)     # Index 2
        self.ribbon_stack.addWidget(page_settings)   # Index 3
        self.ribbon_stack.addWidget(page_filter)     # Index 4 (Stand Filter)
        self.ribbon_stack.addWidget(page_ai)         # Index 5 (Touch-up: single-cloud AI)
        self.ribbon_stack.addWidget(page_segmentation)  # Index 6 (Full ForestFormer3D pipeline)
        self.ribbon_stack.addWidget(page_crown)      # Index 7 (Semantic Crown Extraction)

        self.ribbon_tab_group.idClicked.connect(self._on_ribbon_category_clicked)
        self.ribbon_stack.setCurrentIndex(1)

        v_main.addWidget(self.ribbon_stack)
        return ribbon_container

    # Category 1: File Page
    def _create_ribbon_file_page(self) -> QWidget:
        page = QFrame()
        page.setFixedHeight(92)
        h_layout = QHBoxLayout(page)
        h_layout.setContentsMargins(8, 6, 8, 6)
        h_layout.setSpacing(8)

        # Open Group
        grp_open = QFrame()
        grp_open.setProperty("class", "ribbonGroup")
        v_open = QVBoxLayout(grp_open)
        v_open.setContentsMargins(10, 7, 10, 7)
        v_open.setSpacing(3)

        h_open_btns = QHBoxLayout()
        h_open_btns.setSpacing(4)
        btn_open_potree = QPushButton("Open Potree...")
        btn_open_potree.setProperty("class", "ribbonToolBtn")
        btn_open_potree.clicked.connect(self.open_potree_file)

        btn_open_las = QPushButton("Open LAS/LAZ...")
        btn_open_las.setProperty("class", "ribbonToolBtn")
        btn_open_las.clicked.connect(self.open_las_file)

        btn_convert_las = QPushButton("Convert LAS...")
        btn_convert_las.setProperty("class", "ribbonToolBtn")
        btn_convert_las.setToolTip("Convert a LAS/LAZ file into Potree octree with real-time logs and stats")
        btn_convert_las.clicked.connect(self.convert_las_action)

        btn_open_folder = QPushButton("Open Folder...")
        btn_open_folder.setProperty("class", "ribbonToolBtn")
        btn_open_folder.clicked.connect(self.open_folder_dialog)

        h_open_btns.addWidget(btn_open_potree)
        h_open_btns.addWidget(btn_open_las)
        h_open_btns.addWidget(btn_convert_las)
        h_open_btns.addWidget(btn_open_folder)
        v_open.addLayout(h_open_btns)

        lbl_open = QLabel("OPEN")
        lbl_open.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_open.setProperty("class", "ribbonTitle")
        v_open.addWidget(lbl_open)
        h_layout.addWidget(grp_open)

        h_layout.addStretch()
        return page

    # Category 2: Point Page
    def _create_ribbon_point_page(self) -> QWidget:
        page = QFrame()
        page.setFixedHeight(92)
        h_layout = QHBoxLayout(page)
        h_layout.setContentsMargins(8, 6, 8, 6)
        h_layout.setSpacing(8)

        # 1. Point Settings Group
        grp_point = QFrame()
        grp_point.setProperty("class", "ribbonGroup")
        v_pt = QVBoxLayout(grp_point)
        v_pt.setContentsMargins(10, 7, 10, 7)
        v_pt.setSpacing(3)

        h_pt_controls = QHBoxLayout()
        h_pt_controls.setSpacing(8)

        # Shape
        v_shape = QVBoxLayout()
        v_shape.setSpacing(1)
        lbl_shape = QLabel("Shape:")
        lbl_shape.setProperty("class", "ribbonLabel")
        self.ribbon_combo_shape = QComboBox()
        self.ribbon_combo_shape.setProperty("class", "ribbonCombo")
        self.ribbon_combo_shape.addItem("Square", "SQUARE")
        self.ribbon_combo_shape.addItem("Circle", "CIRCLE")
        self.ribbon_combo_shape.addItem("Paraboloid (Splat)", "PARABOLOID")
        self.ribbon_combo_shape.currentIndexChanged.connect(self._on_ribbon_shape_changed)
        v_shape.addWidget(lbl_shape)
        v_shape.addWidget(self.ribbon_combo_shape)
        h_pt_controls.addLayout(v_shape)

        # Sizing
        v_sizing = QVBoxLayout()
        v_sizing.setSpacing(1)
        lbl_sizing = QLabel("Sizing:")
        lbl_sizing.setProperty("class", "ribbonLabel")
        self.ribbon_combo_sizing = QComboBox()
        self.ribbon_combo_sizing.setProperty("class", "ribbonCombo")
        self.ribbon_combo_sizing.addItem("Adaptive", "ADAPTIVE")
        self.ribbon_combo_sizing.addItem("Fixed", "FIXED")
        self.ribbon_combo_sizing.addItem("Attenuated", "ATTENUATED")
        self.ribbon_combo_sizing.currentIndexChanged.connect(self._on_ribbon_sizing_changed)
        v_sizing.addWidget(lbl_sizing)
        v_sizing.addWidget(self.ribbon_combo_sizing)
        h_pt_controls.addLayout(v_sizing)

        # Size Slider + SpinBox
        v_size = QVBoxLayout()
        v_size.setSpacing(1)
        lbl_size = QLabel("Size:")
        lbl_size.setProperty("class", "ribbonLabel")

        h_size = QHBoxLayout()
        h_size.setSpacing(4)
        self.ribbon_slider_size = QSlider(Qt.Orientation.Horizontal)
        self.ribbon_slider_size.setRange(1, 40)
        self.ribbon_slider_size.setValue(10)
        self.ribbon_slider_size.setFixedWidth(80)
        self.ribbon_slider_size.valueChanged.connect(self._on_ribbon_size_slider_changed)

        self.ribbon_spin_size = QDoubleSpinBox()
        self.ribbon_spin_size.setProperty("class", "ribbonSpin")
        self.ribbon_spin_size.setRange(0.10, 4.00)
        self.ribbon_spin_size.setSingleStep(0.05)
        self.ribbon_spin_size.setValue(1.00)
        self.ribbon_spin_size.setFixedWidth(60)
        self.ribbon_spin_size.valueChanged.connect(self._on_ribbon_size_spin_changed)

        h_size.addWidget(self.ribbon_slider_size)
        h_size.addWidget(self.ribbon_spin_size)

        v_size.addWidget(lbl_size)
        v_size.addLayout(h_size)
        h_pt_controls.addLayout(v_size)

        v_pt.addLayout(h_pt_controls)
        lbl_title_pt = QLabel("POINT SETTINGS")
        lbl_title_pt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_title_pt.setProperty("class", "ribbonTitle")
        v_pt.addWidget(lbl_title_pt)
        h_layout.addWidget(grp_point)

        # 1b. Color By -- the chooser that used to live only in the sidebar's Point
        # Cloud Layer card (and, before this, on the Settings page of the ribbon).
        grp_color = QFrame()
        grp_color.setProperty("class", "ribbonGroup")
        v_color = QVBoxLayout(grp_color)
        v_color.setContentsMargins(10, 7, 10, 7)
        v_color.setSpacing(3)
        h_color_controls = QHBoxLayout()
        h_color_controls.setSpacing(8)
        v_mode = QVBoxLayout()
        v_mode.setSpacing(1)
        lbl_mode = QLabel("Color By:")
        lbl_mode.setProperty("class", "ribbonLabel")
        self.ribbon_combo_color = QComboBox()
        self.ribbon_combo_color.setProperty("class", "ribbonCombo")
        self.ribbon_combo_color.addItem("RGB / True Color", "rgba")
        self.ribbon_combo_color.addItem("ASPRS Classification", "classification")
        self.ribbon_combo_color.addItem("Elevation", "elevation")
        self.ribbon_combo_color.addItem("Intensity", "intensity")
        self.ribbon_combo_color.addItem("Tree / ITC", "itc")
        self.ribbon_combo_color.currentIndexChanged.connect(self._on_ribbon_color_changed)
        v_mode.addWidget(lbl_mode)
        v_mode.addWidget(self.ribbon_combo_color)
        h_color_controls.addLayout(v_mode)
        v_color.addLayout(h_color_controls)
        lbl_title_color = QLabel("COLOR BY")
        lbl_title_color.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_title_color.setProperty("class", "ribbonTitle")
        v_color.addWidget(lbl_title_color)
        h_layout.addWidget(grp_color)

        # 2. LOD & Quality Group
        grp_lod = QFrame()
        grp_lod.setProperty("class", "ribbonGroup")
        v_lod = QVBoxLayout(grp_lod)
        v_lod.setContentsMargins(10, 7, 10, 7)
        v_lod.setSpacing(3)

        h_lod_controls = QHBoxLayout()
        h_lod_controls.setSpacing(8)

        # Splat Quality
        v_splat = QVBoxLayout()
        v_splat.setSpacing(1)
        lbl_splat = QLabel("Quality:")
        lbl_splat.setProperty("class", "ribbonLabel")
        self.ribbon_combo_splat = QComboBox()
        self.ribbon_combo_splat.setProperty("class", "ribbonCombo")
        self.ribbon_combo_splat.addItem("Standard", "standard")
        self.ribbon_combo_splat.addItem("High Quality (HQ)", "hq")
        self.ribbon_combo_splat.currentIndexChanged.connect(self._on_ribbon_splat_changed)
        v_splat.addWidget(lbl_splat)
        v_splat.addWidget(self.ribbon_combo_splat)
        h_lod_controls.addLayout(v_splat)

        # Point Budget
        v_budget = QVBoxLayout()
        v_budget.setSpacing(1)
        lbl_budget = QLabel("Budget:")
        lbl_budget.setProperty("class", "ribbonLabel")
        self.ribbon_combo_budget = QComboBox()
        self.ribbon_combo_budget.setProperty("class", "ribbonCombo")
        self.ribbon_combo_budget.addItem("1 Million", 1000000)
        self.ribbon_combo_budget.addItem("2.5 Million", 2500000)
        self.ribbon_combo_budget.addItem("5 Million", 5000000)
        self.ribbon_combo_budget.addItem("10 Million", 10000000)
        self.ribbon_combo_budget.addItem("15 Million", 15000000)
        self.ribbon_combo_budget.setCurrentIndex(1)
        self.ribbon_combo_budget.currentIndexChanged.connect(self._on_ribbon_budget_changed)
        v_budget.addWidget(lbl_budget)
        v_budget.addWidget(self.ribbon_combo_budget)
        h_lod_controls.addLayout(v_budget)

        # Min Node Size
        v_node = QVBoxLayout()
        v_node.setSpacing(1)
        lbl_node = QLabel("Min Node:")
        lbl_node.setProperty("class", "ribbonLabel")
        self.ribbon_combo_node = QComboBox()
        self.ribbon_combo_node.setProperty("class", "ribbonCombo")
        self.ribbon_combo_node.addItem("5 px (Dense)", 5)
        self.ribbon_combo_node.addItem("10 px (Default)", 10)
        self.ribbon_combo_node.addItem("15 px", 15)
        self.ribbon_combo_node.addItem("20 px (Fast)", 20)
        self.ribbon_combo_node.setCurrentIndex(1)
        self.ribbon_combo_node.currentIndexChanged.connect(lambda: self.set_min_node_size(self.ribbon_combo_node.currentData()))
        v_node.addWidget(lbl_node)
        v_node.addWidget(self.ribbon_combo_node)
        h_lod_controls.addLayout(v_node)

        v_lod.addLayout(h_lod_controls)
        lbl_title_lod = QLabel("LOD & QUALITY")
        lbl_title_lod.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_title_lod.setProperty("class", "ribbonTitle")
        v_lod.addWidget(lbl_title_lod)
        h_layout.addWidget(grp_lod)

        # 3. Viewport Selection & Staging Tools Group
        grp_tools = QFrame()
        grp_tools.setProperty("class", "ribbonGroup")
        v_tools = QVBoxLayout(grp_tools)
        v_tools.setContentsMargins(10, 7, 10, 7)
        v_tools.setSpacing(3)

        h_tools = QHBoxLayout()
        h_tools.setSpacing(4)

        btn_orbit = QPushButton("Navigate")
        btn_orbit.setProperty("class", "ribbonToolBtn")
        btn_orbit.setCheckable(True)
        btn_orbit.setChecked(True)
        btn_orbit.clicked.connect(lambda checked=False: self.activate_web_tool("nav"))
        self._tool_buttons["nav"] = btn_orbit

        btn_box = QPushButton("Box Select")
        btn_box.setProperty("class", "ribbonToolBtn")
        btn_box.setCheckable(True)
        btn_box.clicked.connect(lambda checked=False: self.activate_web_tool("box"))
        self._tool_buttons["box"] = btn_box

        btn_pick = QPushButton("Pick Point")
        btn_pick.setToolTip("Pick Point (Ctrl+Click on any point to inspect and highlight)")
        btn_pick.setProperty("class", "ribbonToolBtn")
        btn_pick.setCheckable(True)
        btn_pick.clicked.connect(lambda checked=False: self.activate_web_tool("inspect"))
        self._tool_buttons["inspect"] = btn_pick

        btn_measure = QPushButton("Measure")
        btn_measure.setToolTip("Measure 3D distance between points (Ctrl+Click 2 points to measure, double-click or clear to reset)")
        btn_measure.setProperty("class", "ribbonToolBtn")
        btn_measure.setCheckable(True)
        btn_measure.clicked.connect(lambda checked=False: self.activate_web_tool("measure"))
        self.btn_ribbon_measure = btn_measure
        self.chk_ribbon_measure = btn_measure  # Compatibility alias
        self._tool_buttons["measure"] = btn_measure

        btn_commit_ribbon = QPushButton("Commit Edits")
        btn_commit_ribbon.setProperty("class", "ribbonToolBtn")
        btn_commit_ribbon.setObjectName("btnSuccess")
        btn_commit_ribbon.clicked.connect(self.commit_staged_edits_action)

        btn_clear = QPushButton("Clear")
        btn_clear.setProperty("class", "ribbonToolBtn")
        btn_clear.setObjectName("btnDanger")
        btn_clear.clicked.connect(lambda: self.activate_web_tool("clear"))

        h_tools.addWidget(btn_orbit)
        h_tools.addWidget(btn_box)
        h_tools.addWidget(btn_pick)
        h_tools.addWidget(btn_measure)
        h_tools.addWidget(btn_commit_ribbon)
        h_tools.addWidget(btn_clear)

        v_tools.addLayout(h_tools)

        lbl_title_tools = QLabel("SELECTION & EDITING")
        lbl_title_tools.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_title_tools.setProperty("class", "ribbonTitle")
        v_tools.addWidget(lbl_title_tools)
        h_layout.addWidget(grp_tools)

        h_layout.addStretch()
        return page

    # Category 3: Layers Page
    def _create_ribbon_layers_page(self) -> QWidget:
        page = QFrame()
        page.setFixedHeight(92)
        h_layout = QHBoxLayout(page)
        h_layout.setContentsMargins(8, 6, 8, 6)
        h_layout.setSpacing(8)

        # 1. Quick Layer Visibility Toggles Group
        grp_vis = QFrame()
        grp_vis.setProperty("class", "ribbonGroup")
        v_vis = QVBoxLayout(grp_vis)
        v_vis.setContentsMargins(10, 7, 10, 7)
        v_vis.setSpacing(2)

        g_checks = QGridLayout()
        g_checks.setHorizontalSpacing(10)
        g_checks.setVerticalSpacing(2)

        self.ribbon_chk_pc = QCheckBox("Point Cloud")
        self.ribbon_chk_pc.setChecked(True)
        self.ribbon_chk_pc.toggled.connect(self.toggle_pointcloud_layer)
        g_checks.addWidget(self.ribbon_chk_pc, 0, 0)

        self.ribbon_chk_staged = QCheckBox("Staged Overlays")
        self.ribbon_chk_staged.setChecked(True)
        self.ribbon_chk_staged.toggled.connect(self.toggle_staged_layer)
        g_checks.addWidget(self.ribbon_chk_staged, 0, 1)

        self.ribbon_chk_pick = QCheckBox("Pick Reticle")
        self.ribbon_chk_pick.setChecked(True)
        self.ribbon_chk_pick.toggled.connect(self.toggle_pick_layer)
        g_checks.addWidget(self.ribbon_chk_pick, 1, 0)

        self.ribbon_chk_sel = QCheckBox("Boundary")
        self.ribbon_chk_sel.setChecked(True)
        self.ribbon_chk_sel.toggled.connect(self.toggle_sel_layer)
        g_checks.addWidget(self.ribbon_chk_sel, 1, 1)

        v_vis.addLayout(g_checks)
        lbl_title_vis = QLabel("LAYER VISIBILITY")
        lbl_title_vis.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_title_vis.setProperty("class", "ribbonTitle")
        v_vis.addWidget(lbl_title_vis)
        h_layout.addWidget(grp_vis)

        # 2. Master Visibility Actions Group
        grp_master = QFrame()
        grp_master.setProperty("class", "ribbonGroup")
        v_master = QVBoxLayout(grp_master)
        v_master.setContentsMargins(10, 7, 10, 7)
        v_master.setSpacing(3)

        h_master_btns = QHBoxLayout()
        h_master_btns.setSpacing(4)

        btn_show = QPushButton("Show All")
        btn_show.setProperty("class", "ribbonToolBtn")
        btn_show.clicked.connect(self.show_all_layers)

        btn_hide = QPushButton("Hide All")
        btn_hide.setProperty("class", "ribbonToolBtn")
        btn_hide.clicked.connect(self.hide_all_layers)

        h_master_btns.addWidget(btn_show)
        h_master_btns.addWidget(btn_hide)
        v_master.addLayout(h_master_btns)

        lbl_title_master = QLabel("MASTER CONTROLS")
        lbl_title_master.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_title_master.setProperty("class", "ribbonTitle")
        v_master.addWidget(lbl_title_master)
        h_layout.addWidget(grp_master)

        # 3. Sidebar Focus Group
        grp_sidebar = QFrame()
        grp_sidebar.setProperty("class", "ribbonGroup")
        v_sidebar = QVBoxLayout(grp_sidebar)
        v_sidebar.setContentsMargins(10, 7, 10, 7)
        v_sidebar.setSpacing(3)

        btn_focus_lm = QPushButton("Focus Layer Manager")
        btn_focus_lm.setProperty("class", "ribbonToolBtn")
        btn_focus_lm.clicked.connect(lambda: self.sidebar_tabs.setCurrentIndex(0))
        v_sidebar.addWidget(btn_focus_lm)

        lbl_title_sidebar = QLabel("SIDEBAR")
        lbl_title_sidebar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_title_sidebar.setProperty("class", "ribbonTitle")
        v_sidebar.addWidget(lbl_title_sidebar)
        h_layout.addWidget(grp_sidebar)

        h_layout.addStretch()
        return page

    # Category 4: Settings Page
    def _create_ribbon_settings_page(self) -> QWidget:
        page = QFrame()
        page.setFixedHeight(92)
        h_layout = QHBoxLayout(page)
        h_layout.setContentsMargins(8, 6, 8, 6)
        h_layout.setSpacing(8)

        # 1. Lighting (EDL) Group
        grp_edl = QFrame()
        grp_edl.setProperty("class", "ribbonGroup")
        v_edl = QVBoxLayout(grp_edl)
        v_edl.setContentsMargins(10, 7, 10, 7)
        v_edl.setSpacing(3)

        h_edl_controls = QHBoxLayout()
        h_edl_controls.setSpacing(8)

        self.ribbon_chk_edl = QCheckBox("EDL")
        self.ribbon_chk_edl.setChecked(True)
        self.ribbon_chk_edl.toggled.connect(self._on_ribbon_edl_toggled)
        h_edl_controls.addWidget(self.ribbon_chk_edl)

        # Radius
        v_rad = QVBoxLayout()
        v_rad.setSpacing(1)
        lbl_rad = QLabel("Radius:")
        lbl_rad.setProperty("class", "ribbonLabel")
        self.ribbon_spin_radius = QDoubleSpinBox()
        self.ribbon_spin_radius.setProperty("class", "ribbonSpin")
        self.ribbon_spin_radius.setRange(0.5, 4.0)
        self.ribbon_spin_radius.setSingleStep(0.1)
        self.ribbon_spin_radius.setValue(1.4)
        self.ribbon_spin_radius.setSuffix(" px")
        self.ribbon_spin_radius.setFixedWidth(65)
        self.ribbon_spin_radius.valueChanged.connect(self.set_edl_radius)
        v_rad.addWidget(lbl_rad)
        v_rad.addWidget(self.ribbon_spin_radius)
        h_edl_controls.addLayout(v_rad)

        # Strength
        v_str = QVBoxLayout()
        v_str.setSpacing(1)
        lbl_str = QLabel("Strength:")
        lbl_str.setProperty("class", "ribbonLabel")
        self.ribbon_spin_strength = QDoubleSpinBox()
        self.ribbon_spin_strength.setProperty("class", "ribbonSpin")
        self.ribbon_spin_strength.setRange(0.1, 4.0)
        self.ribbon_spin_strength.setSingleStep(0.1)
        self.ribbon_spin_strength.setValue(1.0)
        self.ribbon_spin_strength.setFixedWidth(55)
        self.ribbon_spin_strength.valueChanged.connect(self.set_edl_strength)
        v_str.addWidget(lbl_str)
        v_str.addWidget(self.ribbon_spin_strength)
        h_edl_controls.addLayout(v_str)

        # Opacity
        v_op = QVBoxLayout()
        v_op.setSpacing(1)
        lbl_op = QLabel("Opacity:")
        lbl_op.setProperty("class", "ribbonLabel")
        self.ribbon_spin_opacity = QDoubleSpinBox()
        self.ribbon_spin_opacity.setProperty("class", "ribbonSpin")
        self.ribbon_spin_opacity.setRange(0.1, 1.0)
        self.ribbon_spin_opacity.setSingleStep(0.05)
        self.ribbon_spin_opacity.setValue(1.0)
        self.ribbon_spin_opacity.setFixedWidth(55)
        self.ribbon_spin_opacity.valueChanged.connect(self.set_edl_opacity)
        v_op.addWidget(lbl_op)
        v_op.addWidget(self.ribbon_spin_opacity)
        h_edl_controls.addLayout(v_op)

        v_edl.addLayout(h_edl_controls)
        lbl_title_edl = QLabel("LIGHTING & EDL")
        lbl_title_edl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_title_edl.setProperty("class", "ribbonTitle")
        v_edl.addWidget(lbl_title_edl)
        h_layout.addWidget(grp_edl)

        # 2. Display & Coloring Group
        grp_display = QFrame()
        grp_display.setProperty("class", "ribbonGroup")
        v_display = QVBoxLayout(grp_display)
        v_display.setContentsMargins(10, 7, 10, 7)
        v_display.setSpacing(3)

        h_disp_controls = QHBoxLayout()
        h_disp_controls.setSpacing(8)

        # Background
        v_bg = QVBoxLayout()
        v_bg.setSpacing(1)
        lbl_bg = QLabel("Background:")
        lbl_bg.setProperty("class", "ribbonLabel")
        self.ribbon_combo_bg = QComboBox()
        self.ribbon_combo_bg.setProperty("class", "ribbonCombo")
        self.ribbon_combo_bg.addItem("Black", "black")
        self.ribbon_combo_bg.addItem("Gradient", "gradient")
        self.ribbon_combo_bg.addItem("Skybox", "skybox")
        self.ribbon_combo_bg.addItem("White", "white")
        self.ribbon_combo_bg.currentIndexChanged.connect(self._on_ribbon_bg_changed)
        v_bg.addWidget(lbl_bg)
        v_bg.addWidget(self.ribbon_combo_bg)
        # Render Mode: one switch for the whole scene's look.  Performance keeps the
        # shipped point settings, Quality goes to round splats, smaller size, HQ splat
        # and the top budget; Balanced sits between them.
        v_render_mode = QVBoxLayout()
        v_render_mode.setSpacing(1)
        lbl_render_mode = QLabel("Render Mode:")
        lbl_render_mode.setProperty("class", "ribbonLabel")
        self.ribbon_combo_render_mode = QComboBox()
        self.ribbon_combo_render_mode.setProperty("class", "ribbonCombo")
        for label, value in (("Performance", "performance"),
                             ("Balanced", "balanced"),
                             ("Quality", "quality")):
            self.ribbon_combo_render_mode.addItem(label, value)
        self.ribbon_combo_render_mode.currentIndexChanged.connect(
            self._on_ribbon_render_mode_changed)
        v_render_mode.addWidget(lbl_render_mode)
        v_render_mode.addWidget(self.ribbon_combo_render_mode)
        h_disp_controls.addLayout(v_render_mode)

        h_disp_controls.addLayout(v_bg)

        v_display.addLayout(h_disp_controls)
        lbl_title_disp = QLabel("DISPLAY & COLORS")
        lbl_title_disp.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_title_disp.setProperty("class", "ribbonTitle")
        v_display.addWidget(lbl_title_disp)
        h_layout.addWidget(grp_display)

        h_layout.addStretch()
        return page

    # Category 5: Stand Filter Page (shown under the ribbon "Filter" menu)
    def _create_ribbon_filter_page(self) -> QWidget:
        page = QFrame()
        page.setFixedHeight(92)
        h_layout = QHBoxLayout(page)
        h_layout.setContentsMargins(8, 6, 8, 6)
        h_layout.setSpacing(8)

        # --- Group 1: Stand Filter (mode toggle + apply/reset, moved from the tab row)
        grp_filter = QFrame()
        grp_filter.setProperty("class", "ribbonGroup")
        grp_filter.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        v_filter_grp = QVBoxLayout(grp_filter)
        v_filter_grp.setContentsMargins(10, 7, 10, 7)
        v_filter_grp.setSpacing(3)

        self.bar_stand_filter = QFrame()
        h_sfb = QHBoxLayout(self.bar_stand_filter)
        h_sfb.setContentsMargins(0, 0, 0, 0)
        h_sfb.setSpacing(6)

        # Info label kept alive for status updates, but not shown in the ribbon
        self.lbl_top_stand_info = QLabel("Stand: Tree #- (0 neighbors)")

        # Mode toggle (moved here from the Forestry sidebar group)
        self.btn_tree_filter_mode = QPushButton("Filter Mode")
        self.btn_tree_filter_mode.setCheckable(True)
        self.btn_tree_filter_mode.setProperty("class", "ribbonToolBtn")
        self.btn_tree_filter_mode.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tree_filter_mode.toggled.connect(self._on_tree_filter_mode_toggled)
        h_sfb.addWidget(self.btn_tree_filter_mode)

        self.btn_top_filter = QPushButton("Filter")
        self.btn_top_filter.setProperty("class", "ribbonToolBtn")
        self.btn_top_filter.setObjectName("btnSuccess")
        self.btn_top_filter.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_top_filter.clicked.connect(self._apply_tree_filter)
        h_sfb.addWidget(self.btn_top_filter)

        self.btn_top_reset = QPushButton("Reset")
        self.btn_top_reset.setProperty("class", "ribbonToolBtn")
        self.btn_top_reset.setObjectName("btnSecondary")
        self.btn_top_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_top_reset.clicked.connect(self._reset_tree_filter)
        h_sfb.addWidget(self.btn_top_reset)

        # Buttons are always shown on the Filter page; they start disabled (not
        # highlighted) and light up once a tree stand with neighbors is loaded.
        self.bar_stand_filter.setVisible(True)
        self._set_stand_filter_buttons_enabled(False)
        v_filter_grp.addWidget(self.bar_stand_filter)
        v_filter_grp.addStretch()

        lbl_filter = QLabel("STAND FILTER")
        lbl_filter.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_filter.setProperty("class", "ribbonTitle")
        v_filter_grp.addWidget(lbl_filter)

        h_layout.addWidget(grp_filter)

        # Neighbour Trees moved to its own sidebar tab (see create_auto_review_tab):
        # a long scrollable tree list needs full sidebar height, which the 92px ribbon
        # page cannot give it.
        h_layout.addStretch()
        return page

    # Category 6: Touch-up Page (shown under the ribbon "AI" menu)
    def _create_ribbon_ai_page(self) -> QWidget:
        page = QFrame()
        page.setFixedHeight(92)
        h_layout = QHBoxLayout(page)
        h_layout.setContentsMargins(8, 6, 8, 6)
        h_layout.setSpacing(8)

        # 1. Touch-up Group (single-cloud ForestFormer3D pass on the tree/stand in view)
        grp_ai = QFrame()
        grp_ai.setProperty("class", "ribbonGroup")
        grp_ai.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        v_ai = QVBoxLayout(grp_ai)
        v_ai.setContentsMargins(10, 7, 10, 7)
        v_ai.setSpacing(3)

        h_ai = QHBoxLayout()
        h_ai.setSpacing(6)

        # Tree ID selector
        h_tid = QHBoxLayout()
        h_tid.setSpacing(4)
        lbl_tid = QLabel("Tree ID:")
        lbl_tid.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.spin_ai_tree = QSpinBox()
        self.spin_ai_tree.setRange(1, 999999)
        self.spin_ai_tree.setValue(1)
        self.spin_ai_tree.setStyleSheet("font-size: 11px; padding: 2px 4px; min-width: 60px;")
        self.spin_ai_tree.setCursor(Qt.CursorShape.PointingHandCursor)
        self.spin_ai_tree.valueChanged.connect(self._on_ai_tree_spin_changed)
        h_tid.addWidget(lbl_tid)
        h_tid.addWidget(self.spin_ai_tree)
        h_ai.addLayout(h_tid)

        btn_ai_view = QPushButton("View Tree")
        btn_ai_view.setProperty("class", "ribbonToolBtn")
        btn_ai_view.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_ai_view.setToolTip("View full-density point cloud for the selected tree")
        btn_ai_view.clicked.connect(self.view_tree_action)
        h_ai.addWidget(btn_ai_view)

        self.btn_ai_auto_review = QPushButton("Auto Review")
        self.btn_ai_auto_review.setProperty("class", "ribbonToolBtn")
        self.btn_ai_auto_review.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_auto_review.setToolTip(
            "Open the Auto Review sidebar and walk every tree in the cloud one by one")
        self.btn_ai_auto_review.clicked.connect(self.open_auto_review)
        h_ai.addWidget(self.btn_ai_auto_review)

        self.btn_segment_tree = QPushButton("Segment (ForestFormer3D)")
        self.btn_segment_tree.setProperty("class", "ribbonToolBtn")
        self.btn_segment_tree.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_segment_tree.setStyleSheet("font-weight: 600;")
        self.btn_segment_tree.setToolTip(
            "Single-cloud ForestFormer3D pass over just the selected tree/stand in view "
            "(no tiling) — for correcting merged or mis-split crowns. Use the "
            "Segmentation tab for whole-cloud / tiled-tract runs.")
        self.btn_segment_tree.clicked.connect(self.segment_tree_action)
        h_ai.addWidget(self.btn_segment_tree)

        self.btn_confirm_segmentation = QPushButton("Confirm & Stage Split Edits")
        self.btn_confirm_segmentation.setProperty("class", "ribbonToolBtn")
        self.btn_confirm_segmentation.setObjectName("btnSuccess")
        self.btn_confirm_segmentation.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_confirm_segmentation.setEnabled(False)
        self.btn_confirm_segmentation.setStyleSheet("""
            QPushButton#btnSuccess {
                background-color: #059669;
                border: 1px solid #10b981;
                color: #ffffff;
                font-weight: 700;
                padding: 4px 10px;
                border-radius: 4px;
            }
            QPushButton#btnSuccess:hover {
                background-color: #10b981;
            }
            QPushButton#btnSuccess:disabled {
                background-color: #1e293b;
                border-color: #334155;
                color: #64748b;
            }
        """)
        self.btn_confirm_segmentation.clicked.connect(self.confirm_segmentation_action)
        h_ai.addWidget(self.btn_confirm_segmentation)

        v_ai.addLayout(h_ai)
        v_ai.addStretch()

        lbl_ai_title = QLabel("TOUCH-UP")
        lbl_ai_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_ai_title.setProperty("class", "ribbonTitle")
        lbl_ai_title.setToolTip("Single-cloud segmentation of the tree/stand in view — "
                               "runs one ForestFormer3D pass, never the tiled-tract pipeline")
        v_ai.addWidget(lbl_ai_title)
        h_layout.addWidget(grp_ai)

        # 2. Stand & Neighbors Options Group
        grp_stand = QFrame()
        grp_stand.setProperty("class", "ribbonGroup")
        grp_stand.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        v_stand = QVBoxLayout(grp_stand)
        v_stand.setContentsMargins(10, 7, 10, 7)
        v_stand.setSpacing(3)

        h_stand = QHBoxLayout()
        h_stand.setSpacing(6)

        self.chk_ai_neighbors = QCheckBox("Neighbors")
        # Off by default: opening a tree queries just that tree. Ticking this (or
        # "Full Neighbors" on the Forestry tab) brings the surrounding stand in.
        self.chk_ai_neighbors.setChecked(False)
        self.chk_ai_neighbors.setStyleSheet("color: #e2e8f0; font-size: 11px; font-weight: 500;")
        self.chk_ai_neighbors.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chk_ai_neighbors.toggled.connect(self._on_ai_neighbors_toggled)
        h_stand.addWidget(self.chk_ai_neighbors)

        self.spin_ai_radius = QDoubleSpinBox()
        self.spin_ai_radius.setRange(2.0, 100.0)
        self.spin_ai_radius.setValue(5.0)
        self.spin_ai_radius.setSingleStep(5.0)
        self.spin_ai_radius.setSuffix(" m")
        self.spin_ai_radius.setStyleSheet("font-size: 11px; padding: 2px 4px; max-width: 60px;")
        self.spin_ai_radius.setEnabled(False)  # matches the unchecked Neighbors default
        self.spin_ai_radius.valueChanged.connect(self._on_ai_radius_changed)
        h_stand.addWidget(self.spin_ai_radius)

        self.chk_ai_full_neighbors = QCheckBox("Full")
        self.chk_ai_full_neighbors.setToolTip("Full uncropped neighbor trees")
        self.chk_ai_full_neighbors.setStyleSheet("color: #38bdf8; font-size: 11px; font-weight: 500;")
        self.chk_ai_full_neighbors.setCursor(Qt.CursorShape.PointingHandCursor)
        # Mirrors chk_full_neighbors, which is unchecked by default.
        self.chk_ai_full_neighbors.setChecked(False)
        self.chk_ai_full_neighbors.setEnabled(False)
        self.chk_ai_full_neighbors.toggled.connect(self._on_ai_full_neighbors_toggled)
        h_stand.addWidget(self.chk_ai_full_neighbors)

        v_stand.addLayout(h_stand)
        v_stand.addStretch()

        lbl_stand_title = QLabel("STAND CONTEXT")
        lbl_stand_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_stand_title.setProperty("class", "ribbonTitle")
        v_stand.addWidget(lbl_stand_title)
        h_layout.addWidget(grp_stand)

        # 3. History & Audit Group
        grp_hist = QFrame()
        grp_hist.setProperty("class", "ribbonGroup")
        grp_hist.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        v_hist = QVBoxLayout(grp_hist)
        v_hist.setContentsMargins(10, 7, 10, 7)
        v_hist.setSpacing(3)

        h_hist = QHBoxLayout()
        h_hist.setSpacing(4)
        btn_hist = QPushButton("Edit History (Ctrl+H)...")
        btn_hist.setProperty("class", "ribbonToolBtn")
        btn_hist.setObjectName("btnSecondary")
        btn_hist.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_hist.setToolTip("Open database log of edits and restore previous versions")
        btn_hist.clicked.connect(self.open_edit_history_dialog)
        h_hist.addWidget(btn_hist)
        v_hist.addLayout(h_hist)
        v_hist.addStretch()

        lbl_hist_title = QLabel("HISTORY & REVERT")
        lbl_hist_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_hist_title.setProperty("class", "ribbonTitle")
        v_hist.addWidget(lbl_hist_title)
        h_layout.addWidget(grp_hist)

        h_layout.addStretch()
        return page

    # -------------------------------------------------------------------------
    # Segmentation ribbon page: full ForestFormer3D pipeline on any point cloud
    # -------------------------------------------------------------------------
    def _create_ribbon_segmentation_page(self) -> QWidget:
        page = QFrame()
        page.setFixedHeight(92)
        h_layout = QHBoxLayout(page)
        h_layout.setContentsMargins(8, 6, 8, 6)
        h_layout.setSpacing(8)

        def _lbl(text):
            # ribbonLabel rather than an inline stylesheet: an inline font-size:11px
            # overrides the stylesheet and its line box is taller than the metric the
            # ribbon's fixed 92px page is budgeted for, which overflowed the group card.
            l = QLabel(text)
            l.setProperty("class", "ribbonLabel")
            return l

        def _spin(minv, maxv, val, step=1.0, suffix="", width=62):
            s = QDoubleSpinBox()
            # ribbonSpin caps the height at 22px; the untyped global spin/line-edit rule
            # renders at 33px, which overflowed the fixed-height ribbon groups.
            s.setProperty("class", "ribbonSpin")
            s.setRange(minv, maxv)
            s.setValue(val)
            s.setSingleStep(step)
            s.setDecimals(2 if step < 1 else 1)
            if suffix:
                s.setSuffix(suffix)
            s.setMinimumWidth(width - 12)
            s.valueChanged.connect(self._schedule_save_settings)
            return s

        def _ispin(minv, maxv, val, width=50):
            s = QSpinBox()
            s.setProperty("class", "ribbonSpin")
            s.setRange(minv, maxv)
            s.setValue(val)
            s.setMinimumWidth(width - 12)
            s.valueChanged.connect(self._schedule_save_settings)
            return s

        def _group(title):
            grp = QFrame()
            grp.setProperty("class", "ribbonGroup")
            grp.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            v = QVBoxLayout(grp)
            v.setContentsMargins(10, 7, 10, 7)
            v.setSpacing(3)
            return grp, v

        def _title(v, text):
            t = QLabel(text)
            t.setAlignment(Qt.AlignmentFlag.AlignCenter)
            t.setProperty("class", "ribbonTitle")
            v.addWidget(t)

        # ---- 1. Input & pipeline selection --------------------------------
        grp_in, v_in = _group("PIPELINE")
        row_in = QHBoxLayout()
        row_in.setSpacing(4)
        self.seg_edit_input = QLineEdit()
        self.seg_edit_input.setPlaceholderText("Point cloud (LAS/LAZ)...")
        self.seg_edit_input.setReadOnly(True)
        self.seg_edit_input.setMinimumWidth(210)
        self.seg_edit_input.setProperty("class", "ribbonEdit")
        btn_seg_browse = QPushButton("Browse...")
        btn_seg_browse.setProperty("class", "ribbonToolBtn")
        btn_seg_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_seg_browse.clicked.connect(self.seg_browse_input)
        btn_seg_open = QPushButton("Use Open Cloud")
        btn_seg_open.setProperty("class", "ribbonToolBtn")
        btn_seg_open.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_seg_open.clicked.connect(self.seg_use_open_cloud)
        row_in.addWidget(self.seg_edit_input)
        row_in.addWidget(btn_seg_browse)
        row_in.addWidget(btn_seg_open)
        v_in.addLayout(row_in)

        row_mode = QHBoxLayout()
        row_mode.setSpacing(4)
        row_mode.addWidget(_lbl("Pipeline:"))
        self.combo_seg_mode = QComboBox()
        self.combo_seg_mode.setProperty("class", "ribbonCombo")
        self.combo_seg_mode.addItem("Tiled Tract (tiles + merge + seam stitch)", "tract")
        self.combo_seg_mode.addItem("Single Cloud (one cylinder pass)", "single")
        self.combo_seg_mode.currentIndexChanged.connect(self._schedule_save_settings)
        row_mode.addWidget(self.combo_seg_mode)
        row_mode.addStretch()
        v_in.addLayout(row_mode)
        _title(v_in, "PIPELINE INPUT")
        h_layout.addWidget(grp_in)

        # ---- 2. Model parameters ------------------------------------------
        grp_p, v_p = _group("MODEL")
        grid_p = QGridLayout()
        grid_p.setHorizontalSpacing(4)
        grid_p.setVerticalSpacing(3)
        self.spin_seg_radius = _spin(2.0, 60.0, 16.0, 0.5, " m")
        self.spin_seg_step = _spin(0.5, 20.0, 6.0, 0.5, " m")
        self.spin_seg_score = _spin(0.05, 0.95, 0.40, 0.05)
        self.spin_seg_workers = _ispin(1, 8, 1, width=46)
        self.spin_seg_workers.setToolTip("Parallel tile workers (1 for ≤16GB GPUs, 2 for 24GB GPUs)")
        self.spin_seg_tile = _spin(10.0, 400.0, 70.0, 5.0, " m")
        self.spin_seg_overlap = _spin(0.0, 200.0, 10.0, 1.0, " m")
        grid_p.addWidget(_lbl("Radius"), 0, 0)
        grid_p.addWidget(self.spin_seg_radius, 0, 1)
        grid_p.addWidget(_lbl("Voxel step"), 0, 2)
        grid_p.addWidget(self.spin_seg_step, 0, 3)
        grid_p.addWidget(_lbl("Score ≥"), 0, 4)
        grid_p.addWidget(self.spin_seg_score, 0, 5)
        grid_p.addWidget(_lbl("Workers"), 0, 6)
        grid_p.addWidget(self.spin_seg_workers, 0, 7)
        grid_p.addWidget(_lbl("Tile"), 1, 0)
        grid_p.addWidget(self.spin_seg_tile, 1, 1)
        grid_p.addWidget(_lbl("Overlap"), 1, 2)
        grid_p.addWidget(self.spin_seg_overlap, 1, 3)
        self.btn_seg_advanced = QPushButton("Model / Advanced...")
        self.btn_seg_advanced.setProperty("class", "ribbonToolBtn")
        self.btn_seg_advanced.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_seg_advanced.setToolTip("Config, checkpoint, CUDA device and chunk size")
        self.btn_seg_advanced.clicked.connect(self.seg_advanced_dialog)
        grid_p.addWidget(self.btn_seg_advanced, 1, 4, 1, 4)
        v_p.addLayout(grid_p)
        _title(v_p, "FORESTFORMER3D PARAMETERS")
        h_layout.addWidget(grp_p)

        # ---- 3. Optional rectangular ROI (Removed from UI per user request) ---
        self.chk_seg_roi = QCheckBox("Clip to ROI")
        self.chk_seg_roi.setChecked(False)
        self.spin_seg_xmin = _spin(-1e7, 1e7, 0.0, 1.0, width=70)
        self.spin_seg_xmax = _spin(-1e7, 1e7, 100.0, 1.0, width=70)
        self.spin_seg_ymin = _spin(-1e7, 1e7, 0.0, 1.0, width=70)
        self.spin_seg_ymax = _spin(-1e7, 1e7, 100.0, 1.0, width=70)
        self.chk_seg_roi.toggled.connect(self._on_seg_roi_toggled)

        # ---- 4. Run & result ----------------------------------------------
        grp_run, v_run = _group("RUN")
        v_run.setContentsMargins(10, 6, 10, 6)
        v_run.setSpacing(5)

        row_run = QHBoxLayout()
        row_run.setSpacing(6)
        self.btn_seg_run = QPushButton("Run Segmentation")
        self.btn_seg_run.setObjectName("btnSegRun")
        self.btn_seg_run.setFixedHeight(28)
        self.btn_seg_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_seg_run.setStyleSheet("""
            QPushButton#btnSegRun {
                background-color: #059669;
                border: 1px solid #10b981;
                color: #ffffff;
                font-size: 11px;
                font-weight: 700;
                padding: 4px 12px;
                border-radius: 4px;
            }
            QPushButton#btnSegRun:hover {
                background-color: #10b981;
                border-color: #34d399;
            }
            QPushButton#btnSegRun:pressed {
                background-color: #047857;
            }
            QPushButton#btnSegRun:disabled {
                background-color: #14352a;
                border: 1px solid #0f5132;
                color: #4ade80;
            }
        """)
        self.btn_seg_run.clicked.connect(self.run_segmentation_action)

        self.btn_seg_stop = QPushButton("Stop")
        self.btn_seg_stop.setObjectName("btnSegStop")
        self.btn_seg_stop.setFixedHeight(28)
        self.btn_seg_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_seg_stop.setEnabled(False)
        self.btn_seg_stop.setToolTip("Safely stop segmentation (completed tiles remain saved)")
        self.btn_seg_stop.setStyleSheet("""
            QPushButton#btnSegStop {
                background-color: #dc2626;
                border: 1px solid #ef4444;
                color: #ffffff;
                font-size: 11px;
                font-weight: 700;
                padding: 4px 10px;
                border-radius: 4px;
            }
            QPushButton#btnSegStop:hover {
                background-color: #ef4444;
                border-color: #f87171;
            }
            QPushButton#btnSegStop:pressed {
                background-color: #b91c1c;
            }
            QPushButton#btnSegStop:disabled {
                background-color: #1e293b;
                border: 1px solid #334764;
                color: #475569;
            }
        """)
        self.btn_seg_stop.clicked.connect(self.stop_segmentation_action)

        self.btn_seg_load = QPushButton("Load Result")
        self.btn_seg_load.setObjectName("btnSegLoad")
        self.btn_seg_load.setFixedHeight(28)
        self.btn_seg_load.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_seg_load.setEnabled(False)
        self.btn_seg_load.setStyleSheet("""
            QPushButton#btnSegLoad {
                background-color: #1e293b;
                border: 1px solid #334764;
                color: #f1f5f9;
                font-size: 11px;
                font-weight: 600;
                padding: 4px 12px;
                border-radius: 4px;
            }
            QPushButton#btnSegLoad:hover {
                background-color: #2b3e5a;
                border-color: #38bdf8;
            }
            QPushButton#btnSegLoad:pressed {
                background-color: #0f172a;
            }
            QPushButton#btnSegLoad:disabled {
                background-color: #141c28;
                border: 1px solid #1e293b;
                color: #475569;
            }
        """)
        self.btn_seg_load.clicked.connect(self.load_segmentation_result)

        row_run.addWidget(self.btn_seg_run)
        row_run.addWidget(self.btn_seg_stop)
        row_run.addWidget(self.btn_seg_load)
        v_run.addLayout(row_run)

        self.bar_seg_progress = QProgressBar()
        self.bar_seg_progress.setRange(0, 100)
        self.bar_seg_progress.setValue(0)
        self.bar_seg_progress.setTextVisible(False)
        self.bar_seg_progress.setFixedHeight(8)
        self.bar_seg_progress.setStyleSheet("""
            QProgressBar {
                background-color: #0b111c;
                border: 1px solid #283952;
                border-radius: 4px;
            }
            QProgressBar::chunk {
                background-color: #10b981;
                border-radius: 3px;
            }
        """)
        v_run.addWidget(self.bar_seg_progress)

        # Retain status label object in memory for headless tests and console tracking,
        # but do not add it to the visible card layout (status is shown on Activity Console).
        self.lbl_seg_status = QLabel("Idle")

        _title(v_run, "RUN & RESULT")
        h_layout.addWidget(grp_run)

        h_layout.addStretch()
        return page

    def _seg_output_dir(self) -> str:
        """Run outputs live in the workspace: <stem>.potreeedit/segmented/pipeline/."""
        ws = getattr(self, "workspace", None)
        base = ws.segmented_dir if ws is not None else os.path.join(
            os.path.dirname(self.current_las_path or os.getcwd()), "segmented")
        return os.path.join(base, "pipeline")

    def seg_browse_input(self):
        path = self._pick_file("Select Point Cloud for ForestFormer3D", "",
                               "LAS/LAZ Files (*.las *.laz);;All Files (*)")
        if path:
            self.seg_edit_input.setText(path)

    def seg_use_open_cloud(self):
        if self.current_las_path:
            self.seg_edit_input.setText(self.current_las_path)

    def _on_seg_roi_toggled(self, checked: bool):
        for w in (self.spin_seg_xmin, self.spin_seg_xmax, self.spin_seg_ymin, self.spin_seg_ymax):
            w.setEnabled(checked)

    def seg_advanced_dialog(self):
        """Config / checkpoint / device / chunk overrides for the warm model."""
        from ff3d_module import repo_root as ff3d_repo_root
        cfg_default = os.path.join(ff3d_repo_root() or "", "configs",
                                   "oneformer3d_qs_radius16_qp300_2many.py")
        ckp_default = os.path.join(ff3d_repo_root() or "", "work_dirs", "clean_forestformer",
                                   "epoch_3000_fix.pth")
        dlg = QDialog(self)
        dlg.setWindowTitle("ForestFormer3D Model Settings")
        v = QVBoxLayout(dlg)
        form = QGridLayout()

        def _row(r, label, value, placeholder=""):
            form.addWidget(QLabel(label), r, 0)
            e = QLineEdit(value or "")
            e.setPlaceholderText(placeholder)
            e.setMinimumWidth(360)
            form.addWidget(e, r, 1)
            return e

        e_cfg = _row(0, "Config", self._seg_advanced.get("config", ""), cfg_default)
        e_ckp = _row(1, "Checkpoint", self._seg_advanced.get("checkpoint", ""), ckp_default)
        e_dev = _row(2, "Device", self._seg_advanced.get("device", ""), "cuda:0")
        e_chk = _row(3, "Chunk (points)", self._seg_advanced.get("chunk", ""), "20000")
        v.addLayout(form)
        hint = QLabel("Blank fields use ForestFormer3D defaults. Changing model settings\n"
                      "rebuilds the warm model on the next run (~10 s).")
        hint.setStyleSheet("color: #94a3b8;")
        v.addWidget(hint)
        box = QHBoxLayout()
        btn_ok = QPushButton("Apply")
        btn_ok.setObjectName("btnSuccess")
        btn_cancel = QPushButton("Cancel")
        btn_ok.clicked.connect(dlg.accept)
        btn_cancel.clicked.connect(dlg.reject)
        box.addStretch()
        box.addWidget(btn_cancel)
        box.addWidget(btn_ok)
        v.addLayout(box)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._seg_advanced = {
            "config": e_cfg.text().strip(),
            "checkpoint": e_ckp.text().strip(),
            "device": e_dev.text().strip(),
            "chunk": e_chk.text().strip(),
        }
        self._schedule_save_settings()
        self.log_console("FF3D", "Model settings updated: " +
                         (", ".join(f"{k}={v}" for k, v in self._seg_advanced.items() if v)
                          or "engine defaults"), level="info")

    def _seg_suggest_workers(self) -> None:
        """Point out that one worker cannot use the whole device.

        The engine only starts a tile when one of its ``workers`` is idle, so
        with workers=1 the 4-5 minute tile assembly (slices, write, merge
        bookkeeping) and the CPU side of the pipeline leave the GPU mostly
        idle. This is a hint in the console, never a silent change: the worker
        count is the user's decision and a second worker costs another ~4 GB
        of VRAM.
        """
        w = int(self.spin_seg_workers.value())
        if w > 1:
            return
        self.log_console(
            "FF3D",
            "Workers=1: tiles run strictly one after another, so tile assembly "
            "and CPU post-processing pause the GPU. On a card with >=16 GB VRAM "
            "raise Workers to 2 for roughly a 2x faster tract run.",
            level="warn")

    def run_segmentation_action(self):
        """Run the full ForestFormer3D pipeline on the selected point cloud."""
        if getattr(self, "seg_worker", None) is not None and self.seg_worker.isRunning():
            return
        in_las = self.seg_edit_input.text().strip() or (self.current_las_path or "")
        if not in_las or not os.path.exists(in_las):
            QMessageBox.warning(self, "No Point Cloud",
                                "Pick a LAS/LAZ point cloud to segment (Browse... or Use Open Cloud).")
            return
        mode = self.combo_seg_mode.currentData()
        out_dir = self._seg_output_dir()
        roi = None
        if self.chk_seg_roi.isChecked():
            roi = [self.spin_seg_xmin.value(), self.spin_seg_ymin.value(),
                   self.spin_seg_xmax.value(), self.spin_seg_ymax.value()]
        model = dict(self._seg_advanced)
        model.update({"radius": self.spin_seg_radius.value(),
                      "step_size": self.spin_seg_step.value(),
                      "score_th": self.spin_seg_score.value()})
        try:
            from ff3d_module import get_module
            module = get_module()
        except Exception as e:
            QMessageBox.critical(self, "ForestFormer3D Unavailable", str(e))
            return

        self._seg_run_dir = out_dir
        self._seg_tiles_logged = 0
        self._seg_t0 = time.time()
        self._seg_mode_running = mode
        self._seg_tiles_total = 0
        self._seg_tile_index = 0
        self._seg_region_frac = 0.0
        self._seg_region_reported = False  # no real progress yet: pre-tiling display may show
        self._seg_pct_logged = 0
        self._seg_diag_n = 0
        # Progress state for _seg_region_progress: cylinders per queued tile in
        # queue order, plus the pace learned from finished tiles.
        self._seg_tile_weights = []
        self._seg_left_secs = None
        self._seg_pre_tile = 0.0           # master streamed into tiles, 0..1
        self._seg_regions_est_cur = 0      # cylinders the current tile announced
        self._seg_secs_per_cylinder = None # measured pace of the last finished tile
        self._seg_tile_start = None        # wall clock when the current tile began
        self._seg_tree_offset = 0
        self._seg_total_pts = 0
        self._seg_tile_size = float(self.spin_seg_tile.value())
        self._seg_overlap = float(self.spin_seg_overlap.value())
        workers = int(self.spin_seg_workers.value())
        if mode == "tract":
            self._seg_suggest_workers()
        self.seg_worker = SegmentationWorker(
            module, in_las, out_dir, mode,
            self.spin_seg_tile.value(), self.spin_seg_overlap.value(), roi, model,
            workers=workers, look_ahead=workers)
        self.seg_worker.progress.connect(self._on_seg_progress)
        self.seg_worker.log.connect(self._on_seg_output)
        self.seg_worker.finished.connect(self._on_seg_finished)
        self.seg_worker.error.connect(self._on_seg_error)
        self.seg_worker.start()

        self.btn_seg_run.setEnabled(False)
        self.btn_seg_stop.setEnabled(True)
        self.btn_seg_stop.setText("Stop")
        self.btn_seg_load.setEnabled(False)
        self.bar_seg_progress.setRange(0, 0)
        self.lbl_seg_status.setText("Running ForestFormer3D...")
        self.log_console("FF3D", f"Pipeline run started: {os.path.basename(in_las)} "
                                 f"({mode}, workers={workers}, radius={self.spin_seg_radius.value():.1f}m, "
                                 f"step={self.spin_seg_step.value():.1f}m, "
                                 f"score≥{self.spin_seg_score.value():.2f}"
                                 + (f", tile={self.spin_seg_tile.value():.0f}m/overlap={self.spin_seg_overlap.value():.0f}m"
                                    if mode == "tract" else f", ROI={roi}") + ")", level="info")
        self._seg_timer.start()
        # Watching the pipeline narrate itself is the point of the run.
        self._set_console_open(True)

    def stop_segmentation_action(self):
        """Safely stop active ForestFormer3D segmentation without losing completed tiles."""
        if not getattr(self, "seg_worker", None) or not self.seg_worker.isRunning():
            return
        self.btn_seg_stop.setEnabled(False)
        self.btn_seg_stop.setText("Stopping...")
        self.lbl_seg_status.setText("Stopping...")
        self.status_bar.showMessage("Stopping ForestFormer3D... Completed tiles remain saved.")
        self.log_console("FF3D", "Stop requested by user. Safely terminating worker (completed tiles are saved)...", level="warn")
        self.seg_worker.stop()

    def _on_seg_progress(self, msg: str):
        self.lbl_seg_status.setText(msg)
        self.status_bar.showMessage(msg)
        self.log_console("FF3D", msg, level="info")

    def _on_seg_output(self, line: str):
        """A ForestFormer3D log line: model build, per-region progress, tiles,
        merge, stitch. Drives the progress bar, ETA and the console."""
        text = " ".join(str(line).split())
        if not text:
            return

        # The per-region bar carries k/n, so percent and time left come from it:
        # e.g., "Processing regions (FAST): 44%|██ | 4/9 [...]" or "(PIPELINED)"
        m = re.search(r"Processing regions \([^)]*\):\s*(\d+)%\|[^|]*\|\s*(\d+)/(\d+)", text)
        if m:
            self._seg_region_progress(int(m.group(2)), int(m.group(3)))
            return

        m = re.search(r"(\d+) active tiles", text)
        if m:
            self._seg_tiles_total = int(m.group(1))
        # Pre-tiler progress while the master is being sliced into raw tiles.
        m = re.search(r"\[Pre-Tile\] Streamed ([\d,]+)/([\d,]+) pts", text)
        if m:
            total_pts = int(m.group(2).replace(",", ""))
            self._seg_pre_tile = int(m.group(1).replace(",", "")) / max(1, total_pts)
        m = re.search(r"Extracted \d+ active tiles in", text)
        if m:
            self._seg_pre_tile = 1.0

        # Pre-tiler: the master is ~30% shared overlap between tiles, so tile
        # queues total far more points than the master holds. Remember the
        # master's point count to turn this into an honest lower bound.
        m = re.search(r"Master point cloud has ([\d,]+) points", text)
        if m:
            self._seg_total_pts = int(m.group(1).replace(",", ""))
        m = re.search(r"\[(\d+)/(\d+)\] (?:Fast )?Processing Tile", text)
        if m:
            self._seg_tile_index = int(m.group(1))
            self._seg_tiles_total = int(m.group(2))
            self._seg_region_frac = 0.0
            # A directly-run engine carries the tile's size in this line; the
            # editor's own runs stream slices on demand, so the placeholder is
            # filled in from the tile's "[Tile Prep]" line instead.
            self._seg_tile_start = time.time()
        if text.startswith("All ") and "regions evaluated on GPU" in text:
            self._seg_region_frac = 1.0

        self.lbl_seg_status.setText(text[:110])
        self.status_bar.showMessage(text[:160])

        # Specific categorization and formatting for every pipeline milestone
        if "Loading input point cloud into memory" in text:
            self.log_console("FF3D", f"Loading master cloud into memory: {text.split(':')[-1].strip()}", level="info")
        elif "Loaded" in text and "points in" in text:
            self.log_console("FF3D", text, level="success")
        elif "active tiles contain points" in text:
            self.log_console("TILE", f"Tract Grid Partition: {text}", level="info")
        elif "already completed" in text and "Skipping" in text:
            self.log_console("FF3D", f"Checkpoint Resume: {text}", level="info")
        elif "Processing Tile" in text:
            self.log_console("TILE", f"--- {text} ---", level="info")
        elif "[Tile Prep]" in text:
            # "Generated 2201 sampling cylinders (radius=16.0m, step=3.0m)."
            # Record this tile's cylinder count as its weight. Streaming runs
            # slice tiles on demand, so the tile line carries no point count.
            mc = re.search(r"Generated (\d+) sampling cylinders", text)
            if mc:
                self._seg_regions_est_cur = int(mc.group(1))
            weights = self._seg_tile_weights
            if not weights or weights[-1] > 0:
                weights.append(0.0)
            if mc:
                weights[-1] = float(mc.group(1))
            self.log_console("TILE", text.replace("[Tile Prep]", "").strip(), level="info",
                             step=max(1, self._seg_tile_index),
                             total=self._seg_tiles_total or None)
        elif "[Post-Process]" in text:
            self.log_console("FF3D", text.replace("[Post-Process]", "").strip(), level="info")
        elif "[Tile Save]" in text or "Saved segmented LAS to:" in text:
            self.log_console("TILE", text.replace("[Tile Save]", "").strip(), level="success")
        elif "Finished Fast in" in text or ("Finished in" in text and "trees assigned" in text):
            self.log_console("TILE", text, level="success")
            # "1021 trees assigned (Global IDs: 0..1020)" pairs the two numbers:
            # the reported count is offset-inclusive, so the running total is
            # the high end of the global-ID range plus one.
            ids = re.search(r"Global IDs: (\d+)\.\.(\d+)", text)
            if ids:
                self._seg_tree_offset = max(self._seg_tree_offset, int(ids.group(2)) + 1)
            msec = re.search(r"Finished (?:Fast )?in ([\d.]+)s", text)
            if msec and self._seg_regions_est_cur:
                # "Finished in T" covers inference only. Post-processing (voting,
                # dedup) and the LAS write run before this line prints, so the
                # ETA must include them or it ends every tile minutes early.
                # Measured from the engine's own tile-start line when available;
                # else inference plus the 146 s observed between the last region
                # and the tile line in the 20261119 run.
                inference = max(1e-3, float(msec.group(1)))
                wall = 0.0
                if self._seg_tile_start:
                    wall = max(0.0, time.time() - self._seg_tile_start - inference)
                    self._seg_tile_start = None
                self._seg_secs_per_cylinder = (inference + max(wall, 146.0)) / self._seg_regions_est_cur
        elif "[Merge Complete]" in text or ("Merged" in text and "points in" in text):
            self.log_console("FF3D", text, level="success")
        elif "BOUNDARY TREE STITCHER" in text:
            self.log_console("STITCH", "Starting Boundary Tree Stitching across tile seams...", level="info")
        elif "Grid Seams" in text or ("Found" in text and "seams" in text):
            self.log_console("STITCH", text, level="info")
        elif "Corridor Extraction" in text:
            self.log_console("STITCH", text, level="info")
        elif "Seam Analysis" in text:
            self.log_console("STITCH", text, level="info")
        elif "SEAM RECONNECTION RESULTS" in text or "Total Split Tree Halves Merged" in text or "Total Seam Contact Matches" in text:
            self.log_console("STITCH", text, level="success")
        elif "Streaming stitched tract to" in text:
            self.log_console("STITCH", text, level="info")
        elif text.startswith("[VRAM]"):
            self._seg_diag_n = getattr(self, "_seg_diag_n", 0) + 1
            if self._seg_diag_n % 8 == 0:
                self.log_console("FF3D", text, level="info")
        elif text.startswith("[MEM]"):
            self._seg_diag_n = getattr(self, "_seg_diag_n", 0) + 1
            if self._seg_diag_n % 20 == 0:
                self.log_console("FF3D", text, level="info")
        else:
            self.log_console("FF3D", text[:220],
                             level="error" if text[:6].lower() in ("error", "trace") else "info")

    def _seg_region_progress(self, done: int, total: int):
        """Percent, ETA and a rate-limited console milestone from region k/n.

        Tract runs are bandwidth-bound on points: a 30M-point tile with 4144
        cylinders takes 4-5x longer than a 6M-point tile with 2201, so the old
        equal-weight-per-tile formula said "~1 h left" when more than half the
        work was done. The work unit is the sampling *cylinder* (what the
        engine counts); a cylinder costs a few hundred ms, so a projection in
        cylinders x seconds-per-cylinder is well behaved while a tile runs.

        Region cost is not uniform inside a tile: the earlier regions of a
        tile cost far more per cylinder than the later ones on this pipeline.
        Two numbers are therefore shown, because one cannot be both honest and
        optimistic: the percent by work (a stable lower bound of the fraction
        finished) and an ETA from the measured pace of the last *finished*
        tile, which is only defined from tile 2 on. Before that the label
        carries "≥~" and the projection is a lower bound.
        """
        frac = max(0.0, min(1.0, done / total)) if total else 0.0
        self._seg_region_frac = frac
        self._seg_region_reported = True   # real progress exists: stop the pre-tiling display
        tiles = getattr(self, "_seg_tiles_total", 0) or len(getattr(self, "_seg_tile_weights", []))
        tract = getattr(self, "_seg_mode_running", "tract") == "tract"
        weights = [w for w in getattr(self, "_seg_tile_weights", []) if w > 0]
        elapsed = max(0.0, time.time() - getattr(self, "_seg_t0", time.time()))
        where = f"tile {max(1, self._seg_tile_index)}/{tiles or '?'}" if tract else "single pass"

        if tract:
            # Work unit: sampling cylinders, counted cumulatively over the run.
            # Completed tiles contributed their full count; the current tile
            # contributes what it has covered so far.
            pace = getattr(self, "_seg_secs_per_cylinder", None)
            est_cur = getattr(self, "_seg_regions_est_cur", 0) or 0
            if weights:
                cur = weights[-1]
                done_cyl = sum(weights[:-1]) + cur * frac
            else:
                cur = est_cur
                done_cyl = cur * frac
            unseen = max(0, (tiles or max(1, len(weights) or 1)) - max(1, len(weights) or 1))
            mean_cyl = (sum(weights) / len(weights)) if weights else float(cur or 0)

            # Fraction of the queue's cylinders already finished. Unseen tiles
            # are assumed like the mean queued one; the queue runs in grid
            # order and later tiles are heavier, so this stays a bound.
            est_total = done_cyl + cur * (1.0 - frac) + unseen * mean_cyl
            if est_total > 0:
                overall = min(0.999, done_cyl / est_total)
            elif tiles:
                # No cylinder counts announced yet (early in a tract run):
                # fall back to tile-count progress instead of pinning the
                # bar at 0 % while regions are already being processed.
                overall = min(0.999, (max(1, self._seg_tile_index) - 1 + frac) / tiles)
            else:
                overall = 0.0
            eta = max(0.0, est_total - done_cyl) * pace if pace else 0.0
            # A bound is only honest when the unseen tail is an assumption; once
            # the pre-tiler has queued everything and a pace is known, it is not.
            provisional = unseen > 0 or pace is None
        else:
            overall, provisional = frac, False
            eta = elapsed * (1 - overall) / overall if overall > 0.02 else 0.0

        if eta > 0:
            prev = getattr(self, "_seg_left_secs", None)
            if prev:
                eta = min(max(eta, prev * 0.85), prev * 1.15)
            self._seg_left_secs = eta

        pct = int(overall * 100)
        self.bar_seg_progress.setRange(0, 100)
        self.bar_seg_progress.setValue(min(pct, 100))
        left = f"{'≥~' if provisional else '~'}{_fmt_duration(eta)} left" if eta else "measuring pace…"
        self.lbl_seg_status.setText(
            f"{pct}% · {where} · region {done}/{total} · "
            f"{_fmt_duration(elapsed)} elapsed · {left}")
        self.status_bar.showMessage(self.lbl_seg_status.text())

        now = time.time()
        last_t = getattr(self, "_seg_last_prog_log_t", 0.0)
        last_pct = getattr(self, "_seg_pct_logged", -1)
        if pct >= last_pct + 5 or (now - last_t) >= 45.0 or done == total:
            self._seg_pct_logged = (pct // 5) * 5
            self._seg_last_prog_log_t = now
            crowns = getattr(self, "_seg_tree_offset", 0)
            self.log_console(
                "FF3D", f"Progress {pct}% · {where} · region {done}/{total} ({(done/total*100):.1f}% tile) · "
                        f"{_fmt_duration(elapsed)} elapsed, {left}"
                        + (f" · {crowns} crowns so far" if crowns else "")
                        + ("  [est: lower bound]" if provisional else ""),
                level="info")

    def _on_seg_tick(self):
        """Live tile progress from ForestFormer3D's tract progress file.

        The engine only writes that file when a tile completes, so between
        tiles it is the authoritative tree count but not a progress source;
        percent inside a tile comes from the region counter instead.
        """
        if getattr(self, "seg_worker", None) is None:
            return
        pf = os.path.join(getattr(self, "_seg_run_dir", "") or "", "tract_tiling_progress.json")
        done = 0
        try:
            with open(pf, "r", encoding="utf-8") as f:
                prog = json.load(f)
            done = len(prog.get("completed_tiles") or {})
            trees = prog.get("global_tree_offset")
            if done:
                self.lbl_seg_status.setText(f"Tiles done: {done} · trees so far: {trees or 0}")
            if done > getattr(self, "_seg_tiles_logged", 0):
                self._seg_tiles_logged = done
                self.log_console("FF3D", f"Tiled tract: {done} tile(s) segmented, "
                                         f"{trees or 0} trees found so far", level="info")
            if trees is not None:
                self._seg_tree_offset = max(getattr(self, "_seg_tree_offset", 0), int(trees))
        except (OSError, ValueError):
            pass

        # Pre-tiling has no region counter, so drive the bar from the master's
        # streamed point count — but only until real progress exists. The old
        # guard (`bar indeterminate`) was inverted: after _on_seg_finished the
        # 0..100 range *is* determinate, so the branch clobbered the final
        # "Tiles done" status with "Pre-tiling 0 %". Gate on what the run has
        # actually reported instead: no completed tiles and no region progress.
        if (getattr(self, "_seg_mode_running", "single") == "tract"
                and not done
                and not getattr(self, "_seg_region_reported", False)):
            frac = max(0.0, min(1.0, getattr(self, "_seg_pre_tile", 0.0)))
            self.bar_seg_progress.setRange(0, 20)
            self.bar_seg_progress.setValue(int(frac * 20))
            self.lbl_seg_status.setText(
                f"Pre-tiling {frac * 100:.0f}% · extracting spatial tiles from the master cloud...")

    def _on_seg_finished(self, res: dict):
        self.bar_seg_progress.setRange(0, 100)
        self.btn_seg_run.setEnabled(True)
        self.btn_seg_stop.setEnabled(False)
        self.btn_seg_stop.setText("Stop")
        self._seg_timer.stop()

        if res.get("stopped"):
            self.bar_seg_progress.setValue(0)
            self.lbl_seg_status.setText("Stopped")
            self.status_bar.showMessage("ForestFormer3D stopped by user. Progress saved.")
            self.log_console("FF3D", "Pipeline stopped. Completed tiles are preserved in tract_tiling_progress.json. Click 'Run Segmentation' to resume.", level="warn")
            return

        self.bar_seg_progress.setValue(100)
        out = res.get("out_las", "")
        self._seg_result = out
        self.btn_seg_load.setEnabled(bool(out) and os.path.exists(out))
        secs = res.get("elapsed_seconds", 0.0)
        n = res.get("n_trees")
        self.lbl_seg_status.setText("Finished")
        self.status_bar.showMessage(f"ForestFormer3D finished in {secs:.1f}s: {os.path.basename(out)}")
        self.log_console("FF3D", f"Pipeline finished in {secs:.1f}s → {out}"
                         + (f" ({n} trees)" if n else ""), level="success")

    def _on_seg_error(self, msg: str):
        self.bar_seg_progress.setRange(0, 100)
        self.bar_seg_progress.setValue(0)
        self.btn_seg_run.setEnabled(True)
        self.btn_seg_stop.setEnabled(False)
        self.btn_seg_stop.setText("Stop")
        self._seg_timer.stop()
        self.lbl_seg_status.setText("Cancelled" if getattr(self, "_seg_closing", False) else "Failed")
        self.log_console("FF3D", f"Pipeline failed: {msg}", level="error")
        if not getattr(self, "_seg_closing", False):
            QMessageBox.critical(self, "Segmentation Failed", msg)

    def load_segmentation_result(self):
        """Stream the stitched/segmented result into the Potree viewport."""
        out = getattr(self, "_seg_result", "")
        if out and os.path.exists(out):
            self.open_las_path(out)

    def _on_ai_tree_spin_changed(self, val: int):
        if hasattr(self, "spin_tree_view") and self.spin_tree_view.value() != val:
            self.spin_tree_view.blockSignals(True)
            self.spin_tree_view.setValue(val)
            self.spin_tree_view.blockSignals(False)
        self._on_tree_spin_changed(val)

    def _on_ai_neighbors_toggled(self, checked: bool):
        if hasattr(self, "spin_ai_radius"):
            self.spin_ai_radius.setEnabled(checked)
        if hasattr(self, "chk_ai_full_neighbors"):
            self.chk_ai_full_neighbors.setEnabled(checked)
        if hasattr(self, "chk_tree_neighbors") and self.chk_tree_neighbors.isChecked() != checked:
            self.chk_tree_neighbors.blockSignals(True)
            self.chk_tree_neighbors.setChecked(checked)
            self.chk_tree_neighbors.blockSignals(False)
            self._on_tree_neighbors_toggled(checked)

    def _on_ai_radius_changed(self, val: float):
        if hasattr(self, "spin_tree_radius") and abs(self.spin_tree_radius.value() - val) > 1e-4:
            self.spin_tree_radius.blockSignals(True)
            self.spin_tree_radius.setValue(val)
            self.spin_tree_radius.blockSignals(False)

    def _on_tree_radius_changed(self, val: float):
        if hasattr(self, "spin_ai_radius") and abs(self.spin_ai_radius.value() - val) > 1e-4:
            self.spin_ai_radius.blockSignals(True)
            self.spin_ai_radius.setValue(val)
            self.spin_ai_radius.blockSignals(False)

    # Ribbon Event Handlers
    def _on_ribbon_category_clicked(self, idx: int):
        self.ribbon_stack.setCurrentIndex(idx)
        if idx == 2:  # Layers tab
            if hasattr(self, "sidebar_tabs"):
                self.sidebar_tabs.setCurrentIndex(0)
        elif idx in (4, 5):  # Filter tab (4) or AI tab (5)
            if hasattr(self, "sidebar_tabs"):
                self.sidebar_tabs.setCurrentIndex(1)

    def _on_ribbon_shape_changed(self):
        shape = self.ribbon_combo_shape.currentData()
        self.set_point_shape(shape)

    def _on_ribbon_sizing_changed(self):
        stype = self.ribbon_combo_sizing.currentData()
        self.set_point_size_type(stype)

    def _on_ribbon_size_slider_changed(self, ival: int):
        fval = round(ival / 10.0, 2)
        self.ribbon_spin_size.blockSignals(True)
        self.ribbon_spin_size.setValue(fval)
        self.ribbon_spin_size.blockSignals(False)
        if hasattr(self, "slider_layer_size"):
            self.slider_layer_size.blockSignals(True)
            self.slider_layer_size.setValue(ival)
            self.slider_layer_size.blockSignals(False)
        if hasattr(self, "lbl_layer_size_val"):
            self.lbl_layer_size_val.setText(f"{fval:.2f}")
        self.set_point_size(fval)

    def _on_ribbon_size_spin_changed(self, fval: float):
        ival = int(round(fval * 10))
        self.ribbon_slider_size.blockSignals(True)
        self.ribbon_slider_size.setValue(ival)
        self.ribbon_slider_size.blockSignals(False)
        if hasattr(self, "slider_layer_size"):
            self.slider_layer_size.blockSignals(True)
            self.slider_layer_size.setValue(ival)
            self.slider_layer_size.blockSignals(False)
        if hasattr(self, "lbl_layer_size_val"):
            self.lbl_layer_size_val.setText(f"{fval:.2f}")
        self.set_point_size(fval)

    def _on_ribbon_splat_changed(self):
        quality = self.ribbon_combo_splat.currentData()
        self.set_splat_quality(quality)

    def _on_ribbon_budget_changed(self):
        budget = self.ribbon_combo_budget.currentData()
        self.set_point_budget(budget)

    def _on_ribbon_edl_toggled(self, checked: bool):
        self.ribbon_spin_radius.setEnabled(checked)
        self.ribbon_spin_strength.setEnabled(checked)
        self.set_edl_enabled(checked)

    def _on_ribbon_color_changed(self):
        attr = self.ribbon_combo_color.currentData()
        self._sync_color_combos(attr)
        self.set_color_mode(attr)

    def _sync_viewer_render_widgets(self, info):
        """Mirror the scene-wide half of a render mode into the Appearance tab.

        Budget, minimum node size, splat quality and EDL belong to the viewer rather
        than to a layer, so the per-layer sync cannot reach them.  Without this the
        Settings combo says Quality while the Appearance tab still reads 2.5 M / 10 px.
        """
        for name, key in (("ribbon_combo_budget", "pointBudget"),
                          ("ribbon_combo_node", "minNodeSize"),
                          ("ribbon_combo_splat", "splatQuality")):
            combo = getattr(self, name, None)
            if combo is None or info.get(key) is None:
                continue
            idx = combo.findData(info[key])
            if idx >= 0:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)
        chk = getattr(self, "ribbon_chk_edl", None)
        if chk is not None and info.get("edlEnabled") is not None:
            chk.blockSignals(True)
            chk.setChecked(bool(info["edlEnabled"]))
            chk.blockSignals(False)

    def _on_ribbon_render_mode_changed(self):
        """Performance / Balanced / Quality, applied to every layer at once.

        The viewer hands back the layer list, so the Appearance tab's shape, sizing and size
        widgets land on the new mode's values; a second read pulls the scene-wide half
        (budget, node size, splat quality, EDL) so nothing in the ribbon is left stale.
        """
        mode = self.ribbon_combo_render_mode.currentData()

        def apply_layers(layers):
            self._render_layer_rows(layers if isinstance(layers, list) else [])
            self._run_js(
                "window.getRenderSettings ? window.getRenderSettings() : null;",
                lambda settings: self._sync_viewer_render_widgets(
                    settings if isinstance(settings, dict) else {}))

        self._run_js(
            f"window.setRenderMode({json.dumps(mode)});", apply_layers)

    def _on_ribbon_bg_changed(self):
        bg = self.ribbon_combo_bg.currentData()
        self.set_background(bg)

    def activate_web_tool(self, tool_name: str):
        if tool_name == "clear":
            self.clear_selection()
            return
        # Re-clicking the active lasso/box/pick/measure tool turns it off, back to navigation.
        prev_tool = getattr(self, "_active_tool", "nav")
        if self._active_tool == tool_name and tool_name in ("polygon", "box", "inspect", "measure"):
            tool_name = "nav"
        self._active_tool = tool_name
        self._run_js(f"window.setActiveTool('{tool_name}');")
        self._sync_tool_buttons()
        if tool_name == "measure":
            self.log_console("MEASURE", "Measure tool active — Hold Ctrl and click 2 points to measure 3D distance.", level="info")
        elif prev_tool == "measure" and tool_name != "measure":
            self.log_console("MEASURE", "Measure tool deactivated.", level="info")

    def _sync_tool_buttons(self):
        """Keep the ribbon tool buttons' checked state in sync with the viewer mode."""
        for name, btn in self._tool_buttons.items():
            btn.blockSignals(True)
            is_active = (name == self._active_tool) or (self._active_tool == "measure" and name in ("measure", "forestry_measure"))
            btn.setChecked(is_active)
            btn.blockSignals(False)

    # -------------------------------------------------------------------------
    # Crown ribbon page: semantic-guided Crown Extraction from segmentation
    # -------------------------------------------------------------------------
    def _create_ribbon_crown_page(self) -> QWidget:
        page = QFrame()
        page.setFixedHeight(92)
        h_layout = QHBoxLayout(page)
        h_layout.setContentsMargins(8, 6, 8, 6)
        h_layout.setSpacing(8)

        def _lbl(text):
            l = QLabel(text)
            l.setProperty("class", "ribbonLabel")
            return l

        def _spin(minv, maxv, val, step=0.25, suffix="", width=60):
            s = QDoubleSpinBox()
            s.setProperty("class", "ribbonSpin")
            s.setRange(minv, maxv)
            s.setValue(val)
            s.setSingleStep(step)
            s.setDecimals(2)
            if suffix:
                s.setSuffix(suffix)
            s.setMinimumWidth(width - 10)
            return s

        def _ispin(minv, maxv, val, width=52):
            s = QSpinBox()
            s.setProperty("class", "ribbonSpin")
            s.setRange(minv, maxv)
            s.setValue(val)
            s.setMinimumWidth(width - 10)
            return s

        def _group():
            grp = QFrame()
            grp.setProperty("class", "ribbonGroup")
            grp.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            v = QVBoxLayout(grp)
            v.setContentsMargins(10, 6, 10, 6)
            v.setSpacing(3)
            return grp, v

        def _title(v, text):
            t = QLabel(text)
            t.setAlignment(Qt.AlignmentFlag.AlignCenter)
            t.setProperty("class", "ribbonTitle")
            v.addWidget(t)

        # ---- 1. Crown Extraction Actions ----------------------------------
        grp_act, v_act = _group()
        row_act = QHBoxLayout()
        row_act.setSpacing(5)

        self.btn_crown_extract = QPushButton("Crown Extraction")
        self.btn_crown_extract.setObjectName("btnCrownExtract")
        self.btn_crown_extract.setFixedHeight(28)
        self.btn_crown_extract.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_crown_extract.setToolTip(
            "Extract canopy crown polygons per tree using semantic_pred (leaf vs wood/ground) and segmentation IDs"
        )
        self.btn_crown_extract.setStyleSheet("""
            QPushButton#btnCrownExtract {
                background-color: #059669;
                border: 1px solid #10b981;
                color: #ffffff;
                font-size: 11px;
                font-weight: 700;
                padding: 4px 12px;
                border-radius: 4px;
            }
            QPushButton#btnCrownExtract:hover {
                background-color: #10b981;
                border-color: #34d399;
            }
            QPushButton#btnCrownExtract:pressed {
                background-color: #047857;
            }
            QPushButton#btnCrownExtract:disabled {
                background-color: #14352a;
                border: 1px solid #0f5132;
                color: #4ade80;
            }
        """)
        self.btn_crown_extract.clicked.connect(self.run_crown_extraction_action)

        self.btn_crown_stop = QPushButton("Stop")
        self.btn_crown_stop.setObjectName("btnCrownStop")
        self.btn_crown_stop.setFixedHeight(28)
        self.btn_crown_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_crown_stop.setEnabled(False)
        self.btn_crown_stop.setStyleSheet("""
            QPushButton#btnCrownStop {
                background-color: #dc2626;
                border: 1px solid #ef4444;
                color: #ffffff;
                font-size: 11px;
                font-weight: 700;
                padding: 4px 10px;
                border-radius: 4px;
            }
            QPushButton#btnCrownStop:hover {
                background-color: #ef4444;
                border-color: #f87171;
            }
            QPushButton#btnCrownStop:disabled {
                background-color: #1e293b;
                border: 1px solid #334764;
                color: #475569;
            }
        """)
        self.btn_crown_stop.clicked.connect(self.stop_crown_extraction_action)

        self.btn_crown_clear = QPushButton("Clear")
        self.btn_crown_clear.setProperty("class", "ribbonToolBtn")
        self.btn_crown_clear.setFixedHeight(28)
        self.btn_crown_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_crown_clear.setEnabled(False)
        self.btn_crown_clear.clicked.connect(lambda: self.clear_crown_polygons_action(silent=False))

        row_act.addWidget(self.btn_crown_extract)
        row_act.addWidget(self.btn_crown_stop)
        row_act.addWidget(self.btn_crown_clear)
        v_act.addLayout(row_act)

        row_prog = QHBoxLayout()
        row_prog.setSpacing(6)
        self.bar_crown_progress = QProgressBar()
        self.bar_crown_progress.setRange(0, 100)
        self.bar_crown_progress.setValue(0)
        self.bar_crown_progress.setTextVisible(False)
        self.bar_crown_progress.setFixedHeight(8)
        self.bar_crown_progress.setFixedWidth(110)
        self.bar_crown_progress.setStyleSheet("""
            QProgressBar {
                background-color: #0b111c;
                border: 1px solid #283952;
                border-radius: 4px;
            }
            QProgressBar::chunk {
                background-color: #10b981;
                border-radius: 3px;
            }
        """)
        self.lbl_crown_status = _lbl("Ready")
        row_prog.addWidget(self.bar_crown_progress)
        row_prog.addWidget(self.lbl_crown_status, 1)
        v_act.addLayout(row_prog)

        _title(v_act, "CROWN EXTRACTION")
        h_layout.addWidget(grp_act)

        # ---- 2. Extraction Parameters -------------------------------------
        grp_param, v_param = _group()
        grid_param = QGridLayout()
        grid_param.setHorizontalSpacing(5)
        grid_param.setVerticalSpacing(3)

        self.combo_crown_semantic = QComboBox()
        self.combo_crown_semantic.setProperty("class", "ribbonCombo")
        self.combo_crown_semantic.addItem("Leaf / Crown (sem=2)", "leaf")
        self.combo_crown_semantic.addItem("Wood + Crown (sem=1,2)", "wood_and_leaf")
        self.combo_crown_semantic.addItem("All Tree Points", "all")
        self.combo_crown_semantic.setToolTip(
            "Filter points using semantic_pred: separate canopy leaves (2) from trunks/twigs (1) and ground (0)"
        )

        self.combo_crown_method = QComboBox()
        self.combo_crown_method.setProperty("class", "ribbonCombo")
        self.combo_crown_method.addItem("Concave (Alpha)", "concave")
        self.combo_crown_method.addItem("Convex Hull", "convex")
        self.combo_crown_method.currentIndexChanged.connect(self._on_crown_method_changed)

        self.spin_crown_alpha = _spin(0.3, 15.0, 1.5, 0.25, " m", width=66)
        self.spin_crown_alpha.setToolTip("Concave alpha radius (smaller hugs crown indentations tighter)")
        self.spin_crown_min_pts = _ispin(3, 500, 15, width=54)
        self.spin_crown_min_pts.setToolTip("Minimum semantic crown points required per tree")
        self.spin_crown_simplify = _spin(0.0, 2.0, 0.15, 0.05, " m", width=66)
        self.spin_crown_simplify.setToolTip("Polygon simplification tolerance (0 = unsimplified boundary)")

        grid_param.addWidget(_lbl("Points:"), 0, 0)
        grid_param.addWidget(self.combo_crown_semantic, 0, 1, 1, 3)
        grid_param.addWidget(_lbl("Alpha:"), 0, 4)
        grid_param.addWidget(self.spin_crown_alpha, 0, 5)

        grid_param.addWidget(_lbl("Shape:"), 1, 0)
        grid_param.addWidget(self.combo_crown_method, 1, 1)
        grid_param.addWidget(_lbl("Min pts:"), 1, 2)
        grid_param.addWidget(self.spin_crown_min_pts, 1, 3)
        grid_param.addWidget(_lbl("Simplify:"), 1, 4)
        grid_param.addWidget(self.spin_crown_simplify, 1, 5)

        v_param.addLayout(grid_param)
        _title(v_param, "EXTRACTION PARAMETERS")
        h_layout.addWidget(grp_param)

        # ---- 3. Polygon Display -------------------------------------------
        grp_disp, v_disp = _group()
        grid_disp = QGridLayout()
        grid_disp.setHorizontalSpacing(6)
        grid_disp.setVerticalSpacing(3)

        self.chk_crown_visible = QCheckBox("Show")
        self.chk_crown_visible.setChecked(True)
        self.chk_crown_visible.setStyleSheet("font-size: 11px; color: #e2e8f0;")
        self.chk_crown_visible.toggled.connect(self._on_crown_display_changed)

        self.chk_crown_fill = QCheckBox("Fill")
        self.chk_crown_fill.setChecked(True)
        self.chk_crown_fill.setStyleSheet("font-size: 11px; color: #e2e8f0;")
        self.chk_crown_fill.toggled.connect(self._on_crown_display_changed)

        self.chk_crown_labels = QCheckBox("Labels")
        self.chk_crown_labels.setChecked(False)
        self.chk_crown_labels.setStyleSheet("font-size: 11px; color: #e2e8f0;")
        self.chk_crown_labels.toggled.connect(self._on_crown_display_changed)

        self.combo_crown_height = QComboBox()
        self.combo_crown_height.setProperty("class", "ribbonCombo")
        self.combo_crown_height.addItem("Crown Top", "top")
        self.combo_crown_height.addItem("Crown Mean", "mean")
        self.combo_crown_height.addItem("Crown Base", "base")
        self.combo_crown_height.currentIndexChanged.connect(self._on_crown_display_changed)

        self.spin_crown_opacity = _spin(0.05, 0.90, 0.25, 0.05, "", width=58)
        self.spin_crown_opacity.valueChanged.connect(self._on_crown_display_changed)

        row_chk = QHBoxLayout()
        row_chk.setSpacing(8)
        row_chk.addWidget(self.chk_crown_visible)
        row_chk.addWidget(self.chk_crown_fill)
        row_chk.addWidget(self.chk_crown_labels)
        row_chk.addStretch()
        grid_disp.addLayout(row_chk, 0, 0, 1, 4)

        grid_disp.addWidget(_lbl("Height:"), 1, 0)
        grid_disp.addWidget(self.combo_crown_height, 1, 1)
        grid_disp.addWidget(_lbl("Opacity:"), 1, 2)
        grid_disp.addWidget(self.spin_crown_opacity, 1, 3)

        v_disp.addLayout(grid_disp)
        _title(v_disp, "POLYGON DISPLAY")
        h_layout.addWidget(grp_disp)

        # ---- 4. Map & Export ----------------------------------------------
        grp_exp, v_exp = _group()
        row_map = QHBoxLayout()
        row_map.setSpacing(4)

        self.btn_crown_map = QPushButton("2D Map View")
        self.btn_crown_map.setProperty("class", "ribbonToolBtn")
        self.btn_crown_map.setCheckable(True)
        self.btn_crown_map.setFixedHeight(24)
        self.btn_crown_map.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_crown_map.setToolTip("Display extracted crown polygons on an interactive 2D Satellite / OSM / XY map")
        self.btn_crown_map.toggled.connect(self.toggle_crown_map_action)

        self.btn_crown_top_view = QPushButton("Top-Down 3D")
        self.btn_crown_top_view.setProperty("class", "ribbonToolBtn")
        self.btn_crown_top_view.setFixedHeight(24)
        self.btn_crown_top_view.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_crown_top_view.setToolTip("Move the 3D camera straight overhead for a top-down canopy view")
        self.btn_crown_top_view.clicked.connect(self.crown_top_down_view_action)

        row_map.addWidget(self.btn_crown_map)
        row_map.addWidget(self.btn_crown_top_view)
        v_exp.addLayout(row_map)

        self.btn_crown_export = QPushButton("Export GeoJSON / CSV...")
        self.btn_crown_export.setProperty("class", "ribbonToolBtn")
        self.btn_crown_export.setFixedHeight(24)
        self.btn_crown_export.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_crown_export.setEnabled(False)
        self.btn_crown_export.clicked.connect(self.export_crown_polygons_action)
        v_exp.addWidget(self.btn_crown_export)
        _title(v_exp, "MAP & EXPORT")
        h_layout.addWidget(grp_exp)

        h_layout.addStretch()
        return page

    def _on_crown_method_changed(self):
        if hasattr(self, "combo_crown_method") and hasattr(self, "spin_crown_alpha"):
            self.spin_crown_alpha.setEnabled(self.combo_crown_method.currentData() == "concave")

    def _crown_display_payload(self) -> dict:
        return {
            "visible": bool(self.chk_crown_visible.isChecked()) if hasattr(self, "chk_crown_visible") else True,
            "showFill": bool(self.chk_crown_fill.isChecked()) if hasattr(self, "chk_crown_fill") else True,
            "showLabels": bool(self.chk_crown_labels.isChecked()) if hasattr(self, "chk_crown_labels") else False,
            "heightMode": self.combo_crown_height.currentData() if hasattr(self, "combo_crown_height") else "top",
            "fillOpacity": float(self.spin_crown_opacity.value()) if hasattr(self, "spin_crown_opacity") else 0.25,
        }

    def _on_crown_display_changed(self, *_):
        style = self._crown_display_payload()
        self._run_js(f"if (window.setCrownPolygonsStyle) window.setCrownPolygonsStyle({json.dumps(style)});")

    def run_crown_extraction_action(self):
        """Extract 2D/3D crown polygons for the loaded dataset on a worker thread."""
        if getattr(self, "crown_worker", None) is not None and self.crown_worker.isRunning():
            return

        if hasattr(self, "btn_tab_crown") and hasattr(self, "ribbon_stack"):
            self.btn_tab_crown.setChecked(True)
            self.ribbon_stack.setCurrentIndex(7)

        las_path = self.current_las_path or (self.manager.las_path if self.manager else None)
        las_data = self.manager.las_data if self.manager else None
        if not las_path and las_data is None:
            msg = "Open a segmented LAS/LAZ point cloud first."
            if hasattr(self, "lbl_crown_status"):
                self.lbl_crown_status.setText("No cloud loaded")
            self.status_bar.showMessage(msg, 6000)
            self.log_console("CROWN", msg, level="warn")
            self._set_console_open(True)
            return

        sem_mode = self.combo_crown_semantic.currentData()
        method = self.combo_crown_method.currentData()
        alpha = float(self.spin_crown_alpha.value())
        min_pts = int(self.spin_crown_min_pts.value())
        simplify_tol = float(self.spin_crown_simplify.value())

        self.crown_worker = CrownExtractionWorker(
            las_path,
            las_data=las_data,
            semantic_mode=sem_mode,
            method=method,
            alpha=alpha,
            min_points=min_pts,
            simplify_tol=simplify_tol,
        )
        self.crown_worker.progress.connect(self._on_crown_progress)
        self.crown_worker.finished.connect(self._on_crown_finished)
        self.crown_worker.error.connect(self._on_crown_error)
        self.crown_worker.cancelled.connect(self._on_crown_cancelled)

        self.btn_crown_extract.setEnabled(False)
        self.btn_crown_stop.setEnabled(True)
        self.btn_crown_export.setEnabled(False)
        self.bar_crown_progress.setValue(0)
        self.lbl_crown_status.setText("Extracting...")
        src_name = os.path.basename(las_path) if las_path else "in-memory cloud"
        self.log_console(
            "CROWN",
            f"Started Crown Extraction on {src_name} (points={sem_mode}, shape={method}, "
            f"alpha={alpha:.2f}m, min_pts={min_pts}, simplify={simplify_tol:.2f}m)",
            level="info",
        )
        self.crown_worker.start()

    def stop_crown_extraction_action(self):
        worker = getattr(self, "crown_worker", None)
        if worker is None or not worker.isRunning():
            return
        self.btn_crown_stop.setEnabled(False)
        self.lbl_crown_status.setText("Stopping...")
        worker.stop()

    def _on_crown_progress(self, pct: int, msg: str):
        if hasattr(self, "bar_crown_progress"):
            self.bar_crown_progress.setValue(max(0, min(100, int(pct))))
        if hasattr(self, "lbl_crown_status"):
            self.lbl_crown_status.setText(f"{int(pct)}%")
        self.status_bar.showMessage(msg, 4000)

    def _on_crown_finished(self, result: dict):
        self._crown_result = result
        if self.manager:
            self.manager.set_crown_polygons(result)

        if hasattr(self, "btn_crown_extract"):
            self.btn_crown_extract.setEnabled(True)
        if hasattr(self, "btn_crown_stop"):
            self.btn_crown_stop.setEnabled(False)
        if hasattr(self, "bar_crown_progress"):
            self.bar_crown_progress.setValue(100)

        summary = result.get("summary") or {}
        count = int(summary.get("count", 0))
        skipped = int(summary.get("skipped_trees", 0))
        total_area = float(summary.get("total_area_m2", 0.0))
        mean_area = float(summary.get("mean_area_m2", 0.0))
        elapsed = float(summary.get("elapsed_s", 0.0))

        if hasattr(self, "btn_crown_clear"):
            self.btn_crown_clear.setEnabled(count > 0)
        if hasattr(self, "btn_crown_export"):
            self.btn_crown_export.setEnabled(count > 0)
        if hasattr(self, "btn_crown_map") and count > 0:
            self.btn_crown_map.setEnabled(True)
        if hasattr(self, "btn_crown_top_view") and count > 0:
            self.btn_crown_top_view.setEnabled(True)

        if hasattr(self, "lbl_crown_status"):
            self.lbl_crown_status.setText(f"{count:,} crowns · {total_area:,.1f} m²")

        msg = (
            f"Extracted {count:,} crown polygons ({total_area:,.1f} m² total, "
            f"avg {mean_area:.1f} m², skipped {skipped:,}) in {elapsed:.2f}s."
        )
        self.status_bar.showMessage(msg, 8000)
        self.log_console("CROWN", msg, level="success" if count > 0 else "warn")

        style = self._crown_display_payload()
        self._run_js(f"if (window.setCrownPolygonsStyle) window.setCrownPolygonsStyle({json.dumps(style)});")
        self._run_js("if (window.loadCrownPolygonsFromServer) window.loadCrownPolygonsFromServer();")

    def _on_crown_error(self, msg: str):
        if hasattr(self, "btn_crown_extract"):
            self.btn_crown_extract.setEnabled(True)
        if hasattr(self, "btn_crown_stop"):
            self.btn_crown_stop.setEnabled(False)
        if hasattr(self, "bar_crown_progress"):
            self.bar_crown_progress.setValue(0)
        if hasattr(self, "lbl_crown_status"):
            self.lbl_crown_status.setText("Error")
        self.status_bar.showMessage(f"Crown extraction error: {msg}", 8000)
        self.log_console("CROWN", f"Crown extraction failed: {msg}", level="error")
        self._set_console_open(True)

    def _on_crown_cancelled(self):
        if hasattr(self, "btn_crown_extract"):
            self.btn_crown_extract.setEnabled(True)
        if hasattr(self, "btn_crown_stop"):
            self.btn_crown_stop.setEnabled(False)
        if hasattr(self, "bar_crown_progress"):
            self.bar_crown_progress.setValue(0)
        if hasattr(self, "lbl_crown_status"):
            self.lbl_crown_status.setText("Cancelled")
        self.status_bar.showMessage("Crown extraction cancelled.", 5000)
        self.log_console("CROWN", "Crown extraction cancelled.", level="warn")

    def clear_crown_polygons_action(self, silent: bool = False):
        self._crown_result = None
        if self.manager:
            self.manager.clear_crown_polygons()
        if hasattr(self, "btn_crown_clear"):
            self.btn_crown_clear.setEnabled(False)
        if hasattr(self, "btn_crown_export"):
            self.btn_crown_export.setEnabled(False)
        if hasattr(self, "bar_crown_progress"):
            self.bar_crown_progress.setValue(0)
        if hasattr(self, "lbl_crown_status"):
            self.lbl_crown_status.setText("Ready")
        self._run_js("if (window.clearCrownPolygons) window.clearCrownPolygons();")
        if not silent:
            self.status_bar.showMessage("Cleared crown polygon overlay.", 4000)
            self.log_console("CROWN", "Cleared crown polygon overlay.", level="info")

    def export_crown_polygons_action(self):
        if not self._crown_result or not (self._crown_result.get("crowns")):
            self.status_bar.showMessage("No extracted crown polygons to export.", 5000)
            return

        src = self.current_las_path or self._crown_result.get("source") or ""
        stem = os.path.splitext(os.path.basename(src))[0] if src else "dataset"
        ws = getattr(self, "workspace", None)
        out_dir = ws.root if ws is not None else (os.path.dirname(src) if src else os.getcwd())
        default_path = os.path.join(out_dir, f"{stem}_crowns.geojson")

        save_path = self._save_file(
            "Export Crown Polygons (Point Cloud)",
            default_path,
            "GeoJSON Polygons (*.geojson);;CSV Table with WKT (*.csv)",
        )
        if not save_path:
            return

        try:
            from crown_extractor import export_crowns_csv, export_crowns_geojson
            h_mode = self.combo_crown_height.currentData() if hasattr(self, "combo_crown_height") else "top"
            if save_path.lower().endswith(".csv"):
                written = export_crowns_csv(self._crown_result, save_path)
            else:
                if not save_path.lower().endswith((".geojson", ".json")):
                    save_path += ".geojson"
                written = export_crowns_geojson(self._crown_result, save_path, include_z=True, height_mode=h_mode)
            msg = f"Exported {written:,} crown polygons to {save_path}"
            self.status_bar.showMessage(msg, 7000)
            self.log_console("CROWN", msg, level="success")
        except Exception as exc:
            self.status_bar.showMessage(f"Export failed: {exc}", 7000)
            self.log_console("CROWN", f"Export failed: {exc}", level="error")

    def toggle_crown_map_action(self, checked: Optional[bool] = None):
        """Show or hide the interactive 2D OpenLayers Crown Map overlay."""
        if checked is None:
            is_open = not bool(self.btn_crown_map.isChecked()) if hasattr(self, "btn_crown_map") else True
            if hasattr(self, "btn_crown_map"):
                self.btn_crown_map.blockSignals(True)
                self.btn_crown_map.setChecked(is_open)
                self.btn_crown_map.blockSignals(False)
        else:
            is_open = bool(checked)
        self._run_js(f"if (window.openCrownMap) window.openCrownMap({'true' if is_open else 'false'});")

    def crown_top_down_view_action(self):
        """Move the Potree 3D camera straight overhead centered on extracted crown polygons."""
        self._run_js("if (window.crownTopDownView) window.crownTopDownView();")

    def _on_crown_map_toggled_from_web(self, data: dict):
        is_open = bool((data or {}).get("open", False))
        if hasattr(self, "btn_crown_map"):
            self.btn_crown_map.blockSignals(True)
            self.btn_crown_map.setChecked(is_open)
            self.btn_crown_map.blockSignals(False)

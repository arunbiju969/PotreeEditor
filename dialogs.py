"""Modal dialogs owned by the Forestry/Segmentation workflow.

Extracted from app_window.py (P2#14 migration step 2): both dialogs are
self-contained (they receive their data through constructor arguments and
report the user's choice back), with no MainWindow state beyond `parent`
for window modality. Re-exported from app_window for backwards
compatibility.
"""
import os
from typing import Optional

from PyQt6.QtWidgets import (
    QDialog, QLabel, QPushButton, QSpinBox, QVBoxLayout, QHBoxLayout,
    QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox, QCheckBox,
    QGroupBox, QAbstractItemView, QFrame, QComboBox, QDoubleSpinBox,
)
from PyQt6.QtGui import QColor
from PyQt6.QtCore import Qt

from settings_store import SettingsStore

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
        lbl_desc.setStyleSheet(theme.HINT)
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



"""Background QThread workers and the bridge signal bus.

Extracted from app_window.py (P2#14 migration step 1): these classes own no
widget state — they run manager/engine/extraction work off the GUI thread and
report through Qt signals, which MainWindow connects on the queued (thread-
safe) path. Re-exported from app_window for backwards compatibility.
"""
import os
import threading
import time
from typing import Optional, Any

from PyQt6.QtCore import pyqtSignal, QObject, QThread

from pointcloud_manager import PointCloudManager
from reconstruction import fit_trunk_cylinder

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
            from trunk_flatten import build_circle_stack
            pts = self.manager.get_trunk_points(self.itc, with_intensity=True)
            if pts is None or len(pts) == 0:
                self.finished.emit({"itc": self.itc, "bands": [], "axis": None})
                return
            # One shared pipeline (intensity cut → slabs → branches → radius
            # window); the standalone viewer calls the same function, so the
            # two can no longer drift apart.
            bands, _kept, axis = build_circle_stack(
                pts, band=self.band, rmin=self.rmin, rmax=self.rmax,
                min_intensity=15000)
            self.finished.emit({"itc": self.itc, "bands": bands, "axis": axis})
        except Exception as e:
            self.error.emit(str(e))



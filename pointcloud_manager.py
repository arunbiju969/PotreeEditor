"""
Point Cloud Data Manager for the Hybrid Viewer.
Handles loading LAS/LAZ files, spatial queries, optimistic visual staging,
attribute/classification/ITC modifications, and high-performance streaming commit.
"""

import copy
import functools
import json
import math
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Callable
import numpy as np
import laspy
from matplotlib.path import Path as MplPath


def _synchronized(method):
    """Serialize access to shared state across the GUI thread, HTTP handler
    threads and the commit QThread (all mutate the same manager)."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class PointCloudManager:
    def __init__(self):
        self._lock = threading.RLock()
        # Which master the in-flight background index scan belongs to, and the
        # thread itself. load_las_header runs twice per open (workspace bind,
        # then the viewport load), so without this the stream is scanned twice.
        self._indexing_path: Optional[str] = None
        self._indexing_thread: Optional[threading.Thread] = None
        # The file whose index chain (chunk scan -> tree scan) is running right
        # now; cleared when the chain finishes. Distinct from _indexing_thread,
        # which also points at an already-finished chunk scan while its tree
        # scan is still chained. _indexing_path alone cannot answer "is a scan
        # for THIS file in flight", because load_las_header sets it earlier.
        self._indexing_active_path: Optional[str] = None
        self.las_path: Optional[str] = None
        self.workspace = None      # workspace.Workspace of the open master (set by MainWindow)
        self.header_info: Optional[Dict[str, Any]] = None
        self.las_data: Optional[laspy.LasData] = None
        self.selected_indices: np.ndarray = np.array([], dtype=int)
        self.has_unsaved_changes: bool = False
        self.staged_edits: List[Dict[str, Any]] = []
        self.current_selection: Optional[Dict[str, Any]] = None
        # D1: bounded LRU cache for tree/all-points query payloads. Keys are
        # tree cache keys (int/tuple) or "all_points_<n>" strings; oldest
        # entries are evicted once maxsize is exceeded so repeated queries on
        # different trees cannot grow RAM without bound.
        self._tree_cache: "OrderedDict[Any, Dict[str, Any]]" = OrderedDict()
        self._tree_cache_maxsize: int = 32
        # D1: refuse to escalate to a full in-RAM read (load_las) for clouds
        # larger than this many points; use streaming queries instead.
        self.max_full_read_points: int = 60_000_000
        # C1: single-commit guard. commit_staged_edits holds the global lock
        # only to snapshot the registry and claim this flag; the streaming pass
        # runs outside the lock, so other synchronized calls stay responsive.
        self._commit_in_progress: bool = False
        # C9: cap on concurrently running prefetch_tree workers.
        self._prefetch_lock = threading.Lock()
        self._prefetch_inflight: set = set()
        self._prefetch_max_inflight: int = 4
        # B4: streaming fallback chunk size for index-less tree queries. The
        # 2-empty-chunk early exit is only sound for ITC-sorted files, so an
        # early exit is reported to callers as "truncated" (kept injectable
        # for tests).
        self._fallback_chunk_size: int = 5_000_000
        self._tree_edits_index: Dict[int, Dict[str, Any]] = {}
        self.settings_store = None
        self.potree_dir: Optional[str] = None
        self._chunk_index: Optional[List[Dict[str, Any]]] = None
        self._tree_index: Optional[Dict[int, List[int]]] = None
        self._indexing_callbacks: List[Callable[[Dict[str, Any]], None]] = []
        self._is_indexing: bool = False
        self._indexing_stage: str = "idle"
        self._last_indexing_event: Optional[Dict[str, Any]] = None
        self.crown_polygons: Optional[Dict[str, Any]] = None

    @_synchronized
    def set_crown_polygons(self, data: Optional[Dict[str, Any]]):
        """Store extracted crown polygons payload served at /api/crowns."""
        self.crown_polygons = data

    @_synchronized
    def clear_crown_polygons(self):
        """Clear stored crown polygons."""
        self.crown_polygons = None

    def add_indexing_callback(self, cb: Callable[[Dict[str, Any]], None]):
        """Register a callback for automatic background indexing lifecycle and progress events."""
        if cb not in self._indexing_callbacks:
            self._indexing_callbacks.append(cb)
            if self._last_indexing_event:
                try:
                    cb(self._last_indexing_event)
                except Exception:
                    pass

    def _notify_indexing(self, event_type: str, **kwargs):
        """Dispatch indexing event payload to all registered callbacks."""
        payload = {"type": event_type, "is_indexing": self._is_indexing, **kwargs}
        self._last_indexing_event = payload
        for cb in list(self._indexing_callbacks):
            try:
                cb(payload)
            except Exception as e:
                print(f"[PointCloudManager] Error in indexing callback: {e}")

    def get_indexing_status(self) -> Dict[str, Any]:
        """Return the current background indexing status."""
        return {
            "is_indexing": getattr(self, "_is_indexing", False),
            "stage": getattr(self, "_indexing_stage", "idle"),
            "has_chunk_index": self._chunk_index is not None,
            "has_tree_index": self._tree_index is not None,
            "chunk_count": len(self._chunk_index) if self._chunk_index else 0,
            "tree_count": len(self._tree_index) if self._tree_index else 0,
            "last_event": getattr(self, "_last_indexing_event", None)
        }

    def get_tree_ids(self) -> List[int]:
        """Ascending list of the ITC/tree IDs present in the loaded cloud.

        Sourced from the exact tree index. Tree IDs are not always contiguous
        (deleted or merged crowns leave gaps), so callers that step through trees
        should prefer this over `id + 1`. Empty when the index is not built yet
        or if the point cloud contains no ITC tree segmentation.
        """
        with self._lock:
            if self._tree_index:
                return sorted(self._tree_index.keys())
            if self.las_data is not None:
                extra_dims = [d.name for d in self.las_data.point_format.dimensions]
                itc_name = next((n for n in ("itc", "treeID", "tree_id") if n in extra_dims), None)
                if itc_name is not None:
                    tids = np.unique(np.asarray(getattr(self.las_data, itc_name)))
                    return sorted([int(tid) for tid in tids if tid > 0])
        return []

    @property
    def xyz(self) -> Optional[np.ndarray]:
        """Backward-compatible on-demand coordinate array. Not stored permanently in RAM."""
        if self.las_data is None:
            return None
        return np.vstack((self.las_data.x, self.las_data.y, self.las_data.z)).T

    @_synchronized
    def load_las_header(self, path: str) -> Dict[str, Any]:
        """
        Instantly read LAS/LAZ header metadata in milliseconds without decompressing point records.
        Enables instant file opening (<0.1s) and low-memory footprint (~200MB) for massive point clouds.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")

        print(f"[PointCloudManager] Reading LAS header: {path}...")
        with laspy.open(path) as reader:
            hdr = reader.header
            total_points = hdr.point_count
            bounds = {
                "min": [float(hdr.x_min), float(hdr.y_min), float(hdr.z_min)],
                "max": [float(hdr.x_max), float(hdr.y_max), float(hdr.z_max)]
            }
            scales = [float(s) for s in hdr.scales]
            offsets = [float(o) for o in hdr.offsets]

            all_dims = [dim.name for dim in hdr.point_format.dimensions]
            extra_dims = [dim.name for dim in hdr.point_format.extra_dimensions]
            has_itc = any(d in all_dims for d in ("itc", "treeID", "tree_id"))

            info = {
                "path": path,
                "filename": os.path.basename(path),
                "total_points": total_points,
                "bounds": bounds,
                "scales": scales,
                "offsets": offsets,
                "has_itc": has_itc,
                "extra_dimensions": extra_dims,
                "dimensions": [d.name for d in hdr.point_format.dimensions],
                "is_header_only": True
            }

            prev_abs = os.path.abspath(self.las_path) if self.las_path else None
            if prev_abs != os.path.abspath(path):
                self.crown_polygons = None
            self.las_path = path
            self.header_info = info
            self.las_data = None
            self.selected_indices = np.array([], dtype=int)
            self._tree_cache.clear()
            idx_file = path + ".chunk_idx.json"
            if os.path.exists(idx_file):
                try:
                    with open(idx_file, "r") as f:
                        self._chunk_index = json.load(f)
                    print(f"[PointCloudManager] Loaded chunk index with {len(self._chunk_index)} chunks.")
                except Exception as e:
                    print(f"[PointCloudManager] Error loading chunk index: {e}")
                    self._chunk_index = None
            else:
                self._chunk_index = None

            # Load exact tree-to-chunks index if available (0ms lookup of candidate chunks)
            tree_idx_file = path + ".tree_idx.json"
            if os.path.exists(tree_idx_file):
                try:
                    with open(tree_idx_file, "r") as f:
                        self._tree_index = {int(k): v for k, v in json.load(f).items()}
                    print(f"[PointCloudManager] Loaded exact tree index with {len(self._tree_index):,} trees.")
                except Exception as e:
                    print(f"[PointCloudManager] Error loading tree index: {e}")
                    self._tree_index = None
            else:
                self._tree_index = None

            # Check if sidecars are already ready or if background indexing is required.
            # The same master is loaded twice on open (once to bind the workspace,
            # again when the viewport URL loads), and the converted-folder path
            # re-binds the master a third time. Each re-load must reuse the
            # background scan already in flight for this file instead of
            # starting a second one; only a path change cancels/retires it.
            same_file = self._indexing_active_path == os.path.abspath(path)
            if self._chunk_index is None and same_file:
                print("[PointCloudManager] Reusing the background index scan already running for this file.")
                # Keep the pill/status truthful for this second load: the scan is
                # still running, it just was not restarted.
                self._notify_indexing(
                    "started",
                    stage=self._indexing_stage or "chunks",
                    file=os.path.basename(path),
                    total_points=total_points,
                    reused=True,
                    msg="Background indexing already in progress for this file — reusing the running scan.",
                )
                return info

            if self._chunk_index is not None and (not has_itc or self._tree_index is not None):
                self._is_indexing = False
                self._indexing_stage = "ready"
                tree_cnt = len(self._tree_index) if self._tree_index else 0
                chunk_cnt = len(self._chunk_index)
                ready_msg = (
                    f"Tree spatial index ready: {tree_cnt:,} trees in {chunk_cnt} chunks."
                    if tree_cnt > 0 else f"Spatial chunk index ready ({chunk_cnt} chunks)."
                )
                self._notify_indexing("ready", stage="done", chunks=chunk_cnt, trees=tree_cnt, msg=ready_msg)
            elif self._chunk_index is None:
                self._is_indexing = True
                self._indexing_stage = "chunks"
                self._notify_indexing(
                    "started",
                    stage="chunks",
                    file=os.path.basename(path),
                    total_points=total_points,
                    msg="Automatic Background Indexing: Scanning spatial chunks (streaming fallback active)..."
                )
                self._indexing_path = os.path.abspath(path)
                self._indexing_active_path = self._indexing_path
                self._indexing_thread = threading.Thread(
                    target=self._build_chunk_index_in_background, args=(path,), daemon=True)
                self._indexing_thread.start()
            elif has_itc and self._tree_index is None:
                self._is_indexing = True
                self._indexing_stage = "trees"
                self._notify_indexing(
                    "started",
                    stage="trees",
                    file=os.path.basename(path),
                    chunks=len(self._chunk_index),
                    msg=f"Automatic Background Indexing: Indexing tree IDs across {len(self._chunk_index)} chunks..."
                )
                self._indexing_path = os.path.abspath(path)
                self._indexing_active_path = self._indexing_path
                self._indexing_thread = threading.Thread(
                    target=self._build_tree_index_in_background, args=(path,), daemon=True)
                self._indexing_thread.start()

            print(f"[PointCloudManager] Header read complete: {total_points:,} points. Has ITC: {has_itc}.")
            return info

    def _build_chunk_index_in_background(self, path: str):
        """Scans chunks in the background to build spatial bounding boxes and ITC extents."""
        try:
            chunks = []
            chunk_size = 5_000_000
            with laspy.open(path) as r:
                extra_dims = [d.name for d in r.header.point_format.dimensions]
                itc_name = next((n for n in ("itc", "treeID", "tree_id") if n in extra_dims), None)
                total_points = r.header.point_count
                total_chunks = max(1, math.ceil(total_points / chunk_size))

                self._notify_indexing(
                    "started",
                    stage="chunks",
                    file=os.path.basename(path),
                    total_points=total_points,
                    total_chunks=total_chunks,
                    msg=f"Automatic Background Indexing: Scanning spatial chunks ({total_chunks} chunks)..."
                )

                for i, chunk in enumerate(r.chunk_iterator(chunk_size)):
                    if self.las_path != path:
                        print(f"[PointCloudManager] Background indexing cancelled for {path} (active cloud changed)")
                        return
                    pt_off = i * chunk_size
                    cx_arr = np.asarray(chunk.x, dtype=np.float64)
                    cy_arr = np.asarray(chunk.y, dtype=np.float64)
                    c_info = {
                        "chunk_idx": i,
                        "point_offset": pt_off,
                        "count": len(chunk),
                        "min_x": float(cx_arr.min()),
                        "max_x": float(cx_arr.max()),
                        "min_y": float(cy_arr.min()),
                        "max_y": float(cy_arr.max()),
                    }
                    if itc_name:
                        tids = np.asarray(getattr(chunk, itc_name))
                        valid = tids[tids > 0]
                        c_info["min_itc"] = int(valid.min()) if len(valid) > 0 else 0
                        c_info["max_itc"] = int(valid.max()) if len(valid) > 0 else 0
                    else:
                        c_info["min_itc"] = 0
                        c_info["max_itc"] = 0
                    chunks.append(c_info)

                    pct = int(round((i + 1) / total_chunks * 100))
                    self._notify_indexing(
                        "progress",
                        stage="chunks",
                        current=i + 1,
                        total=total_chunks,
                        percent=pct,
                        msg=f"Automatic Background Indexing: Spatial chunk {i + 1}/{total_chunks} ({pct}%)"
                    )

            if chunks:
                with self._lock:
                    self._chunk_index = chunks
                try:
                    with open(path + ".chunk_idx.json", "w") as f:
                        json.dump(chunks, f, indent=2)
                    print(f"[PointCloudManager] Built spatial chunk index ({len(chunks)} chunks).")
                except Exception as e:
                    print(f"[PointCloudManager] Error saving chunk index: {e}")

                if itc_name:
                    # Same file stays "active": the chain continues as the
                    # tree-ID scan, which releases the claim when it ends.
                    self._build_tree_index_in_background(path)
                else:
                    self._is_indexing = False
                    self._indexing_stage = "ready"
                    self._notify_indexing(
                        "completed",
                        stage="done",
                        chunks=len(chunks),
                        trees=0,
                        msg=f"Spatial chunk index complete ({len(chunks)} chunks). Stand queries are now instant!"
                    )
        except Exception as e:
            self._is_indexing = False
            self._indexing_stage = "error"
            self._notify_indexing("error", stage="error", error=str(e), msg=f"Background indexing warning: {e}")
            print(f"[PointCloudManager] Background chunk index building exception: {e}")
        finally:
            # A chain that ended without handing over to the tree scan still has
            # to release the claim, or a later re-open would think it is running
            # and skip its own scan forever.
            if self._indexing_stage != "trees":
                self._release_index_claim(path)

    def _release_index_claim(self, path: str):
        """End of an index chain: stop advertising this file as being scanned."""
        if self._indexing_active_path == os.path.abspath(path):
            self._indexing_active_path = None

    def _build_tree_index_in_background(self, path: str):
        """Scans chunks in the background to build an exact tree_id -> chunk_idx index file."""
        try:
            self._scan_tree_ids_into_index(path)
        finally:
            self._release_index_claim(path)

    def _scan_tree_ids_into_index(self, path: str):
        try:
            if not self._chunk_index:
                return
            tree_to_chunks: Dict[int, List[int]] = {}
            total_chunks = len(self._chunk_index)
            self._notify_indexing(
                "started",
                stage="trees",
                file=os.path.basename(path),
                total=total_chunks,
                msg=f"Automatic Background Indexing: Indexing tree IDs across {total_chunks} chunks..."
            )
            with laspy.open(path) as r:
                extra_dims = [d.name for d in r.header.point_format.dimensions]
                itc_name = next((n for n in ("itc", "treeID", "tree_id") if n in extra_dims), None)
                if not itc_name:
                    self._is_indexing = False
                    self._indexing_stage = "ready"
                    return
                for idx, c in enumerate(self._chunk_index):
                    if self.las_path != path:
                        print(f"[PointCloudManager] Background tree indexing aborted for {path} (active cloud changed)")
                        return
                    r.seek(c["point_offset"])
                    pts = r.read_points(c["count"])
                    tids = np.asarray(getattr(pts, itc_name))
                    valid = tids[tids > 0]
                    if len(valid) > 0:
                        u_tids = np.unique(valid)
                        c_idx = c["chunk_idx"]
                        for tid in u_tids:
                            tid_int = int(tid)
                            if tid_int not in tree_to_chunks:
                                tree_to_chunks[tid_int] = []
                            tree_to_chunks[tid_int].append(c_idx)

                    pct = int(round((idx + 1) / total_chunks * 100))
                    self._notify_indexing(
                        "progress",
                        stage="trees",
                        current=idx + 1,
                        total=total_chunks,
                        percent=pct,
                        trees_found=len(tree_to_chunks),
                        msg=f"Automatic Background Indexing: Tree IDs in chunk {idx + 1}/{total_chunks} ({len(tree_to_chunks):,} trees)..."
                    )

            out_file = path + ".tree_idx.json"
            with open(out_file, "w") as f:
                json.dump(tree_to_chunks, f)
            with self._lock:
                self._tree_index = tree_to_chunks
                # B4: queries answered before the index existed (streaming
                # fallback heuristics, possible early-exit truncation) must not
                # survive the arrival of the exact index — drop cached answers.
                self._tree_cache.clear()
            self._is_indexing = False
            self._indexing_stage = "ready"
            print(f"[PointCloudManager] Finished background tree index build: {len(tree_to_chunks):,} trees saved to {out_file}")
            self._notify_indexing(
                "completed",
                stage="done",
                chunks=len(self._chunk_index),
                trees=len(tree_to_chunks),
                msg=f"Tree spatial index ready: {len(tree_to_chunks):,} trees indexed in {len(self._chunk_index)} chunks. Stand queries are now instant!"
            )
        except Exception as e:
            self._is_indexing = False
            self._indexing_stage = "error"
            self._notify_indexing("error", stage="error", error=str(e), msg=f"Background tree index build warning: {e}")
            print(f"[PointCloudManager] Background tree index build failed: {e}")

    def prefetch_tree(self, itc_value: int, x: Optional[float] = None, y: Optional[float] = None):
        """Pre-warm tree cache in a background thread so queries return instantaneously.

        C9: at most ``_prefetch_max_inflight`` prefetch workers run concurrently;
        picks beyond the cap (or duplicates of an already in-flight tree) are
        dropped — the on-demand query still fetches the tree when the user
        actually asks for it. The cache-membership check runs under the manager
        lock so it cannot race with cache invalidation/commits.
        """
        itc_val = int(itc_value)
        if itc_val <= 0:
            return
        with self._lock:
            if itc_val in self._tree_cache:
                return
        with self._prefetch_lock:
            if itc_val in self._prefetch_inflight:
                return
            if len(self._prefetch_inflight) >= self._prefetch_max_inflight:
                return
            self._prefetch_inflight.add(itc_val)

        def _worker():
            try:
                self.get_tree_points(itc_val, x, y)
            except Exception:
                pass
            finally:
                with self._prefetch_lock:
                    self._prefetch_inflight.discard(itc_val)

        threading.Thread(target=_worker, daemon=True).start()

    @_synchronized
    def load_las(self, path: str) -> Dict[str, Any]:
        """Load a LAS/LAZ file fully into memory (optional for small clouds)."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")

        print(f"[PointCloudManager] Reading LAS file into RAM: {path}...")
        prev_abs = os.path.abspath(self.las_path) if self.las_path else None
        if prev_abs != os.path.abspath(path):
            self.crown_polygons = None
        self.las_data = laspy.read(path)
        self.las_path = path
        self.selected_indices = np.array([], dtype=int)
        self.has_unsaved_changes = False
        self._tree_cache.clear()

        total_points = len(self.las_data)
        hdr = self.las_data.header
        bounds = {
            "min": [float(hdr.x_min), float(hdr.y_min), float(hdr.z_min)],
            "max": [float(hdr.x_max), float(hdr.y_max), float(hdr.z_max)]
        }

        extra_dims = [dim.name for dim in self.las_data.point_format.extra_dimensions]
        has_itc = "itc" in extra_dims or "treeID" in extra_dims or "tree_id" in extra_dims

        unique_classes = np.unique(self.las_data.classification).tolist() if hasattr(self.las_data, "classification") else []

        unique_itc = []
        if has_itc:
            itc_attr = "itc" if "itc" in extra_dims else ("treeID" if "treeID" in extra_dims else "tree_id")
            itc_vals = np.array(getattr(self.las_data, itc_attr))
            unique_itc = np.unique(itc_vals).tolist()

        info = {
            "path": path,
            "filename": os.path.basename(path),
            "total_points": total_points,
            "bounds": bounds,
            "has_itc": has_itc,
            "extra_dimensions": extra_dims,
            "dimensions": [d.name for d in self.las_data.point_format.dimensions],
            "classes": unique_classes,
            "unique_itc_count": len(unique_itc),
            "is_header_only": False
        }
        self.header_info = info
        self._is_indexing = False
        self._indexing_stage = "ready"
        self._notify_indexing(
            "ready",
            stage="memory",
            chunks=1,
            trees=len(unique_itc),
            msg=f"In-memory cloud ready: {len(unique_itc):,} trees ({total_points:,} points)."
        )
        print(f"[PointCloudManager] Loaded {total_points:,} points. Has ITC: {has_itc}. Classes: {unique_classes}")
        return info

    def _ensure_itc_dimension(self, default_val: int = 0):
        """Ensure the 'itc' extra dimension exists on the LasData object when in full memory mode."""
        if self.las_data is None:
            return

        extra_dims = [dim.name for dim in self.las_data.point_format.extra_dimensions]
        if "itc" in extra_dims:
            return

        print("[PointCloudManager] Adding 'itc' extra dimension to LAS file...")
        self.las_data.add_extra_dim(laspy.ExtraBytesParams(name="itc", type=np.int32))
        self.las_data.itc[:] = default_val

    @_synchronized
    def get_max_itc(self) -> int:
        """Find the maximum ITC/tree-id in the current point cloud.

        C11: prefer the in-memory ``_tree_index``/``_chunk_index`` (installed
        under the lock by the background indexer) so repeat calls do not
        re-read the sidecar JSON from disk unlocked; fall back to the sidecar
        files and finally to an in-RAM scan.
        """
        if self._tree_index:
            return max(int(k) for k in self._tree_index.keys())
        if self._chunk_index:
            return max(int(c.get("max_itc", 0)) for c in self._chunk_index)
        if self.las_path:
            chunk_idx_path = f"{self.las_path}.chunk_idx.json"
            if os.path.exists(chunk_idx_path):
                try:
                    with open(chunk_idx_path, "r", encoding="utf-8") as f:
                        chunks = json.load(f)
                    return max(c.get("max_itc", 0) for c in chunks)
                except Exception:
                    pass
            tree_idx_path = f"{self.las_path}.tree_idx.json"
            if os.path.exists(tree_idx_path):
                try:
                    with open(tree_idx_path, "r", encoding="utf-8") as f:
                        tdata = json.load(f)
                    return max(int(k) for k in tdata.keys() if str(k).isdigit())
                except Exception:
                    pass
        if self.las_data is not None:
            extra_dims = [d.name for d in self.las_data.point_format.dimensions]
            itc_name = next((n for n in ("itc", "treeID", "tree_id") if n in extra_dims), None)
            if itc_name:
                arr = np.asarray(getattr(self.las_data, itc_name))
                return int(np.max(arr)) if len(arr) > 0 else 0
        return 10000

    # -------------------------------------------------------------------------
    # Optimistic Visual Staging System
    # -------------------------------------------------------------------------
    @_synchronized
    def add_staged_edit(self, edit: Dict[str, Any]) -> Dict[str, Any]:
        """
        Stage an edit operation (polygon crown delineation, noise classification, etc.).
        Edits are held in memory as lightweight geometric definitions and rendered visually in 3D.
        """
        if "id" not in edit or not edit["id"]:
            edit["id"] = f"edit_{len(self.staged_edits) + 1}_{int(time.time() * 1000) % 1000000}"

        action = edit.get("action", "assign_itc")
        if "color" not in edit or not edit["color"]:
            if action == "mark_noise":
                edit["color"] = "#ef4444"
            elif action == "assign_itc":
                edit["color"] = "#10b981"
            elif action == "ff3d_split":
                edit["color"] = "#06b6d4"
            elif action == "set_classification":
                edit["color"] = "#3b82f6"
            elif action == "delete":
                edit["color"] = "#f59e0b"
            else:
                edit["color"] = "#10b981"

        if "label" not in edit or not edit["label"]:
            if action == "assign_itc":
                edit["label"] = f"Tree #{edit.get('value', 1)}"
            elif action == "ff3d_split":
                edit["label"] = f"FF3D Split Tree #{edit.get('target_itc', '?')}"
            elif action == "mark_noise":
                edit["label"] = "Noise (7)"
            elif action == "set_classification":
                edit["label"] = f"Class {edit.get('value', 0)}"
            elif action == "delete":
                edit["label"] = "Deleted"
            else:
                edit["label"] = f"Edit #{len(self.staged_edits) + 1}"

        self.staged_edits.append(edit)
        self.has_unsaved_changes = True
        print(f"[PointCloudManager] Staged edit added: {edit['id']} -> {edit['label']} ({action})")
        return edit

    @_synchronized
    def remove_staged_edit(self, edit_id: str) -> bool:
        """Remove a staged edit by ID."""
        orig_len = len(self.staged_edits)
        self.staged_edits = [e for e in self.staged_edits if e.get("id") != edit_id]
        found = len(self.staged_edits) < orig_len
        self.has_unsaved_changes = bool(self.staged_edits)
        if found:
            print(f"[PointCloudManager] Staged edit removed: {edit_id}")
        return found

    @_synchronized
    def clear_staged_edits(self):
        """Clear all active staged edits."""
        self.staged_edits.clear()
        self.has_unsaved_changes = False
        print("[PointCloudManager] All staged edits cleared.")

    @_synchronized
    def get_staged_edits(self) -> List[Dict[str, Any]]:
        """Return a copy of all current staged edits."""
        return list(self.staged_edits)

    # -------------------------------------------------------------------------
    # High-Performance Deferred Commit (Streaming Chunks)
    # -------------------------------------------------------------------------
    def commit_staged_edits(
        self,
        input_path: str,
        output_path: str,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        chunk_size: int = 1_000_000
    ) -> Dict[str, Any]:
        """
        Commit all staged edits in a single streaming pass through the LAS/LAZ file.
        Uses raw coordinate integer bounding-box prefiltering and Matplotlib Path inside checks.
        Never loads the entire file into RAM, achieving minimal RAM footprint (<100MB)
        even for massive 200M+ point clouds.

        Lock scoping (C1): the global lock is held only to snapshot the staged-edit
        registry and to update manager state afterwards. The (potentially minutes-
        long) compile + streaming pass runs OUTSIDE the lock so concurrent
        synchronized calls (staged-edits table refresh, /api/get_tree, ...) stay
        responsive. A second concurrent commit is rejected via _commit_in_progress.

        Honesty (B1): edits that cannot be compiled (polygon with <3 coords, box
        without min/max, ff3d_split without an existing segmented_las, unknown
        type) are NOT silently dropped. They are reported in the result's
        `skipped_edits` list ({edit_id, reason}) and kept in `staged_edits` so the
        user can fix and re-commit them; only the edits actually applied by this
        pass are removed from the registry.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input point cloud not found: {input_path}")

        # C1: short critical section — snapshot the registry (staging/removal
        # during the streaming pass must not change which edits land in this
        # commit) and claim the single-commit slot, then release the lock.
        with self._lock:
            if self._commit_in_progress:
                raise RuntimeError("A commit is already in progress; wait for it to finish before starting another.")
            # Snapshot the registry: staging/removal during the streaming pass must not
            # change which edits land in this commit.
            edits = list(self.staged_edits)
            if not edits:
                raise ValueError("No staged edits to commit.")
            self._commit_in_progress = True

        try:
            t_start = time.time()
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            print(f"[PointCloudManager] Committing {len(edits)} staged edits to: {output_path}...")

            with laspy.open(input_path) as reader:
                src_hdr = reader.header
                total_points = src_hdr.point_count

                # Determine if target header needs 'itc' added
                orig_extra_dims = [dim.name for dim in src_hdr.point_format.extra_dimensions]
                itc_fields = [f for f in ["itc", "treeID", "tree_id"] if f in orig_extra_dims]
                needs_add_itc = any(e.get("action") in ("assign_itc", "mark_noise", "delete") for e in edits) and (not itc_fields)

                out_hdr = src_hdr.copy()

                # Strip COPC VLRs to allow standard LAS/LAZ serialization
                if hasattr(out_hdr, "vlrs") and out_hdr.vlrs:
                    out_hdr.vlrs = [v for v in out_hdr.vlrs if getattr(v, "user_id", "") != "copc"]

                if needs_add_itc:
                    out_hdr.add_extra_dim(laspy.ExtraBytesParams(name="itc", type=np.int32))
                    itc_fields = ["itc"]

                sx, sy = float(out_hdr.scales[0]), float(out_hdr.scales[1])
                ox, oy = float(out_hdr.offsets[0]), float(out_hdr.offsets[1])
                sz, oz = float(out_hdr.scales[2]), float(out_hdr.offsets[2])

                # Pre-compile spatial test structures for each staged edit.
                # B1: edits that cannot be compiled are collected into
                # skipped_edits with a reason and stay staged - never silently
                # dropped while reporting success.
                compiled_edits = []
                skipped_edits: List[Dict[str, Any]] = []
                for edit in edits:
                    etype = edit.get("type", "polygon")
                    edit_id = edit.get("id")
                    if etype == "polygon":
                        coords = edit.get("coords")
                        n_coords = len(coords) if hasattr(coords, "__len__") else 0
                        if n_coords < 3:
                            skipped_edits.append({
                                "edit_id": edit_id,
                                "reason": f"polygon edit needs >= 3 coords (got {n_coords})"
                            })
                            continue
                        pts = np.array(coords)
                        min_x, max_x = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
                        min_y, max_y = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
                        rx0 = int(np.floor((min_x - ox) / sx))
                        rx1 = int(np.ceil((max_x - ox) / sx))
                        ry0 = int(np.floor((min_y - oy) / sy))
                        ry1 = int(np.ceil((max_y - oy) / sy))
                        compiled_edits.append({
                            "type": "polygon",
                            "edit": edit,
                            "rx0": rx0, "rx1": rx1,
                            "ry0": ry0, "ry1": ry1,
                            "path": MplPath(pts[:, :2])
                        })
                    elif etype == "box":
                        if "min" not in edit or "max" not in edit:
                            skipped_edits.append({
                                "edit_id": edit_id,
                                "reason": "box edit missing 'min' or 'max' bounds"
                            })
                            continue
                        min_b = edit["min"]
                        max_b = edit["max"]
                        rx0 = int(np.floor((min_b[0] - ox) / sx))
                        rx1 = int(np.ceil((max_b[0] - ox) / sx))
                        ry0 = int(np.floor((min_b[1] - oy) / sy))
                        ry1 = int(np.ceil((max_b[1] - oy) / sy))
                        rz0 = int(np.floor((min_b[2] - oz) / sz))
                        rz1 = int(np.ceil((max_b[2] - oz) / sz))
                        compiled_edits.append({
                            "type": "box",
                            "edit": edit,
                            "rx0": rx0, "rx1": rx1,
                            "ry0": ry0, "ry1": ry1,
                            "rz0": rz0, "rz1": rz1,
                        })
                    elif etype == "ff3d_split":
                        seg_path = edit.get("segmented_las")
                        if not seg_path:
                            skipped_edits.append({
                                "edit_id": edit_id,
                                "reason": "ff3d_split edit missing 'segmented_las'"
                            })
                            continue
                        if not os.path.exists(seg_path):
                            skipped_edits.append({
                                "edit_id": edit_id,
                                "reason": f"ff3d_split segmented_las file not found: {seg_path}"
                            })
                            continue
                        from scipy.spatial import cKDTree
                        seg_data = laspy.read(seg_path)
                        seg_xyz = np.column_stack([
                            np.asarray(seg_data.x, dtype=np.float64),
                            np.asarray(seg_data.y, dtype=np.float64),
                            np.asarray(seg_data.z, dtype=np.float64)
                        ])
                        extra_names = [d.name for d in seg_data.point_format.extra_dimensions]
                        if "ff3d_tree_id" in extra_names:
                            seg_tree_ids = np.asarray(seg_data.ff3d_tree_id, dtype=np.int32)
                        elif "tree_id" in extra_names:
                            seg_tree_ids = np.asarray(seg_data.tree_id, dtype=np.int32)
                        else:
                            seg_tree_ids = np.zeros(len(seg_data), dtype=np.int32)

                        id_mapping = edit.get("id_mapping", {})
                        mapped_itc = np.zeros(len(seg_data), dtype=np.int32)
                        for raw_id, target_id in id_mapping.items():
                            mapped_itc[seg_tree_ids == int(raw_id)] = int(target_id)

                        min_x, max_x = float(np.min(seg_xyz[:, 0])), float(np.max(seg_xyz[:, 0]))
                        min_y, max_y = float(np.min(seg_xyz[:, 1])), float(np.max(seg_xyz[:, 1]))
                        min_z, max_z = float(np.min(seg_xyz[:, 2])), float(np.max(seg_xyz[:, 2]))
                        rx0 = int(np.floor((min_x - ox) / sx))
                        rx1 = int(np.ceil((max_x - ox) / sx))
                        ry0 = int(np.floor((min_y - oy) / sy))
                        ry1 = int(np.ceil((max_y - oy) / sy))
                        rz0 = int(np.floor((min_z - oz) / sz))
                        rz1 = int(np.ceil((max_z - oz) / sz))

                        compiled_edits.append({
                            "type": "ff3d_split",
                            "edit": edit,
                            "rx0": rx0, "rx1": rx1,
                            "ry0": ry0, "ry1": ry1,
                            "rz0": rz0, "rz1": rz1,
                            "kdtree": cKDTree(seg_xyz),
                            "mapped_itc": mapped_itc,
                            "seg_tree_ids": seg_tree_ids
                        })
                    else:
                        skipped_edits.append({
                            "edit_id": edit_id,
                            "reason": f"unknown edit type: {etype!r}"
                        })

                # Stream chunks from reader to writer
                total_modified = 0
                processed_points = 0
                has_deletes = any(c_edit["edit"].get("action") == "delete" for c_edit in compiled_edits)

                with laspy.open(output_path, mode="w", header=out_hdr) as writer:
                    for chunk in reader.chunk_iterator(chunk_size):
                        chunk_len = len(chunk)

                        if needs_add_itc:
                            work = laspy.PackedPointRecord.zeros(chunk_len, point_format=out_hdr.point_format)
                            for dname in chunk.point_format.dimension_names:
                                work[dname] = chunk[dname]
                            work["itc"] = np.zeros(chunk_len, dtype=np.int32)
                        else:
                            work = chunk

                        # 'touched' counts each point once even when several edits overlap it;
                        # 'keep_mask' accumulates deletions so one filtered write leaves the file.
                        touched = np.zeros(chunk_len, dtype=bool)
                        keep_mask = np.ones(chunk_len, dtype=bool) if has_deletes else None

                        # Apply compiled edits
                        for c_edit in compiled_edits:
                            edit = c_edit["edit"]
                            action = edit.get("action", "assign_itc")
                            val = edit.get("value", 0)

                            # Fast raw integer coordinate box filter (XY for polygons, +Z for boxes)
                            bmask = (
                                (work.X >= c_edit["rx0"]) & (work.X <= c_edit["rx1"]) &
                                (work.Y >= c_edit["ry0"]) & (work.Y <= c_edit["ry1"])
                            )
                            if c_edit["type"] == "box":
                                bmask &= (work.Z >= c_edit["rz0"]) & (work.Z <= c_edit["rz1"])
                                matched = np.where(bmask)[0]
                            elif c_edit["type"] == "ff3d_split":
                                bmask &= (work.Z >= c_edit["rz0"]) & (work.Z <= c_edit["rz1"])
                                cands = np.where(bmask)[0]
                                if len(cands) > 0:
                                    cand_xyz = np.column_stack((work.X[cands] * sx + ox, work.Y[cands] * sy + oy, work.Z[cands] * sz + oz))
                                    dists, indices = c_edit["kdtree"].query(cand_xyz, distance_upper_bound=0.03)
                                    valid = dists < 0.03
                                    if valid.any():
                                        cand_matched = cands[valid]
                                        matched_seg_idx = indices[valid]
                                        touched[cand_matched] = True

                                        new_itcs = c_edit["mapped_itc"][matched_seg_idx]
                                        for fld in itc_fields:
                                            work[fld][cand_matched] = new_itcs

                                        is_ground = (c_edit["seg_tree_ids"][matched_seg_idx] < 0) | (new_itcs == 0)
                                        if is_ground.any() and "classification" in work.point_format.dimension_names:
                                            work["classification"][cand_matched[is_ground]] = 2
                                continue
                            else:
                                cands = np.where(bmask)[0]
                                matched = cands
                                if len(cands) > 0:
                                    cand_pts = np.column_stack((work.X[cands] * sx + ox, work.Y[cands] * sy + oy))
                                    inside = c_edit["path"].contains_points(cand_pts)
                                    matched = cands[inside]

                            if len(matched) == 0:
                                continue

                            touched[matched] = True
                            if action == "delete":
                                keep_mask[matched] = False
                            elif action == "assign_itc":
                                for fld in itc_fields:
                                    work[fld][matched] = int(val)
                            elif action == "mark_noise":
                                for fld in itc_fields:
                                    work[fld][matched] = int(val) if val is not None else 9999
                                work["classification"][matched] = 7
                            elif action == "set_classification":
                                work["classification"][matched] = int(val)

                        total_modified += int(touched.sum())

                        if keep_mask is not None:
                            work = work[keep_mask]

                        writer.write_points(work)
                        processed_points += chunk_len

                        if progress_cb:
                            pct = int((processed_points / total_points) * 100) if total_points > 0 else 0
                            msg = f"Writing points: {processed_points:,} / {total_points:,} ({pct}%)"
                            progress_cb(processed_points, total_points, msg)

            elapsed = time.time() - t_start
            # B1: only the edits this pass actually compiled and applied are
            # part of the output file. Remove exactly those from the registry
            # (identity-matched, so edits re-staged during the pass survive);
            # non-compilable edits stay staged and are reported as skipped.
            committed = [c_edit["edit"] for c_edit in compiled_edits]
            with self._lock:
                committed_ids = {id(e) for e in committed}
                self.staged_edits = [e for e in self.staged_edits if id(e) not in committed_ids]
                self.has_unsaved_changes = bool(self.staged_edits)

            skipped_msg = (
                f" Skipped {len(skipped_edits)} non-compilable edit(s) — kept staged: "
                + ", ".join(f"{s['edit_id']} ({s['reason']})" for s in skipped_edits) + "."
            ) if skipped_edits else ""
            print(
                f"[PointCloudManager] Commit finished in {elapsed:.2f}s. "
                f"Points processed: {processed_points:,}. Points modified: {total_modified:,}."
                f" Committed {len(committed)}/{len(edits)} edits.{skipped_msg}"
            )

            return {
                "success": True,
                "output_path": output_path,
                "total_points": processed_points,
                "modified_points": total_modified,
                "edits_count": len(edits),
                "elapsed_seconds": elapsed,
                "committed_edits": committed,
                "skipped_edits": skipped_edits
            }
        finally:
            with self._lock:
                self._commit_in_progress = False

    def patch_potree_octree(self, octree_dir: str, edits: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Apply staged edits directly to a Potree 2.0 octree in place in seconds."""
        if edits is None:
            edits = list(self.staged_edits)
        if not edits:
            raise ValueError("No staged edits to patch.")

        from pathlib import Path
        from potree2_patch import Potree2Cloud
        cloud = Potree2Cloud(Path(octree_dir))
        res = cloud.patch_edits(edits)
        print(f"[PointCloudManager] Successfully patched Potree octree {octree_dir}: {res}")
        return res

    def revert_potree_octree(self, octree_dir: str, edit: Dict[str, Any]) -> Dict[str, Any]:
        """Revert a previously committed edit in a Potree 2.0 octree in place in seconds."""
        from pathlib import Path
        from potree2_patch import Potree2Cloud
        cloud = Potree2Cloud(Path(octree_dir))
        res = cloud.revert_edit(edit)
        print(f"[PointCloudManager] Successfully reverted edit in Potree octree {octree_dir}: {res}")
        return res

    # -------------------------------------------------------------------------
    # Spatial Queries & In-Memory Fallbacks
    # -------------------------------------------------------------------------
    @_synchronized
    def select_by_polygon_2d(self, polygon_coords: List[List[float]]) -> Dict[str, Any]:
        """
        Record current selection polygon and query points inside 2D polygon (X, Y) if cloud is in memory.
        """
        self.current_selection = {
            "type": "polygon",
            "coords": polygon_coords
        }

        if self.las_data is None:
            # Streaming mode: return polygon metadata without requiring full RAM allocation
            return {
                "count": -1,
                "mode": "staged",
                "vertex_count": len(polygon_coords),
                "coords": polygon_coords,
                "classes": [],
                "itc_values": []
            }

        poly = np.array(polygon_coords)
        if len(poly) < 3:
            return {"count": 0, "indices": []}

        min_x, max_x = float(np.min(poly[:, 0])), float(np.max(poly[:, 0]))
        min_y, max_y = float(np.min(poly[:, 1])), float(np.max(poly[:, 1]))

        hdr = self.las_data.header
        sx, sy = hdr.scales[0], hdr.scales[1]
        ox, oy = hdr.offsets[0], hdr.offsets[1]

        rx0 = int(np.floor((min_x - ox) / sx))
        rx1 = int(np.ceil((max_x - ox) / sx))
        ry0 = int(np.floor((min_y - oy) / sy))
        ry1 = int(np.ceil((max_y - oy) / sy))

        # Fast pre-filtering directly on raw coordinates
        bbox_mask = (
            (self.las_data.X >= rx0) & (self.las_data.X <= rx1) &
            (self.las_data.Y >= ry0) & (self.las_data.Y <= ry1)
        )
        candidate_indices = np.where(bbox_mask)[0]

        if len(candidate_indices) == 0:
            self.selected_indices = np.array([], dtype=int)
            return {"count": 0, "indices": []}

        cand_x = self.las_data.X[candidate_indices] * sx + ox
        cand_y = self.las_data.Y[candidate_indices] * sy + oy
        candidate_pts = np.column_stack((cand_x, cand_y))

        path = MplPath(poly[:, :2])
        inside_mask = path.contains_points(candidate_pts)

        self.selected_indices = candidate_indices[inside_mask]
        count = len(self.selected_indices)

        classes_in_sel = []
        itc_in_sel = []
        if count > 0:
            if hasattr(self.las_data, "classification"):
                classes_in_sel = np.unique(self.las_data.classification[self.selected_indices]).tolist()
            if hasattr(self.las_data, "itc"):
                itc_in_sel = np.unique(self.las_data.itc[self.selected_indices]).tolist()

        return {
            "count": count,
            "classes": classes_in_sel,
            "itc_values": itc_in_sel
        }

    @_synchronized
    def select_by_box_3d(self, min_pt: List[float], max_pt: List[float]) -> Dict[str, Any]:
        """Record current 3D selection box."""
        self.current_selection = {
            "type": "box",
            "min": min_pt,
            "max": max_pt
        }

        if self.las_data is None:
            return {
                "count": -1,
                "mode": "staged",
                "min": min_pt,
                "max": max_pt
            }

        hdr = self.las_data.header
        sx, sy, sz = hdr.scales
        ox, oy, oz = hdr.offsets

        rx0 = int(np.floor((min_pt[0] - ox) / sx))
        rx1 = int(np.ceil((max_pt[0] - ox) / sx))
        ry0 = int(np.floor((min_pt[1] - oy) / sy))
        ry1 = int(np.ceil((max_pt[1] - oy) / sy))
        rz0 = int(np.floor((min_pt[2] - oz) / sz))
        rz1 = int(np.ceil((max_pt[2] - oz) / sz))

        bbox_mask = (
            (self.las_data.X >= rx0) & (self.las_data.X <= rx1) &
            (self.las_data.Y >= ry0) & (self.las_data.Y <= ry1) &
            (self.las_data.Z >= rz0) & (self.las_data.Z <= rz1)
        )
        candidates = np.where(bbox_mask)[0]

        if len(candidates) == 0:
            self.selected_indices = np.array([], dtype=int)
            return {"count": 0}

        cand_x = self.las_data.X[candidates] * sx + ox
        cand_y = self.las_data.Y[candidates] * sy + oy
        cand_z = self.las_data.Z[candidates] * sz + oz

        exact_mask = (
            (cand_x >= min_pt[0]) & (cand_x <= max_pt[0]) &
            (cand_y >= min_pt[1]) & (cand_y <= max_pt[1]) &
            (cand_z >= min_pt[2]) & (cand_z <= max_pt[2])
        )

        self.selected_indices = candidates[exact_mask]
        count = len(self.selected_indices)

        classes_in_sel = []
        itc_in_sel = []
        if count > 0:
            if hasattr(self.las_data, "classification"):
                classes_in_sel = np.unique(self.las_data.classification[self.selected_indices]).tolist()
            if hasattr(self.las_data, "itc"):
                itc_in_sel = np.unique(self.las_data.itc[self.selected_indices]).tolist()

        return {
            "count": count,
            "classes": classes_in_sel,
            "itc_values": itc_in_sel
        }

    @_synchronized
    def pick_point(self, x: float, y: float, z: float, max_dist: float = 2.0) -> Optional[Dict[str, Any]]:
        """Find the nearest point to (x, y, z) in the dataset if cloud is in memory."""
        if self.las_data is None:
            # Check if picked coordinate falls inside any staged edit
            staged_hit = None
            for edit in self.staged_edits:
                if edit.get("type") == "polygon" and "coords" in edit:
                    poly = np.array(edit["coords"])
                    mpath = MplPath(poly[:, :2])
                    if mpath.contains_point((x, y)):
                        staged_hit = edit
                        break
            return {
                "x": x, "y": y, "z": z,
                "staged_hit": staged_hit
            }

        hdr = self.las_data.header
        sx, sy, sz = hdr.scales
        ox, oy, oz = hdr.offsets

        rx0 = int(np.floor((x - max_dist - ox) / sx))
        rx1 = int(np.ceil((x + max_dist - ox) / sx))
        ry0 = int(np.floor((y - max_dist - oy) / sy))
        ry1 = int(np.ceil((y + max_dist - oy) / sy))
        rz0 = int(np.floor((z - max_dist - oz) / sz))
        rz1 = int(np.ceil((z + max_dist - oz) / sz))

        mask = (
            (self.las_data.X >= rx0) & (self.las_data.X <= rx1) &
            (self.las_data.Y >= ry0) & (self.las_data.Y <= ry1) &
            (self.las_data.Z >= rz0) & (self.las_data.Z <= rz1)
        )
        candidates = np.where(mask)[0]
        if len(candidates) == 0:
            return None

        c_x = self.las_data.X[candidates] * sx + ox
        c_y = self.las_data.Y[candidates] * sy + oy
        c_z = self.las_data.Z[candidates] * sz + oz
        dists = np.sqrt((c_x - x) ** 2 + (c_y - y) ** 2 + (c_z - z) ** 2)
        min_i = int(np.argmin(dists))
        dist = float(dists[min_i])
        if dist > max_dist:
            return None

        idx = int(candidates[min_i])
        classification = int(self.las_data.classification[idx]) if hasattr(self.las_data, "classification") else 0
        intensity = int(self.las_data.intensity[idx]) if hasattr(self.las_data, "intensity") else 0
        itc = int(self.las_data.itc[idx]) if hasattr(self.las_data, "itc") else None

        return {
            "index": idx,
            "distance": dist,
            "x": float(c_x[min_i]),
            "y": float(c_y[min_i]),
            "z": float(c_z[min_i]),
            "classification": classification,
            "intensity": intensity,
            "itc": itc
        }

    @_synchronized
    def assign_itc(self, itc_value: int) -> int:
        """Assign an ITC (tree ID) value to currently selected points in memory."""
        if self.las_data is None or len(self.selected_indices) == 0:
            return 0

        self._ensure_itc_dimension()
        self.las_data.itc[self.selected_indices] = int(itc_value)
        self.has_unsaved_changes = True
        return len(self.selected_indices)

    @_synchronized
    def set_classification(self, class_value: int) -> int:
        """Set ASPRS classification value for currently selected points in memory."""
        if self.las_data is None or len(self.selected_indices) == 0:
            return 0

        self.las_data.classification[self.selected_indices] = int(class_value)
        self.has_unsaved_changes = True
        return len(self.selected_indices)

    @_synchronized
    def mark_as_noise(self, noise_itc: int = 9999, class_val: int = 7) -> int:
        """Mark currently selected points as noise in memory."""
        if self.las_data is None or len(self.selected_indices) == 0:
            return 0

        self.set_classification(class_val)
        self.assign_itc(noise_itc)
        self.has_unsaved_changes = True
        return len(self.selected_indices)

    @_synchronized
    def delete_selected_points(self) -> int:
        """Delete currently selected points from the cloud in memory."""
        if self.las_data is None or len(self.selected_indices) == 0:
            return 0

        del_count = len(self.selected_indices)
        keep_mask = np.ones(len(self.las_data), dtype=bool)
        keep_mask[self.selected_indices] = False

        self.las_data.points = self.las_data.points[keep_mask]
        self.selected_indices = np.array([], dtype=int)
        self.has_unsaved_changes = True
        return del_count

    # -------------------------------------------------------------------------
    # Tree Edits Overlay & Fast Single-Tree Querying
    # -------------------------------------------------------------------------
    def set_settings_store(self, store):
        """Bind persistent settings store and sync active tree edits."""
        self.settings_store = store
        self.sync_tree_edits_from_db(store)

    def sync_tree_edits_from_db(self, store=None):
        """Load all active tree edits from settings.db into the in-memory routing table."""
        s = store or self.settings_store
        if not s:
            return
        try:
            active_edits = s.get_all_active_tree_edits()
            self._tree_edits_index.update(active_edits)
            print(f"[PointCloudManager] Synced {len(active_edits)} tree edit routes from database.")
        except Exception as e:
            print(f"[PointCloudManager] Error syncing tree edits from database: {e}")

    def register_tree_edit(self, itc_id: int, parent_itc: int, cluster_idx: int,
                           edit_id: int, las_path: str, point_count: int,
                           id_mapping: Optional[Dict[str, Any]] = None):
        """Register a tree edit route in memory and invalidate cache."""
        self._tree_edits_index[int(itc_id)] = {
            "itc_id": int(itc_id),
            "parent_itc": int(parent_itc),
            "cluster_idx": int(cluster_idx),
            "edit_id": int(edit_id),
            "las_path": str(las_path),
            "point_count": int(point_count),
            "id_mapping": id_mapping or {},
            "status": "active"
        }
        self.clear_tree_cache(int(itc_id))
        self.clear_tree_cache(int(parent_itc))

    def clear_tree_cache(self, itc_value: Optional[int] = None):
        """Clear cached tree queries from memory."""
        if itc_value is None:
            self._tree_cache.clear()
            return
        itc_int = int(itc_value)
        keys_to_del = [k for k in self._tree_cache if (k == itc_int or (isinstance(k, tuple) and k[0] == itc_int) or k == "all_points" or (isinstance(k, str) and k.startswith("all_points")))]
        for k in keys_to_del:
            self._tree_cache.pop(k, None)

    def _tree_cache_get(self, key):
        """LRU read: return (hit, value); a hit refreshes recency. Call under self._lock."""
        if key in self._tree_cache:
            self._tree_cache.move_to_end(key)
            return True, self._tree_cache[key]
        return False, None

    def _tree_cache_put(self, key, value):
        """D1: bounded LRU write — evict least-recently-used entries past maxsize."""
        self._tree_cache[key] = value
        self._tree_cache.move_to_end(key)
        while len(self._tree_cache) > self._tree_cache_maxsize:
            self._tree_cache.popitem(last=False)

    def get_edited_tree_info(self, itc_val: int) -> Optional[Dict[str, Any]]:
        """Check if an ITC has been modified by an active split or octree patch."""
        # 1. Check in-memory staged edits first (immediate feedback before or after commit)
        for edit in self.staged_edits:
            if edit.get("type") == "ff3d_split" and "segmented_las" in edit:
                id_map = edit.get("id_mapping", {})
                for c_idx, assigned in id_map.items():
                    if int(assigned) == itc_val:
                        return {
                            "itc_id": itc_val,
                            "parent_itc": int(edit.get("target_itc") or itc_val),
                            "cluster_idx": int(c_idx),
                            "las_path": edit.get("segmented_las"),
                            "id_mapping": id_map,
                            "edit_id": edit.get("db_edit_id", 0)
                        }

        # 2. Check in-memory tree edits table
        if itc_val in self._tree_edits_index:
            info = self._tree_edits_index[itc_val]
            if info.get("status") == "active":
                return info

        # 3. Check persistent SQLite database
        if self.settings_store:
            try:
                rec = self.settings_store.get_tree_edit(itc_val)
                if rec:
                    self._tree_edits_index[itc_val] = rec
                    return rec
            except Exception:
                pass

        return None

    def _get_edited_tree_points(self, edit_info: Dict[str, Any], itc_val: int,
                                rad_val: float, n_mode: str, g_rad_val: float,
                                full_neighbors: bool = False) -> Optional[Dict[str, Any]]:
        las_file = edit_info.get("las_path")
        if not las_file or not os.path.exists(las_file):
            return None

        seg_data = laspy.read(las_file)
        extra_dims = [d.name for d in seg_data.point_format.dimensions]

        if "ff3d_tree_id" in extra_dims:
            cids = np.asarray(seg_data.ff3d_tree_id, dtype=np.int32)
        elif "tree_id" in extra_dims:
            cids = np.asarray(seg_data.tree_id, dtype=np.int32)
        else:
            cids = np.zeros(len(seg_data), dtype=np.int32)

        target_cluster = edit_info.get("cluster_idx", 0)
        target_mask = (cids == target_cluster)
        if not target_mask.any():
            if hasattr(seg_data, "itc"):
                target_mask = (np.asarray(seg_data.itc) == itc_val)
        if not target_mask.any():
            return None

        target_count = int(target_mask.sum())
        all_x_raw = np.asarray(seg_data.x, dtype=np.float64)
        all_y_raw = np.asarray(seg_data.y, dtype=np.float64)
        all_z_raw = np.asarray(seg_data.z, dtype=np.float64)

        t_x = all_x_raw[target_mask]
        t_y = all_y_raw[target_mask]
        t_z = all_z_raw[target_mask]

        t_cx, t_cy, t_cz = float(t_x.mean()), float(t_y.mean()), float(t_z.mean())
        centroid = np.array([t_cx, t_cy, t_cz], dtype=np.float64)

        has_rgb = "red" in extra_dims
        has_int = "intensity" in extra_dims
        has_cls = "classification" in extra_dims

        # Sibling neighbors and ground from seg_data if radius > 0
        neighbor_count = 0
        combined_idx = np.flatnonzero(target_mask)

        if rad_val > 0.0 or g_rad_val > 0.0:
            dx = all_x_raw - t_cx
            dy = all_y_raw - t_cy
            d2 = dx * dx + dy * dy

            n_mask = np.zeros(len(seg_data), dtype=bool)
            if rad_val > 0.0:
                in_rad = d2 <= (rad_val * rad_val)
                # Siblings are other trees in this split
                is_sibling = (cids >= 0) & (cids != target_cluster)
                if full_neighbors:
                    touching_cids = np.unique(cids[in_rad & is_sibling])
                    n_mask = n_mask | np.isin(cids, touching_cids)
                else:
                    n_mask = n_mask | (in_rad & is_sibling)

            if g_rad_val > 0.0:
                in_g = d2 <= (g_rad_val * g_rad_val)
                is_ground = (cids < 0)
                n_mask = n_mask | (in_g & is_ground)

            if n_mask.any():
                n_idx = np.flatnonzero(n_mask)
                neighbor_count = len(n_idx)
                combined_idx = np.concatenate([combined_idx, n_idx])

        xyz_f64 = np.column_stack((all_x_raw[combined_idx], all_y_raw[combined_idx], all_z_raw[combined_idx]))

        rgb = None
        if has_rgb:
            rr = (np.asarray(seg_data.red[combined_idx]) >> 8).astype(np.uint8)
            gg = (np.asarray(seg_data.green[combined_idx]) >> 8).astype(np.uint8)
            bb = (np.asarray(seg_data.blue[combined_idx]) >> 8).astype(np.uint8)
            rgb = np.column_stack((rr, gg, bb))

        intensity = np.asarray(seg_data.intensity[combined_idx], dtype=np.uint16) if has_int else None
        classification = np.asarray(seg_data.classification[combined_idx], dtype=np.uint8) if has_cls else None

        # Build scalars
        scalars = {}
        id_mapping = edit_info.get("id_mapping") or {}
        assigned_itcs = np.zeros(len(combined_idx), dtype=np.float32)
        assigned_itcs[:target_count] = float(itc_val)
        if neighbor_count > 0:
            neigh_cids = cids[combined_idx[target_count:]]
            for c_id, map_val in id_mapping.items():
                assigned_itcs[target_count:][neigh_cids == int(c_id)] = float(map_val)
        scalars["itc"] = assigned_itcs
        scalars["tree_id"] = np.where(assigned_itcs > 0, assigned_itcs - 1, -1.0).astype(np.float32)

        if "semantic_pred" in extra_dims:
            scalars["semantic_pred"] = np.asarray(seg_data.semantic_pred[combined_idx], dtype=np.float32)

        count = int(xyz_f64.shape[0])
        centered = (xyz_f64 - centroid).astype(np.float32)
        lo = centered.min(axis=0)
        hi = centered.max(axis=0)

        return {
            "itc": itc_val,
            "count": count,
            "target_count": target_count,
            "neighbor_count": neighbor_count,
            "radius": rad_val,
            "neighbor_mode": n_mode,
            "full_neighbors": bool(full_neighbors),
            "indexing_active": getattr(self, "_is_indexing", False),
            "centroid": [float(centroid[0]), float(centroid[1]), float(centroid[2])],
            "xyz": np.ascontiguousarray(centered, dtype=np.float32),
            "rgb": np.ascontiguousarray(rgb, dtype=np.uint8) if rgb is not None else None,
            "intensity": np.ascontiguousarray(intensity, dtype=np.uint16) if intensity is not None else None,
            "classification": np.ascontiguousarray(classification, dtype=np.uint8) if classification is not None else None,
            "scalars": scalars,
            "bbox_min": [float(lo[0]), float(lo[1]), float(lo[2])],
            "bbox_max": [float(hi[0]), float(hi[1]), float(hi[2])],
        }

    @_synchronized
    def _guard_full_read(self):
        """D1 guard: raise before escalating to a full in-RAM read of a cloud
        larger than `max_full_read_points` (shared by get_all_points and
        export_tree_points so neither OOMs on 200M+-point tracts)."""
        if not self.las_path:
            return
        hdr_total = None
        if self.header_info:
            hdr_total = self.header_info.get("total_points")
        if hdr_total is None:
            try:
                with laspy.open(self.las_path) as probe:
                    hdr_total = probe.header.point_count
            except Exception:
                hdr_total = None
        if hdr_total is not None and hdr_total > self.max_full_read_points:
            raise ValueError(
                f"Refusing full in-memory read of {self.las_path}: "
                f"{hdr_total:,} points exceeds max_full_read_points={self.max_full_read_points:,}. "
                "Use per-tree/streaming queries (get_tree_points) or raise "
                "manager.max_full_read_points explicitly."
            )

    def get_all_points(self, max_display_points: int = 2_000_000) -> Optional[Dict[str, Any]]:
        """
        Retrieve points in the current point cloud dataset for visualization
        and interactive selection/filtering under the Forestry tab.
        Loads the cloud into RAM if needed so that polygon/box selection,
        classification, and tree editing operate on the complete, exact point set.
        For 3D WebGL transmission, subsamples to max_display_points (default 2M)
        to prevent browser buffer exhaustion and GPU out-of-memory crashes.
        """
        if self.las_data is None and self.las_path:
            # D1: point-count guard — refuse to escalate to a full in-RAM read
            # for clouds above max_full_read_points (a full float64 x/y/z
            # materialization of 200M+ points is ~3-4 GB and OOMs the process).
            self._guard_full_read()
            self.load_las(self.las_path)

        if self.las_data is None:
            return None

        total_points = len(self.las_data)
        if total_points == 0:
            return {
                "count": 0, "itc": 0, "total_points": 0, "display_points": 0,
                "target_count": 0, "neighbor_count": 0, "trees_summary": []
            }

        cache_key = f"all_points_{max_display_points}"
        hit, cached = self._tree_cache_get(cache_key)
        if hit:
            return cached

        if total_points > max_display_points and max_display_points > 0:
            step = int(np.ceil(total_points / max_display_points))
            s = slice(0, total_points, step)
        else:
            step = 1
            s = slice(None)

        extra_dims = [d.name for d in self.las_data.point_format.dimensions]
        has_rgb = "red" in extra_dims
        has_int = "intensity" in extra_dims
        has_cls = "classification" in extra_dims

        skip_dims = {"x", "y", "z", "X", "Y", "Z", "red", "green", "blue", "intensity", "classification"}
        scalar_names = [d for d in extra_dims if d not in skip_dims]
        scalars = {}
        for sname in scalar_names:
            try:
                scalars[sname] = np.asarray(getattr(self.las_data, sname)[s], dtype=np.float32)
            except Exception:
                pass

        x = np.asarray(self.las_data.x[s], dtype=np.float64)
        y = np.asarray(self.las_data.y[s], dtype=np.float64)
        z = np.asarray(self.las_data.z[s], dtype=np.float64)
        display_count = len(x)

        cx, cy, cz = float(x.mean()), float(y.mean()), float(z.mean())
        centroid = np.array([cx, cy, cz], dtype=np.float64)
        xyz_f64 = np.column_stack((x, y, z))
        centered = (xyz_f64 - centroid).astype(np.float32)
        lo = centered.min(axis=0)
        hi = centered.max(axis=0)

        rgb = None
        if has_rgb:
            r = (np.asarray(self.las_data.red[s]) >> 8).astype(np.uint8)
            g = (np.asarray(self.las_data.green[s]) >> 8).astype(np.uint8)
            b = (np.asarray(self.las_data.blue[s]) >> 8).astype(np.uint8)
            rgb = np.column_stack((r, g, b))

        intensity = None
        if has_int:
            intensity = np.asarray(self.las_data.intensity[s], dtype=np.uint16)

        classification = None
        if has_cls:
            classification = np.asarray(self.las_data.classification[s], dtype=np.uint8)

        # Compute full-cloud tree / class summary over the entire dataset in RAM
        trees_summary = []
        tree_dim = next((n for n in ("itc", "treeID", "tree_id") if n in extra_dims), None)
        if tree_dim:
            try:
                tids = np.asarray(getattr(self.las_data, tree_dim))
                u_ids, u_counts = np.unique(tids, return_counts=True)
                valid_mask = u_ids > 0
                valid_ids = u_ids[valid_mask]
                valid_counts = u_counts[valid_mask]
                sort_order = np.argsort(-valid_counts)
                for tid, cnt in zip(valid_ids[sort_order], valid_counts[sort_order]):
                    trees_summary.append({
                        "id": int(tid),
                        "count": int(cnt),
                        "isTarget": False,
                        "isClass": False
                    })
                zero_mask = u_ids <= 0
                for tid, cnt in zip(u_ids[zero_mask], u_counts[zero_mask]):
                    trees_summary.append({
                        "id": int(tid),
                        "count": int(cnt),
                        "isTarget": False,
                        "isClass": False
                    })
            except Exception as e:
                print(f"[PointCloudManager] Warning computing tree summary: {e}")
        elif has_cls:
            try:
                cls_arr = np.asarray(self.las_data.classification)
                u_cls, u_counts = np.unique(cls_arr, return_counts=True)
                sort_order = np.argsort(-u_counts)
                for c_id, cnt in zip(u_cls[sort_order], u_counts[sort_order]):
                    trees_summary.append({
                        "id": int(c_id),
                        "count": int(cnt),
                        "isTarget": False,
                        "isClass": True
                    })
            except Exception as e:
                print(f"[PointCloudManager] Warning computing class summary: {e}")

        if len(trees_summary) > 5000:
            trees_summary = trees_summary[:5000]

        res = {
            "itc": 0,
            "is_all_points": True,
            "count": display_count,
            "total_points": total_points,
            "display_points": display_count,
            "target_count": 0,
            "neighbor_count": display_count,
            "radius": 0.0,
            "neighbor_mode": "all",
            "indexing_active": getattr(self, "_is_indexing", False),
            "centroid": [float(centroid[0]), float(centroid[1]), float(centroid[2])],
            "xyz": np.ascontiguousarray(centered, dtype=np.float32),
            "rgb": np.ascontiguousarray(rgb, dtype=np.uint8) if rgb is not None else None,
            "intensity": np.ascontiguousarray(intensity, dtype=np.uint16) if intensity is not None else None,
            "classification": np.ascontiguousarray(classification, dtype=np.uint8) if classification is not None else None,
            "scalars": scalars,
            "trees_summary": trees_summary,
            "bbox_min": [float(lo[0]), float(lo[1]), float(lo[2])],
            "bbox_max": [float(hi[0]), float(hi[1]), float(hi[2])],
        }

        self._tree_cache_put(cache_key, res)
        return res

    @_synchronized
    def get_tree_points(self, itc_value: int, x: Optional[float] = None, y: Optional[float] = None,
                        radius: float = 0.0, neighbor_mode: str = "trees_only",
                        ground_radius: float = 0.0,
                        full_neighbors: bool = False) -> Optional[Dict[str, Any]]:
        """
        Retrieve ALL points whose ITC/tree-id equals `itc_value` (full density).
        Optionally retrieves surrounding neighbor points within `radius` meters
        and ground points (ASPRS class 2) within `ground_radius` meters.
        When full_neighbors=True, brings in the entire uncropped point cloud
        for all neighbor trees that touch the radius.
        Works in both in-memory (small clouds) and streaming (200M+) modes.
        Uses spatial/chunk indexing and early-exit to respond in milliseconds.
        """
        itc_val = int(itc_value)
        rad_val = max(0.0, float(radius or 0.0))
        g_rad_val = max(0.0, float(ground_radius or 0.0))
        n_mode = str(neighbor_mode or "trees_only")
        cache_key = (itc_val, round(rad_val, 1), n_mode, round(g_rad_val, 1), bool(full_neighbors))

        hit, cached = self._tree_cache_get(cache_key)
        if hit:
            return cached
        if rad_val == 0.0 and g_rad_val == 0.0:
            hit, cached = self._tree_cache_get(itc_val)
            if hit:
                return cached

        # Check if this tree is part of an active / committed split edit
        edited_tree = self.get_edited_tree_info(itc_val)
        if edited_tree:
            res = self._get_edited_tree_points(edited_tree, itc_val, rad_val, n_mode, g_rad_val, full_neighbors=full_neighbors)
            if res:
                self._tree_cache_put(cache_key, res)
                return res

        if self.las_data is None and not self.las_path:
            return None

        rgb: Optional[np.ndarray] = None
        intensity: Optional[np.ndarray] = None
        classification: Optional[np.ndarray] = None
        target_count = 0
        neighbor_count = 0
        # B4: True when the index-less streaming fallback exited early (2 empty
        # chunks) and therefore cannot prove the answer is complete.
        truncated = False

        # In-memory fast path
        if self.las_data is not None:
            extra_dims = [d.name for d in self.las_data.point_format.dimensions]
            itc_name = next((n for n in ("itc", "treeID", "tree_id") if n in extra_dims), None)
            if itc_name is None:
                return None
            t_itc = np.asarray(getattr(self.las_data, itc_name))
            mask = t_itc == itc_val
            if not mask.any():
                # B4: never cache empty results — the background index (or a
                # commit) may add this tree's points later, and a cached
                # count:0 would silently keep answering "no points".
                return {"count": 0, "itc": itc_val, "target_count": 0, "neighbor_count": 0, "truncated": False}

            target_count = int(mask.sum())
            t_x = np.asarray(self.las_data.x[mask], dtype=np.float64)
            t_y = np.asarray(self.las_data.y[mask], dtype=np.float64)
            t_z = np.asarray(self.las_data.z[mask], dtype=np.float64)
            t_cx, t_cy, t_cz = float(t_x.mean()), float(t_y.mean()), float(t_z.mean())

            has_rgb = "red" in extra_dims
            has_int = "intensity" in extra_dims
            has_cls = "classification" in extra_dims

            skip_dims = {"x", "y", "z", "X", "Y", "Z", "red", "green", "blue", "intensity", "classification"}
            scalar_names = [d for d in extra_dims if d not in skip_dims]
            scalars = {}

            all_x_raw = np.asarray(self.las_data.x, dtype=np.float64)
            all_y_raw = np.asarray(self.las_data.y, dtype=np.float64)
            dx = all_x_raw - t_cx
            dy = all_y_raw - t_cy

            n_mask = None
            if rad_val > 0.0:
                in_rad = (dx * dx + dy * dy) <= (rad_val * rad_val)
                not_target = (t_itc != itc_val)

                has_alt_tid = hasattr(self.las_data, "tree_id") or hasattr(self.las_data, "treeID")
                nc_tid = np.asarray(getattr(self.las_data, "tree_id", getattr(self.las_data, "treeID", t_itc)))
                is_tree = (t_itc > 0) | (nc_tid > 0)

                if full_neighbors:
                    # Identify which neighbor trees touch or intersect the search radius
                    touching_tids = np.unique(t_itc[in_rad & not_target & (t_itc > 0)])
                    is_full_neigh_tree = np.isin(t_itc, touching_tids) & not_target
                    if has_alt_tid:
                        touching_alt = np.unique(nc_tid[in_rad & not_target & (nc_tid > 0)])
                        if len(touching_alt) > 0:
                            is_full_neigh_tree = is_full_neigh_tree | (np.isin(nc_tid, touching_alt) & not_target)

                    if n_mode == "all":
                        # Full uncropped neighbor trees + remaining stand points (canopy/ground) within radius
                        n_mask = is_full_neigh_tree | (in_rad & not_target)
                    elif n_mode == "trees_only":
                        # Exactly all points of all touching neighbor trees
                        n_mask = is_full_neigh_tree
                        if not n_mask.any() and has_cls:
                            n_mask = in_rad & not_target & (np.asarray(self.las_data.classification) == 5)
                        if not n_mask.any():
                            n_mask = in_rad & not_target & (np.asarray(self.las_data.z) >= t_cz - 8.0)
                    else:  # "canopy"
                        is_canopy = is_full_neigh_tree
                        if has_cls:
                            is_canopy = is_canopy | (in_rad & not_target & (np.asarray(self.las_data.classification) == 5))
                        n_mask = is_canopy
                        if not n_mask.any():
                            n_mask = in_rad & not_target & (np.asarray(self.las_data.z) >= t_cz - 8.0)
                else:
                    if n_mode == "all":
                        n_mask = in_rad & not_target
                    elif n_mode == "trees_only":
                        n_mask = in_rad & not_target & is_tree
                        # Smart fallback: if no segmented trees are within radius, include surrounding canopy
                        if not n_mask.any() and has_cls:
                            n_mask = in_rad & not_target & (np.asarray(self.las_data.classification) == 5)
                        if not n_mask.any():
                            n_mask = in_rad & not_target & (np.asarray(self.las_data.z) >= t_cz - 8.0)
                    else:  # "canopy" (trees + canopy)
                        is_canopy = is_tree
                        if has_cls:
                            is_canopy = is_canopy | (np.asarray(self.las_data.classification) == 5)
                        n_mask = in_rad & not_target & is_canopy
                        if not n_mask.any():
                            n_mask = in_rad & not_target & (np.asarray(self.las_data.z) >= t_cz - 8.0)

            # Ground disc under the tree: ASPRS class 2 points within ground_radius
            g_mask = None
            g_count = 0
            if g_rad_val > 0.0:
                g_in = (dx * dx + dy * dy) <= (g_rad_val * g_rad_val)
                if has_cls:
                    g_mask = g_in & (np.asarray(self.las_data.classification) == 2)
                else:
                    g_mask = g_in & (np.asarray(self.las_data.z, dtype=np.float64) <= t_cz - 2.0)
                g_mask = g_mask & ~mask
                if n_mask is not None:
                    g_mask = g_mask & ~n_mask
                g_count = int(g_mask.sum())

            neighbor_count = (int(n_mask.sum()) if n_mask is not None else 0) + g_count

            if (neighbor_count > 0) or g_count > 0:
                # Keep target points first, then neighbors, then ground
                idx_target = np.flatnonzero(mask)
                parts = [idx_target]
                if n_mask is not None and int(n_mask.sum()) > 0:
                    parts.append(np.flatnonzero(n_mask))
                if g_count > 0:
                    parts.append(np.flatnonzero(g_mask))
                combined_idx = np.concatenate(parts)
                xyz_f64 = np.column_stack((all_x_raw[combined_idx], all_y_raw[combined_idx], np.asarray(self.las_data.z[combined_idx], dtype=np.float64)))
                if has_rgb:
                    r_raw = (np.asarray(self.las_data.red[combined_idx]) >> 8).astype(np.uint8)
                    g_raw = (np.asarray(self.las_data.green[combined_idx]) >> 8).astype(np.uint8)
                    b_raw = (np.asarray(self.las_data.blue[combined_idx]) >> 8).astype(np.uint8)
                    rgb = np.column_stack((r_raw, g_raw, b_raw))
                if has_int:
                    intensity = np.asarray(self.las_data.intensity[combined_idx], dtype=np.uint16)
                if has_cls:
                    classification = np.asarray(self.las_data.classification[combined_idx], dtype=np.uint8)
                for sname in scalar_names:
                    try:
                        scalars[sname] = np.asarray(getattr(self.las_data, sname)[combined_idx], dtype=np.float32)
                    except Exception:
                        pass
            else:
                xyz_f64 = np.column_stack((t_x, t_y, t_z))
                if has_rgb:
                    r_raw = (np.asarray(self.las_data.red[mask]) >> 8).astype(np.uint8)
                    g_raw = (np.asarray(self.las_data.green[mask]) >> 8).astype(np.uint8)
                    b_raw = (np.asarray(self.las_data.blue[mask]) >> 8).astype(np.uint8)
                    rgb = np.column_stack((r_raw, g_raw, b_raw))
                if has_int:
                    intensity = np.asarray(self.las_data.intensity[mask], dtype=np.uint16)
                if has_cls:
                    classification = np.asarray(self.las_data.classification[mask], dtype=np.uint8)
                for sname in scalar_names:
                    try:
                        scalars[sname] = np.asarray(getattr(self.las_data, sname)[mask], dtype=np.float32)
                    except Exception:
                        pass
            centroid = np.array([t_cx, t_cy, t_cz], dtype=np.float64)

        # Streaming path (large clouds)
        else:
            with laspy.open(self.las_path) as reader:
                hdr = reader.header
                extra_dims = [d.name for d in hdr.point_format.dimensions]
                itc_name = next((n for n in ("itc", "treeID", "tree_id") if n in extra_dims), None)
                if itc_name is None:
                    return None
                has_rgb = "red" in extra_dims
                has_int = "intensity" in extra_dims
                has_cls = "classification" in extra_dims

                skip_dims = {"x", "y", "z", "X", "Y", "Z", "red", "green", "blue", "intensity", "classification"}
                scalar_names = [d for d in extra_dims if d not in skip_dims]
                scalar_chunks = {sname: [] for sname in scalar_names}

                xs, ys, zs, rs, ints, classes = [], [], [], [], [], []

                # Ultra-fast indexed seeking
                if self._tree_index is not None:
                    target_chunk_ids = self._tree_index.get(itc_val)
                    if not target_chunk_ids:
                        # B4: exact index answer, but not cached (count: 0 must
                        # never be cached so a later index rebuild re-queries).
                        return {"count": 0, "itc": itc_val, "target_count": 0, "neighbor_count": 0, "truncated": False}
                    if self._chunk_index:
                        candidates = [c for c in self._chunk_index if c["chunk_idx"] in target_chunk_ids]
                    else:
                        candidates = []
                elif self._chunk_index:
                    candidates = [c for c in self._chunk_index if c.get("min_itc", 0) <= itc_val <= c.get("max_itc", 0)]
                    if x is not None and y is not None:
                        spat = [c for c in candidates if (c["min_x"] - 35 <= x <= c["max_x"] + 35 and
                                                          c["min_y"] - 35 <= y <= c["max_y"] + 35)]
                        if spat:
                            candidates = spat

                if self._chunk_index or self._tree_index is not None:
                    for c in candidates:
                        reader.seek(c["point_offset"])
                        chunk = reader.read_points(c["count"])
                        c_mask = np.asarray(getattr(chunk, itc_name)) == itc_val
                        if not c_mask.any():
                            continue
                        xs.append(np.asarray(chunk.x[c_mask], dtype=np.float64))
                        ys.append(np.asarray(chunk.y[c_mask], dtype=np.float64))
                        zs.append(np.asarray(chunk.z[c_mask], dtype=np.float64))
                        if has_rgb:
                            rr = (np.asarray(chunk.red[c_mask]) >> 8).astype(np.uint8)
                            gg = (np.asarray(chunk.green[c_mask]) >> 8).astype(np.uint8)
                            bb = (np.asarray(chunk.blue[c_mask]) >> 8).astype(np.uint8)
                            rs.append(np.column_stack((rr, gg, bb)))
                        if has_int:
                            ints.append(np.asarray(chunk.intensity[c_mask], dtype=np.uint16))
                        if has_cls:
                            classes.append(np.asarray(chunk.classification[c_mask], dtype=np.uint8))
                        for sname in scalar_names:
                            try:
                                scalar_chunks[sname].append(np.asarray(getattr(chunk, sname)[c_mask], dtype=np.float32))
                            except Exception:
                                pass
                else:
                    consecutive_empty = 0
                    for chunk in reader.chunk_iterator(self._fallback_chunk_size):
                        c_mask = np.asarray(getattr(chunk, itc_name)) == itc_val
                        if not c_mask.any():
                            if xs:
                                consecutive_empty += 1
                                if consecutive_empty >= 2:
                                    # B4: the 2-empty-chunk early exit assumes
                                    # ITC-sorted input; without the index we
                                    # cannot verify sortedness, so the result
                                    # is flagged truncated instead of silently
                                    # passing for complete.
                                    truncated = True
                                    break
                            continue
                        consecutive_empty = 0
                        xs.append(np.asarray(chunk.x[c_mask], dtype=np.float64))
                        ys.append(np.asarray(chunk.y[c_mask], dtype=np.float64))
                        zs.append(np.asarray(chunk.z[c_mask], dtype=np.float64))
                        if has_rgb:
                            rr = (np.asarray(chunk.red[c_mask]) >> 8).astype(np.uint8)
                            gg = (np.asarray(chunk.green[c_mask]) >> 8).astype(np.uint8)
                            bb = (np.asarray(chunk.blue[c_mask]) >> 8).astype(np.uint8)
                            rs.append(np.column_stack((rr, gg, bb)))
                        if has_int:
                            ints.append(np.asarray(chunk.intensity[c_mask], dtype=np.uint16))
                        if has_cls:
                            classes.append(np.asarray(chunk.classification[c_mask], dtype=np.uint8))
                        for sname in scalar_names:
                            try:
                                scalar_chunks[sname].append(np.asarray(getattr(chunk, sname)[c_mask], dtype=np.float32))
                            except Exception:
                                pass

                if not xs:
                    # B4: full scan found nothing — exact, but still not cached
                    # (see the in-memory count-0 path).
                    return {"count": 0, "itc": itc_val, "target_count": 0, "neighbor_count": 0, "truncated": False}

                t_x_arr = np.concatenate(xs)
                t_y_arr = np.concatenate(ys)
                t_z_arr = np.concatenate(zs)
                t_cx, t_cy, t_cz = float(t_x_arr.mean()), float(t_y_arr.mean()), float(t_z_arr.mean())
                centroid = np.array([t_cx, t_cy, t_cz], dtype=np.float64)
                target_count = len(t_x_arr)

                # Extract surrounding neighbors within radius if requested
                n_xs, n_ys, n_zs, n_rs, n_ints, n_classes = [], [], [], [], [], []
                n_scalar_chunks = {sname: [] for sname in scalar_names}
                neighbor_count = 0

                scan_rad = max(rad_val, g_rad_val)
                if scan_rad > 0.0:
                    rad_sq = rad_val * rad_val
                    g_sq = g_rad_val * g_rad_val

                    touching_tids_set = set()
                    if full_neighbors and rad_val > 0.0:
                        def _probe_chunk(p_chunk):
                            px = np.asarray(p_chunk.x, dtype=np.float64)
                            py = np.asarray(p_chunk.y, dtype=np.float64)
                            m = ((px - t_cx) ** 2 + (py - t_cy) ** 2) <= rad_sq
                            if not m.any():
                                return
                            p_itc = np.asarray(getattr(p_chunk, itc_name))
                            tt = np.unique(p_itc[m & (p_itc > 0) & (p_itc != itc_val)])
                            touching_tids_set.update(int(v) for v in tt)

                        if self._chunk_index:
                            probe_chunks = [
                                c for c in self._chunk_index
                                if not (c['max_x'] < t_cx - rad_val or c['min_x'] > t_cx + rad_val or
                                        c['max_y'] < t_cy - rad_val or c['min_y'] > t_cy + rad_val)
                            ]
                            for c in probe_chunks:
                                reader.seek(c["point_offset"])
                                _probe_chunk(reader.read_points(c["count"]))
                        else:
                            reader.seek(0)
                            for chk in reader.chunk_iterator(5_000_000):
                                cx = np.asarray(chk.x, dtype=np.float64)
                                cy = np.asarray(chk.y, dtype=np.float64)
                                if (cx.max() < t_cx - rad_val or cx.min() > t_cx + rad_val or
                                    cy.max() < t_cy - rad_val or cy.min() > t_cy + rad_val):
                                    continue
                                _probe_chunk(chk)

                    scan_rad_eff = (scan_rad + 30.0) if full_neighbors else scan_rad

                    def _extract_from_chunk(n_chunk):
                        nc_x = np.asarray(n_chunk.x, dtype=np.float64)
                        nc_y = np.asarray(n_chunk.y, dtype=np.float64)
                        dx = nc_x - t_cx
                        dy = nc_y - t_cy
                        d2 = dx * dx + dy * dy
                        in_scan = d2 <= (scan_rad_eff * scan_rad_eff)
                        if not in_scan.any():
                            return

                        nc_itc = np.asarray(getattr(n_chunk, itc_name))
                        not_target = (nc_itc != itc_val)

                        nc_tid = np.asarray(getattr(n_chunk, "tree_id", getattr(n_chunk, "treeID", nc_itc)))
                        is_tree = (nc_itc > 0) | (nc_tid > 0)

                        n_mask = np.zeros(nc_itc.shape, dtype=bool)
                        if rad_val > 0.0:
                            in_rad = d2 <= rad_sq
                            if full_neighbors and len(touching_tids_set) > 0:
                                is_full_tree = np.isin(nc_itc, list(touching_tids_set)) & not_target
                                if n_mode == "all":
                                    n_mask = is_full_tree | (in_rad & not_target)
                                elif n_mode == "trees_only":
                                    n_mask = is_full_tree
                                else:  # canopy
                                    n_mask = is_full_tree | (in_rad & not_target & (np.asarray(n_chunk.classification) == 5 if has_cls else False))
                            else:
                                if n_mode == "all":
                                    n_mask = in_rad & not_target
                                elif n_mode == "trees_only":
                                    n_mask = in_rad & not_target & is_tree
                                    if not n_mask.any() and has_cls:
                                        n_mask = in_rad & not_target & (np.asarray(n_chunk.classification) == 5)
                                    if not n_mask.any():
                                        n_mask = in_rad & not_target & (np.asarray(n_chunk.z) >= t_cz - 8.0)
                                else:  # "canopy"
                                    is_canopy = is_tree
                                    if has_cls:
                                        is_canopy = is_canopy | (np.asarray(n_chunk.classification) == 5)
                                    n_mask = in_rad & not_target & is_canopy
                                    if not n_mask.any():
                                        n_mask = in_rad & not_target & (np.asarray(n_chunk.z) >= t_cz - 8.0)

                        # Ground disc under the tree: ASPRS class 2 within ground_radius
                        if g_rad_val > 0.0:
                            g_m = d2 <= g_sq
                            if has_cls:
                                g_m = g_m & (np.asarray(n_chunk.classification) == 2)
                            else:
                                g_m = g_m & (np.asarray(n_chunk.z, dtype=np.float64) <= t_cz - 2.0)
                            n_mask = n_mask | (g_m & not_target & ~n_mask)

                        if not n_mask.any():
                            return

                        n_xs.append(nc_x[n_mask])
                        n_ys.append(nc_y[n_mask])
                        n_zs.append(np.asarray(n_chunk.z[n_mask], dtype=np.float64))
                        if has_rgb:
                            rr = (np.asarray(n_chunk.red[n_mask]) >> 8).astype(np.uint8)
                            gg = (np.asarray(n_chunk.green[n_mask]) >> 8).astype(np.uint8)
                            bb = (np.asarray(n_chunk.blue[n_mask]) >> 8).astype(np.uint8)
                            n_rs.append(np.column_stack((rr, gg, bb)))
                        if has_int:
                            n_ints.append(np.asarray(n_chunk.intensity[n_mask], dtype=np.uint16))
                        if has_cls:
                            n_classes.append(np.asarray(n_chunk.classification[n_mask], dtype=np.uint8))
                        for sname in scalar_names:
                            try:
                                n_scalar_chunks[sname].append(np.asarray(getattr(n_chunk, sname)[n_mask], dtype=np.float32))
                            except Exception:
                                pass

                    if self._chunk_index:
                        neigh_chunks = [
                            c for c in self._chunk_index
                            if not (c['max_x'] < t_cx - scan_rad_eff or c['min_x'] > t_cx + scan_rad_eff or
                                    c['max_y'] < t_cy - scan_rad_eff or c['min_y'] > t_cy + scan_rad_eff)
                        ]
                        if self._tree_index and touching_tids_set:
                            extra_c_idxs = set()
                            for tid in touching_tids_set:
                                extra_c_idxs.update(self._tree_index.get(tid, []))
                            existing_offsets = {c["point_offset"] for c in neigh_chunks}
                            for c in self._chunk_index:
                                if c.get("chunk_idx") in extra_c_idxs and c["point_offset"] not in existing_offsets:
                                    neigh_chunks.append(c)
                        for c in neigh_chunks:
                            reader.seek(c["point_offset"])
                            n_chunk = reader.read_points(c["count"])
                            _extract_from_chunk(n_chunk)
                    else:
                        reader.seek(0)
                        for n_chunk in reader.chunk_iterator(5_000_000):
                            nc_x_check = np.asarray(n_chunk.x, dtype=np.float64)
                            nc_y_check = np.asarray(n_chunk.y, dtype=np.float64)
                            if (nc_x_check.max() < t_cx - scan_rad_eff or nc_x_check.min() > t_cx + scan_rad_eff or
                                nc_y_check.max() < t_cy - scan_rad_eff or nc_y_check.min() > t_cy + scan_rad_eff):
                                continue
                            _extract_from_chunk(n_chunk)

                    if n_xs:
                        neighbor_count = sum(len(nx) for nx in n_xs)

                if neighbor_count > 0:
                    all_x = np.concatenate([t_x_arr, np.concatenate(n_xs)])
                    all_y = np.concatenate([t_y_arr, np.concatenate(n_ys)])
                    all_z = np.concatenate([t_z_arr, np.concatenate(n_zs)])
                    xyz_f64 = np.column_stack((all_x, all_y, all_z))
                    if has_rgb:
                        rgb = np.vstack([np.concatenate(rs), np.concatenate(n_rs)])
                    if has_int:
                        intensity = np.concatenate([np.concatenate(ints), np.concatenate(n_ints)])
                    if has_cls and classes:
                        classification = np.concatenate([np.concatenate(classes), np.concatenate(n_classes)])
                    scalars = {}
                    for sname in scalar_names:
                        t_sc = np.concatenate(scalar_chunks[sname]) if scalar_chunks[sname] else np.zeros(target_count, dtype=np.float32)
                        n_sc = np.concatenate(n_scalar_chunks[sname]) if n_scalar_chunks[sname] else np.zeros(neighbor_count, dtype=np.float32)
                        scalars[sname] = np.concatenate([t_sc, n_sc]).astype(np.float32)
                else:
                    xyz_f64 = np.column_stack((t_x_arr, t_y_arr, t_z_arr))
                    if has_rgb:
                        rgb = np.concatenate(rs)
                    if has_int:
                        intensity = np.concatenate(ints)
                    if has_cls and classes:
                        classification = np.concatenate(classes)
                    scalars = {}
                    for sname, chs in scalar_chunks.items():
                        if chs:
                            scalars[sname] = np.concatenate(chs).astype(np.float32)

        count = int(xyz_f64.shape[0])
        # Coordinates are centered relative to the target tree centroid so it remains dead-center in Three.js
        centered = (xyz_f64 - centroid).astype(np.float32)
        lo = centered.min(axis=0)
        hi = centered.max(axis=0)

        res = {
            "itc": itc_val,
            "count": count,
            "target_count": target_count if target_count > 0 else count,
            "neighbor_count": neighbor_count,
            "radius": rad_val,
            "neighbor_mode": n_mode,
            "full_neighbors": bool(full_neighbors),
            "indexing_active": getattr(self, "_is_indexing", False),
            "truncated": truncated,
            "centroid": [float(centroid[0]), float(centroid[1]), float(centroid[2])],
            "xyz": np.ascontiguousarray(centered, dtype=np.float32),
            "rgb": np.ascontiguousarray(rgb, dtype=np.uint8) if rgb is not None else None,
            "intensity": np.ascontiguousarray(intensity, dtype=np.uint16) if intensity is not None else None,
            "classification": np.ascontiguousarray(classification, dtype=np.uint8) if classification is not None else None,
            "scalars": scalars,
            "bbox_min": [float(lo[0]), float(lo[1]), float(lo[2])],
            "bbox_max": [float(hi[0]), float(hi[1]), float(hi[2])]
        }
        # B4: a truncated (early-exit) answer is not cacheable — the next call
        # should re-scan (and answer exactly once the background index lands).
        if not truncated:
            self._tree_cache_put(cache_key, res)
            if rad_val == 0.0 and g_rad_val == 0.0:
                self._tree_cache_put(itc_val, res)
        return res

    @_synchronized
    def get_trunk_points(self, itc_value: int, with_intensity: bool = False) -> Optional[np.ndarray]:
        """Stream out the trunk (wood) points of one tree as an (N,3) array
        (or (N,4) with intensity when with_intensity).

        Trunk is identified by the ForestFormer3D semantic label (semantic_pred==1
        = wood) when present, else ASPRS classification==4 (wood). If neither label
        exists, falls back to all points of the tree. Reads the LAS in chunks, so it
        never loads the whole cloud; used by the Reconstruction tab's cylinder fit.

        B2: synchronized like its neighbours — other threads swap las_path /
        las_data / the indexes while trunk QThreads call this, and the chunk
        lookup below is key-based (chunk_idx) so a reordered chunk index list
        can never seek into another file's offsets.
        """
        path = self.las_path
        if not path or not os.path.exists(path):
            return None
        itc_value = int(itc_value)

        # Instant path: if the cloud is already in RAM, filter it directly.
        if self.las_data is not None:
            dims = [d.name for d in self.las_data.point_format.dimensions]
            itc_name = next((n for n in ("itc", "treeID", "tree_id") if n in dims), None)
            if itc_name is None:
                return None
            m = np.asarray(getattr(self.las_data, itc_name)) == itc_value
            if "semantic_pred" in dims:
                m = m & (np.asarray(self.las_data.semantic_pred) == 1)
            elif "classification" in dims:
                m = m & (np.asarray(self.las_data.classification) == 4)
            if not m.any():
                return np.empty((0, 4 if with_intensity else 3), dtype=np.float64)
            cols = [np.asarray(self.las_data.x[m], dtype=np.float64),
                    np.asarray(self.las_data.y[m], dtype=np.float64),
                    np.asarray(self.las_data.z[m], dtype=np.float64)]
            if with_intensity:
                cols.append(np.asarray(self.las_data.intensity[m], dtype=np.float64)
                            if "intensity" in dims else np.zeros(int(m.sum())))
            return np.column_stack(cols)

        tx, ty, tz, ti = [], [], [], []   # trunk (wood) points (+intensity)
        ax, ay, az = [], [], []      # all points of the tree (fallback)
        with laspy.open(path) as reader:
            dims = [d.name for d in reader.header.point_format.dimensions]
            itc_name = next((n for n in ("itc", "treeID", "tree_id") if n in dims), None)
            if itc_name is None:
                return None
            has_sem = "semantic_pred" in dims
            has_cls = "classification" in dims
            has_int = "intensity" in dims

            # Fast path: reuse the editor's tree/chunk index to seek only the
            # chunks that contain this tree (same as get_tree_points), instead of
            # scanning the whole cloud. Fall back to a full scan if no index.
            # B2: look chunks up by their "chunk_idx" KEY (like get_tree_points)
            # — the list order of _chunk_index is not guaranteed to match the
            # index values, and a positional lookup would seek wrong offsets.
            def _indexed_chunks():
                if self._tree_index is not None and self._chunk_index \
                        and itc_value in self._tree_index:
                    target_chunk_ids = set(self._tree_index[itc_value])
                    for c in self._chunk_index:
                        if c.get("chunk_idx") in target_chunk_ids:
                            reader.seek(c["point_offset"])
                            yield reader.read_points(c["count"])
                elif self._chunk_index:
                    for c in self._chunk_index:
                        if c.get("min_itc", 0) <= itc_value <= c.get("max_itc", 0):
                            reader.seek(c["point_offset"])
                            yield reader.read_points(c["count"])
                else:
                    for chunk in reader.chunk_iterator(2_000_000):
                        yield chunk

            for chunk in _indexed_chunks():
                tid = np.asarray(getattr(chunk, itc_name))
                m = (tid == itc_value)
                if not m.any():
                    continue
                ax.append(np.asarray(chunk.x[m], dtype=np.float64))
                ay.append(np.asarray(chunk.y[m], dtype=np.float64))
                az.append(np.asarray(chunk.z[m], dtype=np.float64))
                if has_sem:
                    trunk = m & (np.asarray(chunk.semantic_pred) == 1)
                elif has_cls:
                    trunk = m & (np.asarray(chunk.classification) == 4)
                else:
                    trunk = None
                if trunk is not None and trunk.any():
                    tx.append(np.asarray(chunk.x[trunk], dtype=np.float64))
                    ty.append(np.asarray(chunk.y[trunk], dtype=np.float64))
                    tz.append(np.asarray(chunk.z[trunk], dtype=np.float64))
                    if has_int:
                        ti.append(np.asarray(chunk.intensity[trunk], dtype=np.float64))
        if tx:
            cols = [np.concatenate(tx), np.concatenate(ty), np.concatenate(tz)]
            if with_intensity:
                cols.append(np.concatenate(ti) if ti else np.zeros(len(cols[0])))
            return np.column_stack(cols)
        if ax:
            return np.column_stack([np.concatenate(ax), np.concatenate(ay), np.concatenate(az)])
        return np.empty((0, 4 if with_intensity else 3), dtype=np.float64)

    @_synchronized
    def export_tree_points(self, output_path: str, itc_value: int,
                           x: Optional[float] = None, y: Optional[float] = None,
                           radius: float = 0.0, neighbor_mode: str = "canopy",
                           keep_tree_ids: Optional[List[int]] = None,
                           ground_radius: float = 0.0,
                           is_all_points: bool = False,
                           full_neighbors: bool = False) -> int:
        """Extract the full-density tree/stand or all points currently displayed in the
        Forestry tab from the LAS master and write it to a LAS/LAZ file.

        Reuses `get_tree_points` or `get_all_points` (same query the WebGL viewer hit),
        so the export carries every attribute at full density. When `keep_tree_ids`
        is provided (an active Stand Filter), only points whose ITC or classification
        is in that set are written. Returns the number of points exported.
        """
        if is_all_points or itc_value <= 0:
            if self.las_data is None and self.las_path:
                # D1: same point-count guard as get_all_points — an
                # all-points export of a 200M-pt tract must not OOM the app.
                self._guard_full_read()
                self.load_las(self.las_path)
            if self.las_data is None:
                return 0

            if keep_tree_ids:
                keep = np.asarray(sorted({int(t) for t in keep_tree_ids}))
                extra_dims = [d.name for d in self.las_data.point_format.dimensions]
                itc_name = next((n for n in ("itc", "treeID", "tree_id") if n in extra_dims), None)
                if itc_name is not None:
                    sel = np.isin(np.asarray(getattr(self.las_data, itc_name)), keep)
                elif "classification" in extra_dims:
                    sel = np.isin(np.asarray(self.las_data.classification), keep)
                else:
                    sel = np.ones(len(self.las_data), dtype=bool)

                if not sel.any():
                    return 0
                out = self.las_data[sel]
            else:
                out = self.las_data

            out.header.vlrs = [v for v in out.header.vlrs if getattr(v, "user_id", "") != "copc"]
            if hasattr(out.header, "evlrs") and out.header.evlrs:
                out.header.evlrs = [v for v in out.header.evlrs if getattr(v, "user_id", "") != "copc"]
            out.write(output_path)
            print(f"[PointCloudManager] Extracted {len(out):,} full-cloud points -> {output_path}")
            return len(out)

        res = self.get_tree_points(itc_value, x=x, y=y, radius=radius,
                                   neighbor_mode=neighbor_mode,
                                   ground_radius=ground_radius,
                                   full_neighbors=full_neighbors)
        if not res or res.get("count", 0) == 0:
            return 0

        centroid = np.asarray(res["centroid"], dtype=np.float64)
        xyz = np.asarray(res["xyz"], dtype=np.float64) + centroid  # centered -> master CRS
        rgb = res.get("rgb")
        intensity = res.get("intensity")
        classification = res.get("classification")
        scalars = res.get("scalars") or {}

        # Apply the active stand filter: keep only the checked trees or classes
        if keep_tree_ids:
            keep = np.asarray(sorted({int(t) for t in keep_tree_ids}))
            itc_name = next((n for n in ("itc", "treeID", "tree_id") if n in scalars), None)
            if itc_name is not None:
                sel = np.isin(np.asarray(scalars[itc_name]), keep)
            elif classification is not None:
                sel = np.isin(np.asarray(classification), keep)
            else:
                sel = np.ones(xyz.shape[0], dtype=bool)

            if not sel.any():
                return 0
            xyz = xyz[sel]
            if rgb is not None:
                rgb = np.asarray(rgb)[sel]
            if intensity is not None:
                intensity = np.asarray(intensity)[sel]
            if classification is not None:
                classification = np.asarray(classification)[sel]
            scalars = {k: np.asarray(v)[sel] for k, v in scalars.items()}

        # Rebuild on the master header to preserve point format, scale & offset
        if self.las_data is not None:
            header = self.las_data.header
        elif self.las_path:
            with laspy.open(self.las_path) as reader:
                header = reader.header
        else:
            return 0

        # The exported subset has its own point order, so the master's COPC
        # octree VLRs (offsets/counts of the full cloud) no longer apply
        out = laspy.LasData(copy.deepcopy(header))
        out.header.vlrs = [v for v in out.header.vlrs if getattr(v, "user_id", "") != "copc"]
        if hasattr(out.header, "evlrs") and out.header.evlrs:
            out.header.evlrs = [v for v in out.header.evlrs if getattr(v, "user_id", "") != "copc"]
        n_out = int(xyz.shape[0])
        out.points.resize(n_out)
        out.x = xyz[:, 0]
        out.y = xyz[:, 1]
        out.z = xyz[:, 2]
        if rgb is not None:
            rgb16 = (np.asarray(rgb, dtype=np.uint16) << 8)  # 8-bit back to 16-bit LAS range
            out.red = rgb16[:, 0]
            out.green = rgb16[:, 1]
            out.blue = rgb16[:, 2]
        if intensity is not None:
            out.intensity = np.asarray(intensity, dtype=np.uint16)
        if classification is not None:
            out.classification = np.asarray(classification, dtype=np.uint8)
        for name, values in scalars.items():
            try:
                dim = header.point_format.dimension_by_name(name)
                setattr(out, name, np.asarray(values, dtype=dim.dtype))
            except Exception:
                pass

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        print(f"[PointCloudManager] Extracting tree #{res.get('itc')} stand -> {output_path}...")
        if output_path.lower().endswith(".copc.laz"):
            # COPC = LAZ 1.4 + octree index VLRs; attributes are untouched, so
            # this is the same lossless point data, ready for streaming viewers
            import tempfile
            from copc_writer import write_copc
            fd, tmp_laz = tempfile.mkstemp(suffix=".laz", prefix="tree_extract_")
            os.close(fd)
            try:
                out.write(tmp_laz)
                write_copc(Path(tmp_laz), Path(output_path))
            finally:
                try:
                    os.remove(tmp_laz)
                except OSError:
                    pass
        else:
            out.write(output_path)
        return int(xyz.shape[0])

    @_synchronized
    def save_las(self, output_path: str):
        """Save the in-memory point cloud to disk."""
        if self.las_data is None:
            raise ValueError("No point cloud loaded to save.")

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        print(f"[PointCloudManager] Writing updated LAS/LAZ to: {output_path}...")

        if hasattr(self.las_data.header, "vlrs") and self.las_data.header.vlrs:
            self.las_data.header.vlrs = [v for v in self.las_data.header.vlrs if getattr(v, "user_id", "") != "copc"]
        if hasattr(self.las_data.header, "evlrs") and self.las_data.header.evlrs:
            self.las_data.header.evlrs = [v for v in self.las_data.header.evlrs if getattr(v, "user_id", "") != "copc"]
        if hasattr(self.las_data, "evlrs") and self.las_data.evlrs:
            self.las_data.evlrs = [v for v in self.las_data.evlrs if getattr(v, "user_id", "") != "copc"]

        self.las_data.write(output_path)
        self.has_unsaved_changes = False
        print("[PointCloudManager] Save complete.")

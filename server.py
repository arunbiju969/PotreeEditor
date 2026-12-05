"""
Local HTTP Server for Potree Hybrid Viewer.
Supports:
- HTTP 206 Partial Content (Range requests) for Potree 2.0 octree chunks.
- Serving Potree core assets from the main Potree project directory.
- Serving converted point cloud directories from arbitrary user paths.
- REST API for polygon selection, point picking, optimistic visual staging, and LAS data mutations.
"""

import os
import sys
import time
import json
import re
import secrets
import mimetypes
from http.server import HTTPServer, BaseHTTPRequestHandler
import socketserver
import threading
from typing import Optional, Dict, Any, Callable, List, Union
from urllib.parse import urlparse, unquote

from pointcloud_manager import PointCloudManager

# Largest POST body accepted (JSON control messages; polygon point lists for
# very large lasso selections can reach a few MB).
MAX_POST_BYTES = 256 * 1024 * 1024


class HybridRequestHandler(BaseHTTPRequestHandler):
    # HTTP/1.1 enables keep-alive: one TCP connection serves many octree
    # range requests instead of one connect+thread per chunk. Every response
    # below therefore carries an exact Content-Length.
    protocol_version = "HTTP/1.1"

    potree_root: str = ""
    web_root: str = ""
    pointcloud_routes: Dict[str, str] = {}  # alias -> directory path
    manager: Optional[PointCloudManager] = None
    on_event_callback: Optional[Callable[[str, Any], None]] = None
    # Security (2026-12-04 lockdown): per-session bearer token injected into
    # index.html, plus an Origin/Host allowlist so no foreign page — and no
    # DNS-rebinding host — can read or mutate the bridge.
    auth_token: str = ""
    allowed_origins: set = set()

    def _notify_event(self, event_name: str, data: Any):
        if self.on_event_callback:
            try:
                self.on_event_callback(event_name, data)
            except Exception as e:
                print(f"[HybridRequestHandler] Error in event dispatch: {e}")

    def log_message(self, format, *args):
        # Suppress routine GET logging to keep terminal output clean
        pass

    # ------------------------------------------------------------------ #
    # Security helpers
    # ------------------------------------------------------------------ #
    def _send_json(self, obj: Any, status: int = 200):
        """Send a JSON response with an exact Content-Length (HTTP/1.1)."""
        try:
            body = json.dumps(obj).encode("utf-8")
        except (TypeError, ValueError):
            body = json.dumps({"error": "response not serializable"}).encode("utf-8")
            status = 500
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _guard_request(self) -> bool:
        """Host + Origin allowlist. Returns True when the request may proceed.

        - Host must be a loopback name: blocks DNS-rebinding pages whose
          origin resolves to 127.0.0.1 but present a foreign Host header.
        - Origin (sent by browsers on fetch/XHR, including same-origin POST)
          must be one of this server's own origins: blocks every foreign page.
        """
        host = (self.headers.get("Host") or "").split(":")[0].lower()
        if host and host not in ("127.0.0.1", "localhost", "[::1]"):
            self._send_json({"error": "forbidden host"}, 403)
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin not in self.allowed_origins:
            self._send_json({"error": "forbidden origin"}, 403)
            return False
        return True

    def _check_auth(self) -> bool:
        """Bearer-token gate for /api/* — the page receives the token via the
        script injected into index.html; anything else gets a 401."""
        if not self._guard_request():
            return False
        token = self.headers.get("X-PotreeEdit-Token")
        if not token or token != self.auth_token:
            self._send_json({"error": "unauthorized"}, 401)
            return False
        return True

    @staticmethod
    def _safe_join(base: str, rel: str) -> Optional[str]:
        """Join `rel` under `base` and verify the resolved real path stays
        inside it. Resolves symlinks and '..' (including percent-encoded
        variants, since `rel` is unquoted by the caller); returns None on
        escape. This replaces the old pre-unquote '/../' substring check."""
        base_real = os.path.realpath(base)
        candidate = os.path.realpath(os.path.join(base_real, rel))
        if candidate == base_real or candidate.startswith(base_real + os.sep):
            return candidate
        return None

    def _send_not_found(self):
        # Generic body: never echo filesystem paths back to the client.
        body = b"404 Not Found"
        self.send_response(404)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        # No CORS headers anywhere: the viewer page is same-origin, so a
        # preflight from a foreign page must simply fail.
        self.send_response(405)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        try:
            self._handle_get()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:
            print(f"[HybridRequestHandler] GET error on {self.path}: {e}")
            try:
                self._send_json({"error": "internal server error", "detail": str(e)}, 500)
            except Exception:
                pass

    def _handle_get(self):
        raw_url = self.path
        if "/../" in raw_url:
            # If relative paths were appended across query strings:
            # e.g., /clouds/foo/metadata.json?t=123/../octree.bin -> /clouds/foo/octree.bin
            parts = raw_url.split("/../")
            base_part = parts[0].split("?")[0]
            parent_dir = os.path.dirname(base_part)
            clean_rel = "/../".join(parts[1:])
            raw_url = os.path.normpath(os.path.join(parent_dir, clean_rel))

        parsed = urlparse(raw_url)
        path = unquote(parsed.path)

        if not self._guard_request():
            return

        # 1. API Status (token-gated: not called by the app's own JS)
        if path == "/api/status":
            if not self._check_auth():
                return
            status = {
                "active_las": self.manager.las_path if self.manager else None,
                "has_unsaved": self.manager.has_unsaved_changes if self.manager else False,
                "selected_count": len(self.manager.selected_indices) if (self.manager and self.manager.selected_indices is not None) else 0,
                "staged_count": len(self.manager.staged_edits) if self.manager else 0,
                "staged_edits": self.manager.get_staged_edits() if self.manager else [],
                "indexing": self.manager.get_indexing_status() if self.manager else None
            }
            return self._send_json(status)

        if path == "/api/crowns":
            if not self._check_auth():
                return
            payload = (
                self.manager.crown_polygons
                if (self.manager and self.manager.crown_polygons is not None)
                else {"crowns": [], "origin": [0, 0, 0], "summary": {"count": 0}}
            )
            return self._send_json(payload)

        # 2. Web UI files (e.g. /, /index.html, /app.js, /style.css)
        if path == "/" or path == "/index.html":
            return self._serve_index()
        elif path.startswith("/web/"):
            rel = path[len("/web/"):]
            file_path = self._safe_join(self.web_root, rel)
            if file_path is None:
                return self._send_not_found()
            return self._serve_file(file_path)

        # 3. Potree core assets (/build/..., /libs/..., /resources/..., /src/...)
        for prefix in ["/build/", "/libs/", "/resources/", "/src/"]:
            if path.startswith(prefix):
                rel = path.lstrip("/")
                file_path = self._safe_join(self.potree_root, rel)
                if file_path is None:
                    return self._send_not_found()
                return self._serve_file(file_path)

        # 4. Point cloud routes (/clouds/<alias>/...)
        if path.startswith("/clouds/"):
            parts = path[len("/clouds/"):].split("/", 1)
            alias = parts[0]
            rel_file = parts[1] if len(parts) > 1 else ""
            if alias in self.pointcloud_routes:
                base_dir = self.pointcloud_routes[alias]
                file_path = self._safe_join(base_dir, rel_file)
                if file_path is None:
                    return self._send_not_found()
                return self._serve_file(file_path, no_store=True)

        # Not found
        self._send_not_found()

    def _serve_index(self):
        """Serve index.html with the per-session bridge token injected.

        The token is unguessable by any foreign page; the app's own page
        receives it inline and attaches it as X-PotreeEdit-Token on every
        /api/* call (see web/app.js postJSON)."""
        file_path = os.path.join(self.web_root, "index.html")
        if not os.path.isfile(file_path):
            return self._send_not_found()
        with open(file_path, "rb") as f:
            html = f.read()
        inject = (
            '<script>window.__POTREEEDIT_TOKEN__ = '
            + json.dumps(self.auth_token) + ';</script>'
        ).encode("utf-8")
        marker = b"<head>"
        if marker in html:
            html = html.replace(marker, marker + inject, 1)
        else:
            html = inject + html
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.end_headers()
        self.wfile.write(html)

    def do_POST(self):
        try:
            self._handle_post()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:
            print(f"[HybridRequestHandler] POST error on {self.path}: {e}")
            try:
                self._send_json({"error": "internal server error", "detail": str(e)}, 500)
            except Exception:
                pass

    def _handle_post(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if not self._guard_request():
            return
        if not path.startswith("/api/"):
            return self._send_not_found()
        if not self._check_auth():
            return

        # Bounded body read; malformed sizes/JSON are 400s, not dead threads.
        try:
            content_length = int(self.headers.get("Content-Length", 0))
        except (TypeError, ValueError):
            return self._send_json({"error": "invalid Content-Length"}, 400)
        if content_length < 0:
            return self._send_json({"error": "invalid Content-Length"}, 400)
        if content_length > MAX_POST_BYTES:
            return self._send_json({"error": "payload too large"}, 413)
        body = self.rfile.read(content_length) if content_length > 0 else b"{}"
        try:
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
        except Exception:
            return self._send_json({"error": "malformed JSON body"}, 400)

        result = {}

        if path == "/api/select_polygon":
            coords = data.get("coordinates", [])
            points_3d = data.get("points_3d", [])
            if self.manager:
                self.manager.current_selection = {
                    "type": "polygon",
                    "coords": coords,
                    "points_3d": points_3d
                }
                result = self.manager.select_by_polygon_2d(coords)
                if self.on_event_callback:
                    self.on_event_callback("selection_changed", result)

        elif path == "/api/select_box":
            min_pt = data.get("min", [0, 0, 0])
            max_pt = data.get("max", [0, 0, 0])
            if self.manager:
                self.manager.current_selection = {
                    "type": "box",
                    "min": min_pt,
                    "max": max_pt
                }
                result = self.manager.select_by_box_3d(min_pt, max_pt)
                if self.on_event_callback:
                    self.on_event_callback("selection_changed", result)

        elif path == "/api/pick_point":
            x = data.get("x", 0.0)
            y = data.get("y", 0.0)
            z = data.get("z", 0.0)
            if self.manager:
                picked = self.manager.pick_point(x, y, z)
                if picked is None:
                    picked = {"x": x, "y": y, "z": z}
                # Streaming mode: the manager has no per-point access; the ITC
                # travels back from the GPU octree attribute the browser picked.
                if picked.get("itc") is None and data.get("itc") is not None:
                    try:
                        picked["itc"] = int(data["itc"])
                    except (TypeError, ValueError):
                        pass
                if data.get("attributes"):
                    picked["attributes"] = data["attributes"]
                result = {"picked": picked}
                if self.on_event_callback and picked:
                    self.on_event_callback("point_picked", picked)
                # Background pre-warm tree points for full-density viewer
                if picked.get("itc") is not None and hasattr(self.manager, "prefetch_tree"):
                    try:
                        itc_num = int(picked["itc"])
                        if itc_num > 0:
                            self.manager.prefetch_tree(itc_num, x, y)
                    except (ValueError, TypeError):
                        pass

        elif path == "/api/stage_edit":
            if self.manager:
                staged = self.manager.add_staged_edit(data)
                result = {
                    "success": True,
                    "edit": staged,
                    "staged_count": len(self.manager.staged_edits)
                }
                if self.on_event_callback:
                    self.on_event_callback("edit_staged", result)

        elif path == "/api/remove_staged_edit":
            edit_id = data.get("id")
            if self.manager and edit_id:
                removed = self.manager.remove_staged_edit(edit_id)
                result = {
                    "success": removed,
                    "id": edit_id,
                    "staged_count": len(self.manager.staged_edits)
                }
                if self.on_event_callback:
                    self.on_event_callback("edit_removed", result)

        elif path == "/api/clear_staged_edits":
            if self.manager:
                self.manager.clear_staged_edits()
                result = {
                    "success": True,
                    "staged_count": 0
                }
                if self.on_event_callback:
                    self.on_event_callback("edits_cleared", result)

        elif path == "/api/edit":
            action = data.get("action")
            val = data.get("value")
            count = 0
            if self.manager:
                # Coerce BEFORE dispatch: attribute access on the manager
                # would otherwise raise AttributeError past the 400 guard.
                try:
                    ival = None if action == "delete" else int(val)
                except (TypeError, ValueError):
                    return self._send_json({"error": "value must be numeric"}, 400)
                try:
                    if action == "assign_itc":
                        count = self.manager.assign_itc(ival)
                    elif action == "set_classification":
                        count = self.manager.set_classification(ival)
                    elif action == "mark_noise":
                        count = self.manager.mark_as_noise(noise_itc=ival if val else 9999)
                    elif action == "delete":
                        count = self.manager.delete_selected_points()
                    else:
                        return self._send_json({"error": f"unknown action: {action!r}"}, 400)
                except (TypeError, ValueError):
                    return self._send_json({"error": "value must be numeric"}, 400)

                result = {"success": True, "action": action, "modified_count": count}
                if self.on_event_callback:
                    self.on_event_callback("edit_applied", result)

        elif path == "/api/save_las":
            save_path = data.get("path")
            if not save_path:
                return self._send_json({"success": False, "error": "missing path"}, 400)
            # Path containment: writes are only allowed inside the active
            # editing workspace or beside the open master cloud — never an
            # arbitrary filesystem location.
            allowed_roots = []
            ws = getattr(self.manager, "workspace", None) if self.manager else None
            if ws is not None:
                allowed_roots.append(getattr(ws, "root", ""))
            las_path = getattr(self.manager, "las_path", None) if self.manager else None
            if las_path:
                allowed_roots.append(os.path.dirname(os.path.abspath(las_path)))
            real_save = os.path.realpath(save_path)
            contained = any(
                root and (real_save == os.path.realpath(root)
                          or real_save.startswith(os.path.realpath(root) + os.sep))
                for root in allowed_roots
            )
            if not contained:
                return self._send_json(
                    {"success": False, "error": "path outside the editing workspace"}, 403)
            if self.manager:
                try:
                    self.manager.save_las(save_path)
                    result = {"success": True, "path": save_path}
                    if self.on_event_callback:
                        self.on_event_callback("saved", result)
                except Exception as e:
                    result = {"success": False, "error": str(e)}

        elif path == "/api/get_all_points":
            if self.manager:
                payload = self.manager.get_all_points()
                self._send_tree_binary(payload)
                return

        elif path == "/api/get_tree":
            if self.manager and data.get("itc") is not None:
                try:
                    itc = int(data["itc"])
                    x = float(data["x"]) if data.get("x") is not None else None
                    y = float(data["y"]) if data.get("y") is not None else None
                    radius = float(data.get("radius", 0.0))
                    neighbor_mode = str(data.get("neighbor_mode", "trees_only"))
                    ground_radius = float(data.get("ground_radius", 0.0))
                    full_neighbors = bool(data.get("full_neighbors", False))
                except (TypeError, ValueError):
                    return self._send_json({"error": "itc/x/y/radius must be numeric"}, 400)
                if itc == 0 or data.get("all_points"):
                    payload = self.manager.get_all_points()
                    self._send_tree_binary(payload)
                    return
                payload = self.manager.get_tree_points(itc, x=x, y=y, radius=radius,
                                                       neighbor_mode=neighbor_mode,
                                                       ground_radius=ground_radius,
                                                       full_neighbors=full_neighbors)
                self._send_tree_binary(payload)
                return

        elif path == "/api/segment_tree":
            # Same tree/stand point set as /api/get_tree, labelled by
            # ForestFormer3D: tree_id column carries the FF3D instance
            # (0 = ground, 1..n = each detected tree) instead of the ITC id.
            if self.manager and data.get("itc") is not None:
                try:
                    itc = int(data["itc"])
                    x = float(data["x"]) if data.get("x") is not None else None
                    y = float(data["y"]) if data.get("y") is not None else None
                    radius = float(data.get("radius", 0.0))
                    ground_radius = float(data.get("ground_radius", 0.0))
                    keep_tree_ids = data.get("keep_tree_ids")
                    if keep_tree_ids is not None:
                        keep_tree_ids = [int(k) for k in keep_tree_ids]
                except (TypeError, ValueError):
                    return self._send_json({"error": "itc/x/y/radius/keep_tree_ids must be numeric"}, 400)
                neighbor_mode = str(data.get("neighbor_mode", "trees_only"))
                full_neighbors = bool(data.get("full_neighbors", False))

                target_str = f"Tree #{itc}" if (not keep_tree_ids or itc in keep_tree_ids) else f"stand selection near Tree #{itc}"
                self._notify_event("segmentation_step", {
                    "step": 1, "total": 5, "stage": "query", "category": "QUERY",
                    "msg": f"Extracting full-density points for {target_str} (radius={radius:.0f}m, mode={neighbor_mode})...",
                    "itc": itc
                })

                t0 = time.time()
                payload = self.manager.get_tree_points(itc, x=x, y=y, radius=radius,
                                                       neighbor_mode=neighbor_mode,
                                                       ground_radius=ground_radius,
                                                       full_neighbors=full_neighbors)
                pts_cnt = payload.get("count", 0) if payload else 0
                t_cnt = payload.get("target_count", 0) if payload else 0
                n_cnt = payload.get("neighbor_count", 0) if payload else 0

                self._notify_event("segmentation_step", {
                    "step": 1, "total": 5, "stage": "query_done", "category": "QUERY",
                    "msg": f"Extracted {pts_cnt:,} points from master LAS ({t_cnt:,} target, {n_cnt:,} neighbors) in {time.time()-t0:.2f}s.",
                    "itc": itc
                })

                if payload and pts_cnt > 0:
                    import numpy as np
                    from ff3d_module import get_module
                    payload = dict(payload)
                    scalars = dict(payload.get("scalars") or {})

                    # If keep_tree_ids is provided (e.g. from an active Stand Filter),
                    # restrict segmentation to only the selected tree/canopy points:
                    if keep_tree_ids is not None:
                        keep = set(int(t) for t in keep_tree_ids)
                        itc_name = next((n for n in ("itc", "treeID", "tree_id") if n in scalars), None)
                        if itc_name is not None:
                            arr_itc = np.asarray(scalars[itc_name], dtype=np.int64)
                            sel = np.isin(arr_itc, list(keep))
                            if sel.any():
                                filtered_xyz = np.asarray(payload["xyz"])[sel]
                                payload["xyz"] = filtered_xyz
                                if payload.get("rgb") is not None:
                                    payload["rgb"] = np.asarray(payload["rgb"])[sel]
                                if payload.get("intensity") is not None:
                                    payload["intensity"] = np.asarray(payload["intensity"])[sel]
                                if payload.get("classification") is not None:
                                    payload["classification"] = np.asarray(payload["classification"])[sel]
                                scalars = {k: np.asarray(v)[sel] for k, v in scalars.items()}
                                payload["scalars"] = scalars
                                payload["count"] = int(sel.sum())
                                target_cnt = payload.get("target_count", 0)
                                payload["target_count"] = int(np.sum(sel[:min(target_cnt, len(sel))]))
                                payload["neighbor_count"] = payload["count"] - payload["target_count"]
                                payload["bbox_min"] = [float(val) for val in filtered_xyz.min(axis=0)]
                                payload["bbox_max"] = [float(val) for val in filtered_xyz.max(axis=0)]

                                self._notify_event("segmentation_step", {
                                    "step": 2, "total": 5, "stage": "filter", "category": "STAND",
                                    "msg": f"Stand Filter applied: isolated {payload['count']:,} points matching selection {list(keep)}.",
                                    "itc": itc
                                })
                            else:
                                self._notify_event("segmentation_step", {
                                    "step": 2, "total": 5, "stage": "filter_warn", "category": "WARN",
                                    "msg": f"Stand Filter {list(keep)} matched 0 points; using all {payload['count']:,} points.",
                                    "itc": itc
                                })
                    else:
                        self._notify_event("segmentation_step", {
                            "step": 2, "total": 5, "stage": "filter", "category": "STAND",
                            "msg": f"Stand Filter: No filter active — using all {payload['count']:,} points for AI segmentation.",
                            "itc": itc
                        })

                    xyz = np.asarray(payload["xyz"], dtype=np.float32)
                    if len(xyz) == 0:
                        self._notify_event("segmentation_step", {
                            "step": 3, "total": 5, "stage": "error", "category": "ERROR",
                            "msg": "No points available for segmentation after applying filter.",
                            "itc": itc
                        })
                        self.send_error(400, "No points available for segmentation after applying filter.")
                        return

                    self._notify_event("segmentation_step", {
                        "step": 3, "total": 5, "stage": "inference", "category": "GPU",
                        "msg": f"Executing ForestFormer3D 3D neural network inference on {len(xyz):,} points (GPU)...",
                        "itc": itc
                    })

                    t_inf0 = time.time()
                    _sem, inst, _scores = get_module().predict(xyz)
                    t_inf = time.time() - t_inf0
                    n_trees = int(np.unique(inst[inst >= 0]).size)

                    ff_ids = np.where(inst < 0, 0, inst + 1).astype(np.float32)
                    scalars["itc"] = ff_ids          # JS colours from the itc scalar
                    payload["scalars"] = scalars
                    payload["ff3d_trees"] = n_trees

                    self._notify_event("segmentation_step", {
                        "step": 3, "total": 5, "stage": "inference_done", "category": "AI",
                        "msg": f"Neural network inference complete in {t_inf:.2f}s: detected {n_trees} individual trees!",
                        "itc": itc, "n_trees": n_trees
                    })

                    self._notify_event("segmentation_step", {
                        "step": 4, "total": 5, "stage": "export", "category": "EXPORT",
                        "msg": "Writing canonical split LAS with instance masks and metadata...",
                        "itc": itc
                    })

                    las_out = self._write_ff3d_las(itc, xyz, _sem, inst, _scores, payload)
                    if las_out:
                        payload["ff3d_las"] = las_out
                        self._notify_event("segmentation_step", {
                            "step": 4, "total": 5, "stage": "export_done", "category": "EXPORT",
                            "msg": f"Canonical split LAS written: {os.path.basename(las_out)}",
                            "itc": itc, "las_path": las_out
                        })

                    self._notify_event("segmentation_step", {
                        "step": 5, "total": 5, "stage": "transmit", "category": "VIEWPORT",
                        "msg": f"Streaming binary point buffer ({len(xyz):,} points, {n_trees} trees) to 3D viewport...",
                        "itc": itc
                    })

                self._send_tree_binary(payload)
                return

        elif path == "/api/event":
            event_name = data.get("event")
            if self.on_event_callback and event_name:
                self.on_event_callback(event_name, data)
            result = {"success": True}

        else:
            # Unknown POST path: 404 JSON, never a silent 200 {}.
            return self._send_json({"error": f"unknown endpoint: {path}"}, 404)

        return self._send_json(result)

    def _send_tree_binary(self, payload):
        """
        Binary tree-response for /api/get_tree:
          u32 magic 'TREE' | u32 version | u32 count | u32 flags (1=rgb, 2=intensity, 4=classification, 8=has_scalars)
          f64 centroid[3] | f32 bbox_min[3] | f32 bbox_max[3]
          [if flags & 8: u32 meta_len | utf-8 json bytes (meta_len) | padding to 4 bytes]
          xyz float32[n*3] | rgb uint8[n*3] | padding | intensity uint16[n] | classification uint8[n] | padding to 4 bytes
          [if flags & 8: for each sname in meta.scalars: float32[n]]

        Wire format is unchanged (web/app.js replicates the padding rules
        below); the addition is an exact Content-Length so HTTP/1.1
        keep-alive works instead of tearing down the connection per tree.
        """
        import numpy as np
        import struct

        if payload is None:
            payload = {"count": 0}
        count = payload.get("count", 0)
        flags = 0
        if payload.get("rgb") is not None:
            flags |= 1
        if payload.get("intensity") is not None:
            flags |= 2
        if payload.get("classification") is not None:
            flags |= 4

        scalars = payload.get("scalars", {})
        has_scalars = bool(scalars and count > 0)
        has_neighbors = bool(payload.get("neighbor_count", 0) > 0)
        has_all_points = bool(payload.get("is_all_points", False))
        if has_scalars or has_neighbors or has_all_points:
            flags |= 8

        header = struct.pack(
            "<4sIII3d6f",
            b"TREE", 2, count, flags,
            *payload.get("centroid", [0.0, 0.0, 0.0]),
            *payload.get("bbox_min", [0.0, 0.0, 0.0]),
            *payload.get("bbox_max", [0.0, 0.0, 0.0])
        )

        # --- size pass: computed from array nbytes, no extra copies ---
        meta_bytes = b""
        if count > 0 and (has_scalars or payload.get("neighbor_count", 0) > 0 or payload.get("is_all_points", False)):
            scalar_names_meta = list(scalars.keys()) if has_scalars else []
            meta_dict = {
                "scalars": scalar_names_meta,
                "target_count": payload.get("target_count", count),
                "neighbor_count": payload.get("neighbor_count", 0),
                "radius": payload.get("radius", 0.0),
                "neighbor_mode": payload.get("neighbor_mode", "trees_only"),
                "full_neighbors": bool(payload.get("full_neighbors", False)),
                "is_all_points": bool(payload.get("is_all_points", False)),
                "total_points": payload.get("total_points", count),
                "display_points": payload.get("display_points", count),
            }
            if "trees_summary" in payload:
                meta_dict["trees"] = payload["trees_summary"]
            if payload.get("ff3d_trees") is not None:
                meta_dict["ff3d_trees"] = int(payload["ff3d_trees"])
            if payload.get("ff3d_las"):
                meta_dict["ff3d_las"] = str(payload["ff3d_las"])
            meta_json = json.dumps(meta_dict).encode("utf-8")
            pad_meta = (4 - ((4 + len(meta_json)) % 4)) % 4
            meta_bytes = struct.pack("<I", len(meta_json)) + meta_json + b"\x00" * pad_meta

        xyz_arr = np.asarray(payload["xyz"] if payload.get("xyz") is not None else np.zeros(0, dtype=np.float32), dtype=np.float32)
        rgb_arr = np.asarray(payload["rgb"], dtype=np.uint8) if (count > 0 and flags & 1) else None
        rgb_pad = 1 if (rgb_arr is not None and len(rgb_arr) % 2 != 0) else 0
        intensity_arr = np.asarray(payload["intensity"], dtype=np.uint16) if (count > 0 and flags & 2) else None
        cls_arr = np.asarray(payload["classification"], dtype=np.uint8) if (count > 0 and flags & 4) else None
        # Scalar padding mirrors the historical cls-only rule replicated in
        # web/app.js — do not change one side without the other.
        cls_len = len(cls_arr) if cls_arr is not None else 0
        scalar_names = list(scalars.keys()) if (count > 0 and has_scalars) else []
        scalar_arrs = [np.asarray(scalars[s], dtype=np.float32) for s in scalar_names]
        pad_scalars = (4 - (cls_len % 4)) % 4 if scalar_arrs else 0

        total = len(header) + len(meta_bytes) + xyz_arr.nbytes
        if rgb_arr is not None:
            total += rgb_arr.nbytes + rgb_pad
        if intensity_arr is not None:
            total += intensity_arr.nbytes
        total += cls_len + pad_scalars + sum(a.nbytes for a in scalar_arrs)

        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(total))
        self.end_headers()
        self.wfile.write(header)
        if count == 0:
            return

        if meta_bytes:
            self.wfile.write(meta_bytes)

        self.wfile.write(xyz_arr.tobytes())
        if rgb_arr is not None:
            self.wfile.write(rgb_arr.tobytes())
            if rgb_pad:
                self.wfile.write(b"\x00")  # 2-byte alignment padding for uint16 intensity
        if intensity_arr is not None:
            self.wfile.write(intensity_arr.tobytes())
        if cls_arr is not None:
            self.wfile.write(cls_arr.tobytes())

        if pad_scalars:
            self.wfile.write(b"\x00" * pad_scalars)
        for arr in scalar_arrs:
            self.wfile.write(arr.tobytes())


    def _write_ff3d_las(self, itc, xyz, sem, inst, scores, payload):
        """Persist the segmentation result: the exact points that were shown,
        with the master's header (CRS/scales) plus ff3d_tree_id / ff3d_semantic
        / ff3d_score columns. Saved next to the master file."""
        import os
        import numpy as np
        try:
            import laspy
        except ImportError:
            return None
        src = getattr(self.manager, "las_path", None)
        hdr = None
        master_hdr = None
        if src and os.path.exists(src):
            try:
                with laspy.open(src) as r:
                    master_hdr = r.header
            except Exception:
                master_hdr = None
        # Format-3 point format with the ff3d columns declared up front (the
        # record stride must include them before arrays are assigned).
        pf = laspy.PointFormat(3)
        try:
            for name, dtype in (("ff3d_tree_id", "int32"),
                                ("ff3d_semantic", "uint8"),
                                ("ff3d_score", "float32")):
                pf.add_extra_dimension(laspy.ExtraBytesParams(name=name, type=np.dtype(dtype)))
        except Exception:
            pass   # older laspy: standard dims only
        hdr = laspy.LasHeader(point_format=pf, version="1.4")
        if master_hdr is not None:
            # Inherit the master's scales, offsets and CRS VLRs (drop LASzip;
            # output is uncompressed .las).
            hdr.scales = master_hdr.scales
            hdr.offsets = master_hdr.offsets
            src_vlrs = list(getattr(master_hdr, "vlrs",
                                    getattr(master_hdr, "vlr_list", [])))
            # laspy VLR objects expose user_id / record_id / description
            # (there is no `srcl_id` — the old filter matched nothing and
            # silently dropped every CRS record). Record ids: 2111/2112 =
            # OGC WKT2/WKT1, 34735-34738 = GeoTIFF geokeys / ESRI Pe; the
            # same proven set copc_writer uses.
            crs_records = (2111, 2112, 34735, 34736, 34737, 34738)

            def _is_crs_vlr(v):
                if getattr(v, "user_id", "") in ("LASF_Projection", "WKT", "OGC WKT",
                                                 "GeoTIFF", "ESRI", "OGC MR Mapping"):
                    return True
                if getattr(v, "record_id", 0) in crs_records:
                    return True
                desc = (getattr(v, "description", "") or "").lower()
                return any(k in desc for k in ("projection", "wkt", "geotiff", "crs"))

            keep = [v for v in src_vlrs if _is_crs_vlr(v)]
            try:
                hdr.vlrs = keep
            except AttributeError:
                hdr.vlr_list = keep
        out = laspy.LasData(hdr)
        # Tree payload xyz is centroid-relative; restore master CRS coords.
        cen = np.asarray(payload.get("centroid", [0.0, 0.0, 0.0]), dtype=np.float64)
        xyz = np.asarray(xyz, dtype=np.float64) + cen
        out.x = np.asarray(xyz[:, 0], dtype=np.float64)
        out.y = np.asarray(xyz[:, 1], dtype=np.float64)
        out.z = np.asarray(xyz[:, 2], dtype=np.float64)
        if payload.get("intensity") is not None:
            out.intensity = np.asarray(payload["intensity"], dtype=np.uint16)
        if payload.get("classification") is not None:
            out.classification = np.asarray(payload["classification"], dtype=np.uint8)
        rgb = payload.get("rgb")
        if rgb is not None:
            rgb = np.asarray(rgb, dtype=np.uint8)
            out.red = rgb[:, 0].astype(np.uint16) * 256
            out.green = rgb[:, 1].astype(np.uint16) * 256
            out.blue = rgb[:, 2].astype(np.uint16) * 256
        try:
            out["ff3d_tree_id"] = np.asarray(inst, dtype=np.int32)
            out["ff3d_semantic"] = np.asarray(sem, dtype=np.uint8)
            out["ff3d_score"] = np.asarray(scores, dtype=np.float32)
        except Exception:
            pass
        out_dir = os.path.dirname(src) if src and os.path.exists(src) else os.getcwd()
        ws = getattr(self.manager, "workspace", None)
        if ws is not None:
            try:
                os.makedirs(ws.segmented_dir, exist_ok=True)
                out_dir = ws.segmented_dir     # <stem>.potreeedit/segmented/
            except OSError:
                pass
        out_path = os.path.join(out_dir, f"tree_{itc}_ff3d_segmented.las")
        out.write(out_path)
        return out_path

    def _serve_file(self, file_path: str, no_store: bool = False):
        """Serve a contained file with Range/206 support.

        `no_store` is set for point-cloud route data (/clouds/**): after an
        in-place octree.bin patch the viewer must refetch, never revalidate
        from a heuristic-fresh cache (the JS reload cannot cache-bust because
        it strips query strings — server-side no-store is the guarantee).
        """
        if not os.path.exists(file_path) or os.path.isdir(file_path):
            # Generic body: never echo the server's filesystem layout.
            self._send_not_found()
            return

        file_size = os.path.getsize(file_path)
        content_type, _ = mimetypes.guess_type(file_path)
        if not content_type:
            if file_path.endswith(".bin"):
                content_type = "application/octet-stream"
            elif file_path.endswith(".json"):
                content_type = "application/json"
            elif file_path.endswith(".js"):
                content_type = "application/javascript"
            elif file_path.endswith(".css"):
                content_type = "text/css"
            else:
                content_type = "application/octet-stream"

        def _cache_headers():
            if no_store or file_path.startswith(self.web_root) or file_path.endswith("metadata.json"):
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")

        # Handle empty files safely
        if file_size == 0:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", "0")
            self.send_header("Accept-Ranges", "bytes")
            _cache_headers()
            self.end_headers()
            return

        # Handle HTTP 206 Partial Content (Range requests)
        range_header = self.headers.get("Range")
        if range_header:
            match = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if match:
                start_str, end_str = match.groups()
                if not start_str and not end_str:
                    start = 0
                    end = file_size - 1
                elif not start_str:
                    suffix_len = int(end_str)
                    start = max(0, file_size - suffix_len)
                    end = file_size - 1
                else:
                    start = int(start_str)
                    end = int(end_str) if end_str else file_size - 1

                # Check for unsatisfiable or out-of-bounds byte ranges
                if start >= file_size or (end_str and end < start):
                    # Zero-length slice (byteOffset with byteSize == 0):
                    # Potree issues these; answer 206 + empty body rather
                    # than 416, which its loader treats as a hard error.
                    if end_str and int(end_str) == start - 1:
                        self.send_response(206)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Content-Range", f"bytes */{file_size}")
                        self.send_header("Content-Length", "0")
                        self.send_header("Accept-Ranges", "bytes")
                        _cache_headers()
                        self.end_headers()
                        return

                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    return

                if end >= file_size:
                    end = file_size - 1

                length = max(0, end - start + 1)

                self.send_response(206)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(length))
                self.send_header("Accept-Ranges", "bytes")
                _cache_headers()
                self.end_headers()

                if length > 0:
                    with open(file_path, "rb") as f:
                        f.seek(start)
                        remaining = length
                        while remaining > 0:
                            chunk = f.read(min(remaining, 64 * 1024))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                return

        # Regular 200 OK
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(file_size))
        self.send_header("Accept-Ranges", "bytes")
        _cache_headers()
        self.end_headers()

        with open(file_path, "rb") as f:
            chunk = f.read(64 * 1024)
            while chunk:
                self.wfile.write(chunk)
                chunk = f.read(64 * 1024)


class ThreadedHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True


class HybridServer:
    def __init__(self, potree_root: str, web_root: str, manager: PointCloudManager, port: int = 8990):
        self.potree_root = os.path.abspath(potree_root)
        self.web_root = os.path.abspath(web_root)
        self.manager = manager
        self.port = port
        self.httpd: Optional[ThreadedHTTPServer] = None
        self.thread: Optional[threading.Thread] = None
        self.event_callbacks = []

    def register_pointcloud_dir(self, alias: str, dir_path: str):
        """Register a point cloud folder to be accessible via /clouds/<alias>/."""
        HybridRequestHandler.pointcloud_routes[alias] = os.path.abspath(dir_path)

    def on_event(self, callback: Callable[[str, Any], None]):
        self.event_callbacks.append(callback)

    def _dispatch_event(self, event_name: str, data: Any):
        for cb in self.event_callbacks:
            try:
                cb(event_name, data)
            except Exception as e:
                print(f"[HybridServer] Error in event callback: {e}")

    def start(self):
        HybridRequestHandler.potree_root = self.potree_root
        HybridRequestHandler.web_root = self.web_root
        HybridRequestHandler.manager = self.manager
        HybridRequestHandler.on_event_callback = self._dispatch_event

        # Find available port if 8990 is taken
        for p in range(self.port, self.port + 20):
            try:
                self.httpd = ThreadedHTTPServer(("127.0.0.1", p), HybridRequestHandler)
                self.port = p
                break
            except OSError:
                continue

        if not self.httpd:
            raise RuntimeError(f"Could not bind HTTP server on ports {self.port}-{self.port + 20}")

        # Per-session security material: an unguessable API token (injected
        # into index.html for the app's own page) and the Origin allowlist
        # matching this server's loopback origins only.
        self.auth_token = secrets.token_urlsafe(24)
        HybridRequestHandler.auth_token = self.auth_token
        HybridRequestHandler.allowed_origins = {
            f"http://127.0.0.1:{self.port}",
            f"http://localhost:{self.port}",
        }

        print(f"[HybridServer] Started server at http://127.0.0.1:{self.port}/")
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        if self.httpd:
            print("[HybridServer] Stopping server...")
            self.httpd.shutdown()
            self.httpd.server_close()

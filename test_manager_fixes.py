"""Tests for the 2026-12-04 data-correctness / concurrency fixes in
pointcloud_manager.py and crown_extractor.py (findings B1, B2, B4, B5, C1, C9, C11, D1).

Plain-script style (like test_p0_manager.py): synthetic LAS files built with
laspy, plain asserts, no Qt imports (QtWebEngine headless import order makes
test_crown_extraction.py unimportable here, so the crown mask fix is exercised
through extract_crowns_from_arrays directly).

Run:  .venv/bin/python test_manager_fixes.py
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import traceback

import laspy
import numpy as np

import pointcloud_manager as pcm
from pointcloud_manager import PointCloudManager


# --------------------------------------------------------------------------
# fixture helpers
# --------------------------------------------------------------------------
def build_las(path, x, y, z, itc=None, classification=None):
    """Write a small synthetic LAS with optional itc / classification columns."""
    n = len(x)
    hdr = laspy.LasHeader(point_format=2, version="1.4")
    if itc is not None:
        hdr.add_extra_dim(laspy.ExtraBytesParams(name="itc", type=np.int32))
    las = laspy.LasData(hdr)
    las.x = np.asarray(x, dtype=np.float64)
    las.y = np.asarray(y, dtype=np.float64)
    las.z = np.asarray(z, dtype=np.float64)
    if itc is not None:
        las.itc = np.asarray(itc, dtype=np.int32)
    if classification is not None:
        las.classification = np.asarray(classification, dtype=np.uint8)
    las.write(path)
    return path


def grid_points(cx, cy, k=10, step=0.2, z=5.0):
    gx, gy = np.meshgrid(np.arange(k) * step, np.arange(k) * step)
    return gx.ravel() + cx, gy.ravel() + cy, np.full(k * k, z, dtype=np.float64)


# --------------------------------------------------------------------------
# B1 — commit reports non-compilable edits instead of silently dropping them
# --------------------------------------------------------------------------
def test_b1_skipped_edits_reported_and_kept_staged():
    d = tempfile.mkdtemp(prefix="mf_b1_")
    src = build_las(os.path.join(d, "src.las"),
                    np.linspace(0, 100, 2000), np.linspace(0, 100, 2000),
                    np.linspace(0, 30, 2000))
    out = os.path.join(d, "out.laz")
    m = PointCloudManager()
    m.add_staged_edit({"id": "ok_poly", "type": "polygon", "action": "assign_itc",
                       "value": 5, "coords": [[0, 0], [50, 0], [50, 50], [0, 50]]})
    m.add_staged_edit({"id": "bad_poly2", "type": "polygon", "action": "assign_itc",
                       "value": 6, "coords": [[0, 0], [10, 0]]})          # <3 coords
    m.add_staged_edit({"id": "bad_box", "type": "box", "action": "delete",
                       "min": [0, 0, 0]})                                   # no max
    m.add_staged_edit({"id": "bad_ff3d", "type": "ff3d_split", "target_itc": 1,
                       "segmented_las": os.path.join(d, "missing.las")})    # file absent
    m.add_staged_edit({"id": "bad_type", "type": "sphere",
                       "action": "assign_itc", "value": 9})                 # unknown

    # The manager logs via `logging` now (applog); capture log records
    # instead of stdout so the assertion is runner-independent.
    import logging as _logging

    class _Collect(_logging.Handler):
        def __init__(self):
            super().__init__()
            self.messages = []

        def emit(self, record):
            self.messages.append(record.getMessage())

    _collector = _Collect()
    _mgr_logger = _logging.getLogger("potreeeditor.pointcloud_manager")
    _mgr_logger.addHandler(_collector)
    try:
        res = m.commit_staged_edits(src, out, chunk_size=500)
    finally:
        _mgr_logger.removeHandler(_collector)

    assert res["success"] is True
    assert res["edits_count"] == 5, res["edits_count"]
    skipped = res["skipped_edits"]
    assert {s["edit_id"] for s in skipped} == {"bad_poly2", "bad_box", "bad_ff3d", "bad_type"}, skipped
    assert all(s.get("reason") for s in skipped), skipped
    assert len(res["committed_edits"]) == 1 and res["committed_edits"][0]["id"] == "ok_poly"

    # skipped edits stay staged; only the committed one is removed
    remaining = {e["id"] for e in m.get_staged_edits()}
    assert remaining == {"bad_poly2", "bad_box", "bad_ff3d", "bad_type"}, remaining

    # log message mentions the skipped count
    log = "\n".join(_collector.messages).lower()
    assert "skipped" in log and "4" in log, log[-400:]

    # the compilable edit really landed in the output
    back = laspy.read(out)
    assert np.any(np.asarray(back.itc) == 5)

    # second commit: nothing compilable left -> everything skipped again,
    # registry untouched, output still produced (backward-compatible keys)
    res2 = m.commit_staged_edits(src, os.path.join(d, "out2.laz"))
    assert len(res2["committed_edits"]) == 0
    assert len(res2["skipped_edits"]) == 4
    assert len(m.get_staged_edits()) == 4
    print("  B1 skipped-edit reporting: OK")


# --------------------------------------------------------------------------
# B2 — get_trunk_points synchronized + key-based chunk lookup
# --------------------------------------------------------------------------
def test_b2_trunk_points_key_based_lookup():
    d = tempfile.mkdtemp(prefix="mf_b2_")
    src = os.path.join(d, "trunk.las")
    n = 300
    # points 0..149  -> tree 6, class 5 (no wood label)
    # points 150..299 -> tree 5, class 4 (wood)
    x = np.arange(n) * 0.5
    y = (np.arange(n) % 15) * 0.5
    z = np.arange(n) * 0.1
    itc = [6] * 150 + [5] * 150
    cls = [5] * 150 + [4] * 150
    build_las(src, x, y, z, itc=itc, classification=cls)

    # Sidecar with the chunk list deliberately NOT ordered by chunk_idx:
    # a positional lookup (_chunk_index[i]) would read the wrong offsets.
    chunks = [
        {"chunk_idx": 1, "point_offset": 150, "count": 150,
         "min_x": float(x[150:].min()), "max_x": float(x[150:].max()),
         "min_y": float(y[150:].min()), "max_y": float(y[150:].max()),
         "min_itc": 5, "max_itc": 5},
        {"chunk_idx": 0, "point_offset": 0, "count": 150,
         "min_x": float(x[:150].min()), "max_x": float(x[:150].max()),
         "min_y": float(y[:150].min()), "max_y": float(y[:150].max()),
         "min_itc": 6, "max_itc": 6},
    ]
    with open(src + ".chunk_idx.json", "w") as f:
        json.dump(chunks, f)
    with open(src + ".tree_idx.json", "w") as f:
        json.dump({"5": [1], "6": [0]}, f)

    m = PointCloudManager()
    m.load_las_header(src)  # both sidecars present -> no background scan
    assert m.las_data is None

    gt = laspy.read(src)
    gt_mask = (np.asarray(gt.itc) == 5) & (np.asarray(gt.classification) == 4)
    truth = np.column_stack([np.asarray(gt.x)[gt_mask], np.asarray(gt.y)[gt_mask],
                             np.asarray(gt.z)[gt_mask]])

    with contextlib.redirect_stdout(io.StringIO()):
        res = m.get_trunk_points(5)
    assert res is not None and res.shape == truth.shape == (150, 3), \
        None if res is None else res.shape
    assert np.allclose(res, truth), "key-based lookup returned wrong points"

    # reverse direction (chunk_idx 0) via the all-tree-points fallback
    with contextlib.redirect_stdout(io.StringIO()):
        res6 = m.get_trunk_points(6)
    assert res6 is not None and res6.shape[0] == 150

    # structural: the method is decorated with @_synchronized
    assert getattr(pcm.PointCloudManager.get_trunk_points, "__wrapped__", None) is not None, \
        "get_trunk_points must be @_synchronized"
    print("  B2 trunk key-based lookup + lock: OK")


# --------------------------------------------------------------------------
# B4a — count: 0 results are never cached
# --------------------------------------------------------------------------
def test_b4a_zero_counts_not_cached():
    d = tempfile.mkdtemp(prefix="mf_b4a_")
    src = os.path.join(d, "trees.las")
    n = 200
    itc = [0] * n
    for i in range(50):
        itc[i] = 7
    build_las(src, np.arange(n) * 0.3, (np.arange(n) % 14) * 0.3,
              np.arange(n) * 0.05, itc=itc)

    # streaming (no indexes at all)
    m = PointCloudManager()
    m.las_path = src
    m._fallback_chunk_size = 20
    r1 = m.get_tree_points(999)
    assert r1["count"] == 0, r1
    assert len(m._tree_cache) == 0, "count:0 result was cached"
    r2 = m.get_tree_points(999)
    assert r2["count"] == 0
    assert len(m._tree_cache) == 0, "count:0 result was cached on second call"

    # in-memory mode
    m2 = PointCloudManager()
    with contextlib.redirect_stdout(io.StringIO()):
        m2.load_las(src)
    r3 = m2.get_tree_points(999)
    assert r3["count"] == 0
    assert len(m2._tree_cache) == 0, "in-memory count:0 result was cached"

    # a real tree still caches normally (non-zero answers remain cached)
    r4 = m2.get_tree_points(7)
    assert r4["count"] == 50 and 7 in m2._tree_cache
    print("  B4a count:0 not cached: OK")


# --------------------------------------------------------------------------
# B4b — cached answers invalidated when the background tree index completes
# --------------------------------------------------------------------------
def test_b4b_cache_invalidated_on_index_completion():
    d = tempfile.mkdtemp(prefix="mf_b4b_")
    src = os.path.join(d, "trees.las")
    n = 100
    itc = [1] * 40 + [2] * 60
    build_las(src, np.arange(n) * 0.3, (np.arange(n) % 10) * 0.3,
              np.arange(n) * 0.05, itc=itc)

    m = PointCloudManager()
    m.las_path = src
    m._chunk_index = [
        {"chunk_idx": 0, "point_offset": 0, "count": 50,
         "min_x": 0.0, "max_x": 15.0, "min_y": 0.0, "max_y": 3.0,
         "min_itc": 1, "max_itc": 2},
        {"chunk_idx": 1, "point_offset": 50, "count": 50,
         "min_x": 15.0, "max_x": 30.0, "min_y": 0.0, "max_y": 3.0,
         "min_itc": 1, "max_itc": 2},
    ]
    # pre-index answers that must not survive index completion
    m._tree_cache[3] = {"count": 0, "stale": True}
    m._tree_cache[(7, 0.0, "trees_only", 0.0, False)] = {"count": 0, "stale": True}
    m._tree_cache["all_points_2000000"] = {"stale": True}

    with contextlib.redirect_stdout(io.StringIO()):
        m._scan_tree_ids_into_index(src)

    assert m._tree_index is not None
    assert set(m._tree_index.keys()) == {1, 2}, m._tree_index
    assert len(m._tree_cache) == 0, "tree cache not invalidated on index completion"
    print("  B4b cache invalidated on index completion: OK")


# --------------------------------------------------------------------------
# B4c — streaming fallback truncation is surfaced, not silent
# --------------------------------------------------------------------------
def test_b4c_streaming_truncation_surfaced():
    d = tempfile.mkdtemp(prefix="mf_b4c_")

    # File whose tree-7 points are NOT clustered: chunk 0 has them, then two
    # empty chunks, then more of them -> the 2-empty-chunk heuristic stops
    # early and must report truncated=True with a partial count.
    src = os.path.join(d, "interleaved.las")
    n = 83
    itc = [0] * n
    for i in range(5):
        itc[i] = 7
    for i in range(60, 63):
        itc[i] = 7
    build_las(src, np.arange(n) * 0.3, (np.arange(n) % 9) * 0.3,
              np.arange(n) * 0.05, itc=itc)

    m = PointCloudManager()
    m.las_path = src
    m._fallback_chunk_size = 20
    res = m.get_tree_points(7)
    assert res.get("truncated") is True, res.get("truncated")
    assert res["count"] == 5, f"expected partial count 5, got {res['count']}"
    assert len(m._tree_cache) == 0, "truncated result must not be cached"

    # Control: tree present in every chunk -> full scan, not truncated.
    src2 = os.path.join(d, "clustered.las")
    itc2 = [0] * n
    for i in range(0, n, 7):
        itc2[i] = 7
    build_las(src2, np.arange(n) * 0.3, (np.arange(n) % 9) * 0.3,
              np.arange(n) * 0.05, itc=itc2)
    m2 = PointCloudManager()
    m2.las_path = src2
    m2._fallback_chunk_size = 20
    res2 = m2.get_tree_points(7)
    assert res2.get("truncated") is False, res2.get("truncated")
    assert res2["count"] == len(range(0, n, 7)), res2["count"]
    print("  B4c truncation surfaced: OK")


# --------------------------------------------------------------------------
# B5 — crown extraction keeps tree ID 0 (FF3D ids are 0-based, >=0 assigned)
# --------------------------------------------------------------------------
def test_b5_crown_tree_zero_extracted():
    from crown_extractor import extract_crowns_from_arrays

    x0, y0, z0 = grid_points(0.0, 0.0)          # tree 0
    x1, y1, z1 = grid_points(50.0, 50.0)        # tree 1
    x = np.concatenate([x0, x1, np.array([10.0, 20.0, 30.0])])
    y = np.concatenate([y0, y1, np.array([10.0, 20.0, 30.0])])
    z = np.concatenate([z0, z1, np.array([1.0, 2.0, 3.0])])
    # 0 and 1 are assigned FF3D instances; -1 is unassigned (potree/FF3D
    # convention: negative = no instance).
    tids = np.concatenate([np.zeros(100, dtype=np.int64),
                           np.ones(100, dtype=np.int64),
                           np.full(3, -1, dtype=np.int64)])

    res = extract_crowns_from_arrays(
        x, y, z, tids, semantic=None,
        semantic_mode="all", method="convex", min_points=10, simplify_tol=0.0,
        grid_res=0.1,
    )
    ids = {c["tree_id"] for c in res["crowns"]}
    assert ids == {0, 1}, f"tree 0 dropped or unassigned leaked: {ids}"
    c0 = next(c for c in res["crowns"] if c["tree_id"] == 0)
    assert c0["point_count"] == 100
    assert c0["area_m2"] > 0.0
    print("  B5 crown tree-id 0 extracted: OK")


# --------------------------------------------------------------------------
# C1 — commit no longer holds the global lock during the streaming pass
# --------------------------------------------------------------------------
def test_c1_commit_lock_not_held_during_pass():
    # structural: the method must not carry the @_synchronized wrapper
    assert getattr(pcm.PointCloudManager.commit_staged_edits, "__wrapped__", None) is None, \
        "commit_staged_edits must not be @_synchronized anymore"

    d = tempfile.mkdtemp(prefix="mf_c1_")
    src = build_las(os.path.join(d, "src.las"),
                    np.random.default_rng(7).uniform(0, 100, 5000),
                    np.random.default_rng(8).uniform(0, 100, 5000),
                    np.random.default_rng(9).uniform(0, 30, 5000))
    out = os.path.join(d, "out.laz")
    m = PointCloudManager()
    m.add_staged_edit({"type": "polygon", "action": "assign_itc", "value": 1,
                       "coords": [[0, 0], [100, 0], [100, 100], [0, 100]]})

    gate_entered = threading.Event()
    release = threading.Event()
    results = {}

    def gating_cb(processed, total, msg):
        gate_entered.set()
        release.wait(15)  # bounded so a broken build fails instead of hanging

    def run_commit():
        try:
            results["res"] = m.commit_staged_edits(src, out,
                                                   progress_cb=gating_cb,
                                                   chunk_size=1000)
        except BaseException as e:  # noqa: BLE001 - reported below
            results["err"] = e

    t = threading.Thread(target=run_commit, daemon=True)
    t.start()
    assert gate_entered.wait(15), "commit never reached the streaming pass"

    # A synchronized call must complete while the pass is in flight. If the
    # global lock were still held, this would block (test fails, not hangs).
    done = threading.Event()

    def ext_call():
        try:
            results["ext"] = m.get_staged_edits()
        finally:
            done.set()

    t2 = threading.Thread(target=ext_call, daemon=True)
    t2.start()
    assert done.wait(5), "global lock held during commit pass — C1 regression"
    assert len(results["ext"]) == 1

    # A second concurrent commit is rejected via the commit flag.
    try:
        m.commit_staged_edits(src, os.path.join(d, "out2.laz"))
        raise AssertionError("expected RuntimeError for concurrent commit")
    except RuntimeError:
        pass

    release.set()
    t.join(30)
    assert not t.is_alive(), "commit thread stuck after release"
    assert "res" in results, f"commit failed: {results.get('err')}"
    assert results["res"]["success"] is True
    assert m._commit_in_progress is False
    assert m.get_staged_edits() == []

    # lock is free again: a fresh manager-level synchronized call works
    assert m.get_indexing_status()["is_indexing"] is False
    print("  C1 commit lock scoping: OK")


# --------------------------------------------------------------------------
# D1 — bounded LRU _tree_cache + full-read point-count guard
# --------------------------------------------------------------------------
def test_d1_lru_cache_bounded():
    m = PointCloudManager()
    assert m._tree_cache_maxsize == 32
    for i in range(40):
        m._tree_cache_put(i, {"i": i})
    assert len(m._tree_cache) == 32, len(m._tree_cache)
    assert 0 not in m._tree_cache and 7 not in m._tree_cache  # oldest evicted
    assert 8 in m._tree_cache and 39 in m._tree_cache

    # LRU order: touching key 8 protects it; 9 becomes the next victim
    hit, _ = m._tree_cache_get(8)
    assert hit
    m._tree_cache_put(100, {"i": 100})
    assert len(m._tree_cache) == 32
    assert 9 not in m._tree_cache, "eviction did not follow LRU order"
    assert 8 in m._tree_cache and 100 in m._tree_cache

    hit, val = m._tree_cache_get(100)
    assert hit and val["i"] == 100
    miss, _ = m._tree_cache_get(12345)
    assert not miss
    print("  D1 LRU cache bounded: OK")


def test_d1_full_read_guard():
    d = tempfile.mkdtemp(prefix="mf_d1_")
    src = build_las(os.path.join(d, "big.las"),
                    np.arange(300) * 0.5, np.arange(300) * 0.25,
                    np.arange(300) * 0.1, itc=[1] * 300)

    # over the limit -> clear error, nothing loaded (header_info path)
    m = PointCloudManager()
    m.max_full_read_points = 100
    m.las_path = src
    m.header_info = {"total_points": 300}
    try:
        m.get_all_points()
        raise AssertionError("expected ValueError from full-read guard")
    except ValueError as e:
        assert "max_full_read_points" in str(e), str(e)
    assert m.las_data is None, "cloud was loaded despite the guard"

    # over the limit without header_info -> probes the file header
    m2 = PointCloudManager()
    m2.max_full_read_points = 100
    m2.las_path = src
    try:
        m2.get_all_points()
        raise AssertionError("expected ValueError from full-read guard (probe path)")
    except ValueError:
        pass
    assert m2.las_data is None

    # under the limit -> loads and caches normally
    m3 = PointCloudManager()
    m3.max_full_read_points = 1000
    m3.las_path = src
    with contextlib.redirect_stdout(io.StringIO()):
        res = m3.get_all_points()
    assert res is not None and res["count"] > 0
    assert "all_points_2000000" in m3._tree_cache

    assert PointCloudManager().max_full_read_points == 60_000_000
    print("  D1 full-read guard: OK")


# --------------------------------------------------------------------------
# C9 — prefetch_tree in-flight cap
# --------------------------------------------------------------------------
def test_c9_prefetch_cap():
    m = PointCloudManager()
    call_lock = threading.Lock()
    state = {"concurrent": 0, "max_concurrent": 0, "total_calls": 0}
    release = threading.Event()

    def fake_get_tree_points(itc, x=None, y=None, **kw):
        with call_lock:
            state["concurrent"] += 1
            state["total_calls"] += 1
            state["max_concurrent"] = max(state["max_concurrent"], state["concurrent"])
        release.wait(10)
        with call_lock:
            state["concurrent"] -= 1
        return None

    m.get_tree_points = fake_get_tree_points  # instance-level stub

    # cached trees are skipped (membership check under the lock)
    m._tree_cache[11] = {"count": 5}
    m.prefetch_tree(11)
    assert 11 not in m._prefetch_inflight
    # non-positive ids skipped
    m.prefetch_tree(0)
    m.prefetch_tree(-3)

    for i in range(1, 11):  # 10 picks, cap is 4
        m.prefetch_tree(i)

    # the cap is applied synchronously inside prefetch_tree
    assert len(m._prefetch_inflight) == 4, len(m._prefetch_inflight)
    assert m._prefetch_max_inflight == 4

    # wait for the spawned workers to actually start, then give any
    # over-cap thread a generous chance to show up before asserting
    t0 = time.time()
    while state["total_calls"] < 4 and time.time() - t0 < 5:
        time.sleep(0.02)
    time.sleep(0.4)
    assert state["total_calls"] == 4, f"prefetch cap breached: {state['total_calls']} workers"
    assert state["max_concurrent"] <= 4

    # duplicates of an in-flight tree are not re-spawned
    m.prefetch_tree(1)
    assert len(m._prefetch_inflight) == 4

    # release -> slots freed -> a second batch runs
    release.set()
    t0 = time.time()
    while m._prefetch_inflight and time.time() - t0 < 5:
        time.sleep(0.02)
    assert not m._prefetch_inflight, "prefetch slots not released"

    release.clear()
    for i in range(20, 24):
        m.prefetch_tree(i)
    t0 = time.time()
    while state["total_calls"] < 8 and time.time() - t0 < 5:
        time.sleep(0.02)
    assert state["total_calls"] == 8, state["total_calls"]
    release.set()
    time.sleep(0.2)
    print("  C9 prefetch cap: OK")


# --------------------------------------------------------------------------
# C11 — get_max_itc uses the in-memory index under the lock
# --------------------------------------------------------------------------
def test_c11_get_max_itc_in_memory_first():
    assert getattr(pcm.PointCloudManager.get_max_itc, "__wrapped__", None) is not None, \
        "get_max_itc must be @_synchronized"

    d = tempfile.mkdtemp(prefix="mf_c11_")
    src = build_las(os.path.join(d, "m.las"), [0.0, 1.0], [0.0, 1.0], [0.0, 1.0])

    m = PointCloudManager()
    # nonexistent master: any disk read would fall through to the sentinel,
    # so an in-memory answer proves the index path was used.
    m.las_path = os.path.join(d, "missing.las")
    m._tree_index = {3: [0], 7: [1], 12: [2]}
    assert m.get_max_itc() == 12
    m._tree_index = None
    m._chunk_index = [{"max_itc": 5}, {"max_itc": 42}]
    assert m.get_max_itc() == 42
    m._chunk_index = None

    # disk fallback: sidecar JSON, in-memory indexes absent
    m.las_path = src
    with open(src + ".chunk_idx.json", "w") as f:
        json.dump([{"max_itc": 31}, {"max_itc": 8}], f)
    assert m.get_max_itc() == 31
    os.remove(src + ".chunk_idx.json")
    with open(src + ".tree_idx.json", "w") as f:
        json.dump({"4": [0], "9": [0]}, f)
    assert m.get_max_itc() == 9
    os.remove(src + ".tree_idx.json")

    # nothing anywhere -> legacy sentinel, no crash
    assert m.get_max_itc() == 10000
    print("  C11 get_max_itc in-memory first: OK")


# --------------------------------------------------------------------------
def main():
    tests = [
        test_b1_skipped_edits_reported_and_kept_staged,
        test_b2_trunk_points_key_based_lookup,
        test_b4a_zero_counts_not_cached,
        test_b4b_cache_invalidated_on_index_completion,
        test_b4c_streaming_truncation_surfaced,
        test_b5_crown_tree_zero_extracted,
        test_c1_commit_lock_not_held_during_pass,
        test_d1_lru_cache_bounded,
        test_d1_full_read_guard,
        test_c9_prefetch_cap,
        test_c11_get_max_itc_in_memory_first,
    ]
    failed = 0
    for fn in tests:
        name = fn.__name__
        try:
            fn()
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
            traceback.print_exc()
    if failed:
        print(f"{failed}/{len(tests)} test functions FAILED")
        sys.exit(1)
    print(f"ALL {len(tests)} TEST FUNCTIONS PASSED")


if __name__ == "__main__":
    main()
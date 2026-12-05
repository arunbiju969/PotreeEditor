"""Tests for the B6/B7 writer fixes (ANALYSIS-2026-12-04).

Covers:
  (a) copc_writer.assign_levels — sort-based, pending-only counting that survives
      a np.bincount ban and a hard RLIMIT_AS memory cap at max_level=12;
  (b) copc_writer.write_copc — end-to-end round trip, and failing asserts leave
      NO truncated output and no leftover .tmp;
  (c) potree2_patch — octree.bin.bak snapshot with original bytes, fsync after
      patching, and revert_edit using stored pre-edit values as a true inverse
      (with the segmented-LAS heuristic still working as fallback).

Plain-script style like the other test_*.py here:
    .venv/bin/python test_writers_fixes.py
Exits 0 when every check passes, 1 on the first failure.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

import copc_writer                                     # noqa: E402
import potree2_patch as p2p                           # noqa: E402

FAILURES: list[str] = []


def check(cond, msg):
    if cond:
        print(f"  [PASS] {msg}")
    else:
        FAILURES.append(msg)
        print(f"  [FAIL] {msg}")


def run(name, fn):
    print(f"\n== {name} ==")
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - test harness: report, don't crash
        FAILURES.append(f"{name}: uncaught {type(e).__name__}: {e}")
        print(f"  [FAIL] {name} raised {type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# (a) assign_levels
# ---------------------------------------------------------------------------
def reference_assign_levels(xyz, center, halfsize, chunk_size, max_level):
    """The pre-fix algorithm verbatim (bincount over the full index space)."""
    n = len(xyz)
    side = 2.0 * halfsize
    levels = np.full(n, max_level, dtype=np.int32)
    pending = np.ones(n, dtype=bool)
    for lvl in range(0, max_level + 1):
        cell = side / (1 << lvl)
        idx = copc_writer._cell_indices(xyz, center - halfsize, cell, lvl)
        flat = (idx[:, 0] * (1 << lvl) + idx[:, 1]) * (1 << lvl) + idx[:, 2]
        counts = np.bincount(flat)
        fits = counts[flat] <= chunk_size
        take = pending & fits
        levels[take] = lvl
        pending &= ~fits
        if not pending.any():
            break
    return levels


def test_assign_levels_without_bincount():
    """assign_levels must work with np.bincount monkeypatched to raise (B6)."""
    rng = np.random.default_rng(11)
    xyz = rng.uniform(-5, 5, size=(400, 3))
    center = np.zeros(3)
    half = 6.0

    def boom(*a, **k):
        raise AssertionError("np.bincount must not be used by assign_levels")

    real = np.bincount
    np.bincount = boom
    try:
        levels = copc_writer.assign_levels(xyz, center, half, 10, 6)
    finally:
        np.bincount = real
    check(len(levels) == 400, "assign_levels returned one level per point")
    check(levels.min() >= 0 and levels.max() <= 6, "levels within [0, max_level]")
    check(levels.max() < 6, "some points settled above level 0 (tree actually subdivided)")


def test_assign_levels_matches_reference():
    """New pending-only sort-based counting must equal the old algorithm's output."""
    rng = np.random.default_rng(5)
    for chunk, max_lvl, n in ((10, 6, 300), (3, 6, 500), (1000, 4, 200), (1, 5, 120)):
        xyz = rng.uniform(-5, 5, size=(n, 3))
        got = copc_writer.assign_levels(xyz, np.zeros(3), 6.0, chunk, max_lvl)
        want = reference_assign_levels(xyz, np.zeros(3), 6.0, chunk, max_lvl)
        check(np.array_equal(got, want),
              f"assign_levels == reference (chunk={chunk}, max_level={max_lvl}, n={n})")


def test_assign_levels_under_memory_cap():
    """Deep max_level with un-fittable cells must complete under RLIMIT_AS (B6).

    5000 points on 10 unique positions with chunk_size=1 never fit any cell, so
    the loop runs to max_level=12 — exactly the shape that made the old
    np.bincount over the (2**12)**3 index space (~550 GB of counters) OOM.
    The old algorithm is run in the same capped process and is EXPECTED to
    MemoryError, proving the test has teeth.
    """
    script = r'''
import resource, sys
cap = 1536 * 1024 * 1024                      # 1.5 GB address space
resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
sys.path.insert(0, sys.argv[1])
import numpy as np
import copc_writer

rng = np.random.default_rng(7)
base = rng.uniform(-1.0, 1.0, size=(10, 3))
xyz = np.repeat(base, 500, axis=0)            # 5000 points, 10 unique positions

# the pre-fix algorithm, expected to die under the cap at max_level=12
old_died = False
try:
    n = len(xyz)
    levels = np.full(n, 12, dtype=np.int32)
    pending = np.ones(n, dtype=bool)
    for lvl in range(0, 13):
        cell = 3.0 / (1 << lvl)
        idx = copc_writer._cell_indices(xyz, -np.ones(3) * 1.5, cell, lvl)
        flat = (idx[:, 0] * (1 << lvl) + idx[:, 1]) * (1 << lvl) + idx[:, 2]
        counts = np.bincount(flat)            # ~550 GB of int64 at lvl 12
        fits = counts[flat] <= 1
        levels[pending & fits] = lvl
        pending &= ~fits
        if not pending.any():
            break
except MemoryError:
    old_died = True
print("OLD_DIED" if old_died else "OLD_SURVIVED")

levels = copc_writer.assign_levels(xyz, np.zeros(3), 1.5, 1, 12)
assert len(levels) == len(xyz)
assert levels.max() == 12, f"expected duplicated points at max_level, got {levels.max()}"
print("SUBPROC_OK")
'''
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write(script)
        script_path = fh.name
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    try:
        proc = subprocess.run([sys.executable, script_path, str(REPO)],
                              capture_output=True, text=True, env=env, timeout=300)
    finally:
        os.unlink(script_path)
    check(proc.returncode == 0,
          f"assign_levels completes under 1.5 GB RLIMIT_AS (rc={proc.returncode})")
    check("OLD_DIED" in proc.stdout,
          "pre-fix bincount algorithm MemoryErrors in the same capped process "
          "(test has teeth)")
    check("SUBPROC_OK" in proc.stdout and "MemoryError" not in proc.stderr,
          "new assign_levels produced levels with no MemoryError")


# ---------------------------------------------------------------------------
# (b) write_copc
# ---------------------------------------------------------------------------
def make_las(path, n=2000, seed=3, compress=False):
    import laspy
    rng = np.random.default_rng(seed)
    header = laspy.LasHeader(point_format=2, version="1.4")
    header.add_extra_dim(laspy.ExtraBytesParams(name="itc", type=np.int32))
    header.scales = [0.001, 0.001, 0.001]
    header.offsets = [0.0, 0.0, 0.0]
    las = laspy.LasData(header)
    las.x = rng.uniform(0, 5, n)
    las.y = rng.uniform(0, 5, n)
    las.z = rng.uniform(0, 5, n)
    las.itc = rng.integers(0, 5, n).astype(np.int32)
    las.write(path, do_compress=compress)
    return las


def test_write_copc_roundtrip():
    import laspy
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for suffix, compress in ((".las", False), (".laz", True)):
            tag = "compressed LAZ source" if compress else "uncompressed LAS source"
            src = td / f"cloud{suffix}"
            out = td / f"cloud{suffix}.copc.laz"
            make_las(src, compress=compress)

            stats = copc_writer.write_copc(src, out)
            check(out.exists(), f"[{tag}] write_copc produced the output file")
            check(stats["points"] == 2000, f"[{tag}] stats report every source point")
            check(not list(td.glob("*.tmp")), f"[{tag}] no .tmp scratch files left behind")

            with laspy.open(src) as fsrc:
                s = fsrc.read()
            xyz_src = np.column_stack([s.x, s.y, s.z])
            with laspy.open(out) as f:
                back = f.read()
                first_vlr = f.header.vlrs[0]
            check(len(back.points) == 2000,
                  f"[{tag}] COPC reads back with the same point count")
            xyz1 = np.column_stack([back.x, back.y, back.z])
            check(np.allclose(xyz1, xyz_src, atol=1e-6),
                  f"[{tag}] round-tripped coordinates match source")
            check(first_vlr.user_id == "copc",
                  f"[{tag}] first VLR is the copc info VLR (laspy accepts file)")


def test_write_copc_failure_leaves_no_output():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "cloud.las"
        make_las(src, n=800)

        # failure inside the write phase (after the temp file exists)
        out = td / "fail.copc.laz"
        real_chunk_table = copc_writer._read_chunk_table
        real_pack = copc_writer.pack_entries

        def boom(*a, **k):
            raise RuntimeError("simulated write-phase failure")

        for name, target in (("_read_chunk_table", boom), ("pack_entries", boom)):
            out_name = f"fail_{name}.copc.laz"
            out = td / out_name
            setattr(copc_writer, name, boom)
            try:
                try:
                    copc_writer.write_copc(src, out)
                    raised = False
                except RuntimeError:
                    raised = True
                check(raised, f"{name} failure propagates")
                check(not out.exists(), f"no truncated output for {name} failure")
                check(not (td / (out_name + ".tmp")).exists(),
                      f"no leftover {out_name}.tmp for {name} failure")
            finally:
                setattr(copc_writer, name,
                        real_chunk_table if name == "_read_chunk_table" else real_pack)
        check(not list(td.glob("*.tmp")), "no .tmp scratch files after failures")

        # failure before the file is even opened: empty source
        empty = td / "empty.las"
        import laspy
        header = laspy.LasHeader(point_format=2, version="1.4")
        laspy.LasData(header).write(empty)
        out3 = td / "empty.copc.laz"
        try:
            copc_writer.write_copc(empty, out3)
            raised = False
        except ValueError:
            raised = True
        check(raised, "empty source raises ValueError")
        check(not out3.exists(), "no output file for empty-source failure")


# ---------------------------------------------------------------------------
# (c) potree2_patch
# ---------------------------------------------------------------------------
def make_cloud(dirpath, n=64):
    """Minimal but valid Potree 2.0 cloud: metadata.json + hierarchy.bin + octree.bin."""
    dirpath = Path(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)
    attrs = [
        {"name": "position", "type": "int32", "size": 12, "numElements": 3, "elementSize": 4},
        {"name": "itc", "type": "int32", "size": 4, "numElements": 1, "elementSize": 4},
        {"name": "classification", "type": "uint8", "size": 1, "numElements": 1,
         "elementSize": 1, "histogram": [0] * 8},
    ]
    meta = {"version": "2.0", "encoding": "DEFAULT", "points": n,
            "scale": [0.001, 0.001, 0.001], "offset": [0.0, 0.0, 0.0],
            "attributes": attrs}
    (dirpath / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    dt = p2p.record_dtype(attrs)
    stride = dt.itemsize
    recs = np.zeros(n, dtype=dt)
    recs["x"] = np.arange(n) % 8
    recs["y"] = (np.arange(n) // 8) % 8
    recs["z"] = 0
    recs["itc"] = 0
    recs["classification"] = 1
    recs.tofile(dirpath / "octree.bin")

    node = p2p.NODE.pack(0, 0, n, 0, n * stride)   # single root covering all records
    (dirpath / "hierarchy.bin").write_bytes(node)
    return dirpath, stride


def test_potree2_backup_and_fsync():
    fsync_calls = []
    real_fsync = os.fsync

    def counting_fsync(fd):
        fsync_calls.append(fd)
        return real_fsync(fd)

    with tempfile.TemporaryDirectory() as td:
        cdir, stride = make_cloud(Path(td) / "cloud", n=64)
        octree = cdir / "octree.bin"
        bak = cdir / "octree.bin.bak"
        orig_bytes = octree.read_bytes()

        os.fsync = counting_fsync
        try:
            cloud = p2p.Potree2Cloud(cdir)
            stats = cloud.patch("itc", 5)
            check(stats["changed"] == 64, "patch changed all 64 records")
            check(bak.exists(), "octree.bin.bak created by patch()")
            check(bak.read_bytes() == orig_bytes, ".bak holds the ORIGINAL pre-patch bytes")
            check(len(fsync_calls) >= 1, f"os.fsync called after patch ({len(fsync_calls)}x)")
            check(not list(cdir.glob("*.staging*")), "no leftover .staging files")

            mm = cloud.records("r")
            check(bool(np.all(mm["itc"] == 5)), "itc written into octree.bin")
            del mm

            # second patch must NOT clobber the backup with already-patched bytes
            fsync_calls.clear()
            cloud2 = p2p.Potree2Cloud(cdir)
            cloud2.patch("itc", 9)
            check(bak.read_bytes() == orig_bytes,
                  "second patch keeps the first (true-original) backup")
            check(len(fsync_calls) >= 1, "os.fsync called after second patch")

            # dry run must not write or back up
            cloud3 = p2p.Potree2Cloud(cdir)
            cloud3.patch("itc", 1, dry_run=True)
            check(bak.read_bytes() == orig_bytes, "dry_run leaves octree.bin and .bak alone")
        finally:
            os.fsync = real_fsync


def test_potree2_revert_uses_stored_prev():
    fsync_calls = []
    real_fsync = os.fsync

    def counting_fsync(fd):
        fsync_calls.append(fd)
        return real_fsync(fd)

    with tempfile.TemporaryDirectory() as td:
        cdir, _ = make_cloud(Path(td) / "cloud", n=64)
        orig_bytes = (cdir / "octree.bin").read_bytes()
        records = list(range(64))

        # an edit recorded with pre-edit values (as patch_edits now stores them)
        edit = {
            "type": "ff3d_split", "target_itc": 3,
            "prev_itc": {"records": records, "values": [0] * 64},
            "prev_classification": {"records": records, "values": [1] * 64},
        }
        os.fsync = counting_fsync
        try:
            cloud = p2p.Potree2Cloud(cdir)
            cloud.patch("itc", 5)                      # dirty the attribute first
            cloud2 = p2p.Potree2Cloud(cdir)
            res = cloud2.revert_edit(edit)
            check(res.get("success") is True, "revert_edit with stored prev values succeeds")
            check(res.get("inverse") == "stored-pre-edit-values",
                  "revert reports the stored-pre-edit-values inverse path")
            check(res.get("reverted_points") == 64, "all 64 records reverted")
            mm = cloud2.records("r")
            check(bool(np.all(mm["itc"] == 0)), "itc restored to stored prev value (0)")
            check(bool(np.all(mm["classification"] == 1)), "classification restored to prev (1)")
            del mm
            check((cdir / "octree.bin.bak").read_bytes() == orig_bytes,
                  "revert did not clobber the true-original backup")
            check(len(fsync_calls) >= 1, "os.fsync called after revert")
            meta = json.loads((cdir / "metadata.json").read_text())
            itc_attr = [a for a in meta["attributes"] if a["name"] == "itc"][0]
            check(itc_attr.get("min") == [0] and itc_attr.get("max") == [0],
                  "metadata statistics refreshed after revert")
        finally:
            os.fsync = real_fsync


def test_potree2_patch_edits_snapshots_prev():
    fsync_calls = []
    real_fsync = os.fsync

    def counting_fsync(fd):
        fsync_calls.append(fd)
        return real_fsync(fd)

    with tempfile.TemporaryDirectory() as td:
        cdir, _ = make_cloud(Path(td) / "cloud", n=64)
        orig_bytes = (cdir / "octree.bin").read_bytes()
        edit = {"type": "box", "action": "assign_itc", "value": 7,
                "min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]}
        os.fsync = counting_fsync
        try:
            cloud = p2p.Potree2Cloud(cdir)
            res = cloud.patch_edits([edit])
            check(res.get("success") is True and res.get("changed_points") == 64,
                  "box patch_edits changed all 64 records")
            check("prev_itc" in edit, "patch_edits stored prev_itc on the edit dict")
            check(edit.get("prev_itc", {}).get("values") == [0] * 64,
                  "prev_itc holds the pre-edit values")
            check(sorted(edit.get("prev_itc", {}).get("records", [])) == list(range(64)),
                  "prev_itc records cover the matched point range")
            check("prev_classification" in edit, "patch_edits stored prev_classification")
            mm = cloud.records("r")
            check(bool(np.all(mm["itc"] == 7)), "itc patched to 7")
            del mm
            check((cdir / "octree.bin.bak").read_bytes() == orig_bytes,
                  "patch_edits backed up the original bytes")
            check(len(fsync_calls) >= 1, "os.fsync called after patch_edits")
        finally:
            os.fsync = real_fsync


def test_potree2_revert_heuristic_fallback():
    """Without stored prev values the old segmented-LAS heuristic still works."""
    import laspy
    from scipy.spatial import cKDTree  # noqa: F401 - availability guard

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cdir, _ = make_cloud(td / "cloud", n=64)
        cloud = p2p.Potree2Cloud(cdir)
        edit = {"type": "box", "action": "assign_itc", "value": 7,
                "min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]}
        cloud.patch_edits([edit])                    # itc -> 7, prev values stored

        # segmented LAS mirroring the cloud geometry, all points tagged as trees
        seg_path = td / "seg.las"
        header = laspy.LasHeader(point_format=2, version="1.4")
        header.add_extra_dim(laspy.ExtraBytesParams(name="ff3d_tree_id", type=np.int32))
        seg = laspy.LasData(header)
        xs = np.arange(64) % 8
        ys = (np.arange(64) // 8) % 8
        seg.x = xs * 0.001
        seg.y = ys * 0.001
        seg.z = np.zeros(64)
        seg.ff3d_tree_id = np.full(64, 4, dtype=np.int32)
        seg.write(seg_path)

        # revert WITHOUT prev keys -> heuristic fallback
        cloud2 = p2p.Potree2Cloud(cdir)
        heuristic_edit = {"type": "ff3d_split", "segmented_las": str(seg_path),
                          "target_itc": None}
        res = cloud2.revert_edit(heuristic_edit)
        check(res.get("success") is True, "heuristic revert succeeds without prev values")
        check(res.get("inverse") is None, "heuristic path does not claim stored inverse")
        mm = cloud2.records("r")
        check(bool(np.all(mm["itc"] == 0)), "heuristic revert restored itc to 0")
        check(bool(np.all(mm["classification"] == 1)), "heuristic revert restored classification")
        del mm


def main():
    print("=" * 66)
    print(" test_writers_fixes.py — B6/B7 writer fix verification")
    print("=" * 66)
    run("a1: assign_levels works with np.bincount banned",
        test_assign_levels_without_bincount)
    run("a2: assign_levels matches the pre-fix reference algorithm",
        test_assign_levels_matches_reference)
    run("a3: assign_levels survives 1.5 GB RLIMIT_AS at max_level=12 (subprocess)",
        test_assign_levels_under_memory_cap)
    run("b1: write_copc end-to-end round trip",
        test_write_copc_roundtrip)
    run("b2: write_copc failures leave no truncated output",
        test_write_copc_failure_leaves_no_output)
    run("c1: potree2_patch backup + fsync",
        test_potree2_backup_and_fsync)
    run("c2: revert_edit uses stored prev values (true inverse)",
        test_potree2_revert_uses_stored_prev)
    run("c3: patch_edits snapshots prev values on the edit dict",
        test_potree2_patch_edits_snapshots_prev)
    run("c4: revert_edit heuristic fallback still works",
        test_potree2_revert_heuristic_fallback)

    print("\n" + "=" * 66)
    if FAILURES:
        print(f" {len(FAILURES)} FAILURE(S):")
        for f in FAILURES:
            print(f"   - {f}")
        return 1
    print(" ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
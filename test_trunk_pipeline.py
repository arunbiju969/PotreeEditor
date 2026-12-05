"""Tests for the shared trunk pipeline (trunk_flatten.build_circle_stack).

P2#17 deduplicated the intensity-cut → slab-slice → branch-detect → radius-window
sequence that previously existed in three copies (CircleStackWorker,
trunk_viewer._serve_points, and the editor tab). These tests pin the shared
function's contract so the copies cannot silently diverge again.

Run: .venv/bin/python test_trunk_pipeline.py   (or under pytest)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trunk_flatten import build_circle_stack

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def synthetic_trunk(n=6000, radius=0.35, height=8.0, seed=1,
                    weak_fraction=0.0):
    """Vertical cylinder trunk with intensity column (N,4)."""
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, n)
    r = radius + rng.normal(0, 0.02, n)
    z = rng.uniform(0, height, n)
    inten = rng.integers(20000, 60000, n).astype(float)
    if weak_fraction:
        k = int(n * weak_fraction)
        inten[:k] = rng.integers(1000, 9000, k)  # below the 15000 cut
    pts = np.column_stack([r * np.cos(th), r * np.sin(th), z, inten])
    return pts


def test_basic_fit():
    pts = synthetic_trunk()
    bands, kept, axis = build_circle_stack(pts, band=1.0, min_intensity=15000)
    check("all strong points kept", len(kept) == len(pts), f"{len(kept)} vs {len(pts)}")
    check("one band per metre", len(bands) == 8, f"{len(bands)} bands")
    check("axis is vertical", axis is not None and abs(axis[2]) > 0.99, str(axis))
    radii = [b["circle_world"]["radius"] for b in bands if b.get("circle_world")]
    check("fitted radii match the trunk",
          radii and all(abs(r - 0.35) < 0.08 for r in radii), str(radii[:3]))


def test_intensity_cut():
    pts = synthetic_trunk(weak_fraction=0.5)
    bands, kept, axis = build_circle_stack(pts, band=1.0, min_intensity=15000)
    check("weak returns dropped", len(kept) < len(pts), f"{len(kept)} vs {len(pts)}")
    check("kept points all above cut", len(kept) == 0 or kept[:, 3].min() >= 15000)


def test_radius_window():
    pts = synthetic_trunk()
    bands_all, _, _ = build_circle_stack(pts, band=1.0, min_intensity=15000)
    bands_tight, _, _ = build_circle_stack(pts, band=1.0, min_intensity=15000,
                                           rmin=0.0, rmax=0.1)
    n_circ_all = sum(1 for b in bands_all if b.get("circle_world"))
    n_circ_tight = sum(1 for b in bands_tight if b.get("circle_world"))
    check("rmax filters circles out", n_circ_tight < n_circ_all,
          f"{n_circ_tight} vs {n_circ_all}")


def test_degenerate_inputs():
    bands, kept, axis = build_circle_stack(np.zeros((2, 3)), band=1.0)
    check("tiny input -> empty", bands == [] and axis is None)
    bands, kept, axis = build_circle_stack(synthetic_trunk(), band=-5.0)
    check("negative band clamped, still terminates with bands",
          len(bands) > 0, f"{len(bands)} bands")
    bands, kept, axis = build_circle_stack(synthetic_trunk(n=100, weak_fraction=1.0),
                                           band=1.0, min_intensity=15000)
    check("all-weak input -> empty kept", len(kept) == 0 and bands == [])


def test_payload_flags_present():
    """The viewer page needs uv/pts/int/circle per band; the editor worker
    needs circle_world/branch. One pipeline must serve both."""
    pts = synthetic_trunk(n=2000)
    bands, _, _ = build_circle_stack(pts, band=2.0, min_intensity=15000)
    b = bands[0]
    for key in ("lo", "hi", "n", "uv", "pts", "int", "circle", "circle_world", "branch"):
        check(f"band carries '{key}'", key in b, str(sorted(b.keys())[:8]))


if __name__ == "__main__":
    for fn in (test_basic_fit, test_intensity_cut, test_radius_window,
               test_degenerate_inputs, test_payload_flags_present):
        print(f"[{fn.__name__}]")
        fn()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
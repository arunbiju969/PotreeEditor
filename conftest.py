"""Shared pytest configuration for the PotreeEditor test suite.

Sets the offscreen Qt platform BEFORE any Qt import (module-level
QApplication creation in several test files makes import order matter),
puts the repo root on sys.path, and provides the fixtures that replace
the old machine-specific hardcoded paths.
"""
import os
import sys

# Must happen before PyQt6.QtWebEngineWidgets is imported anywhere.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu --disable-dev-shm-usage")
# Marker test scripts can check: conftest is imported by pytest before any
# test module, so its presence means "running under pytest".
os.environ["POTREEEDITOR_PYTEST"] = "1"

_REPO = os.path.dirname(os.path.abspath(__file__))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np
import pytest

# satv2/ tests require torch + the CUDA extras that live in the separate
# ~/.venvs/ff3d interpreter, not in the app venv. Run them explicitly with:
#   ~/.venvs/ff3d/bin/python -m pytest satv2/tests -q
collect_ignore = ["satv2"]


_EXIT_STATUS = 0


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config):
    """Direct-exit after ALL pytest output (summary included) is flushed.

    sessionfinish still races the terminal reporter's summary line, so the
    exit lives here — the final hook of the session. The status captured in
    pytest_sessionfinish is preserved so CI sees real failures.
    """
    import os
    import sys
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(int(_EXIT_STATUS))


@pytest.hookimpl(hookwrapper=True, trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """Exit directly after every plugin (including the terminal summary) ran.

    QtWebEngine's shutdown sequence aborts the interpreter on this stack
    ("Release of profile requested but WebEnginePage still not deleted")
    when web-engine pages outlive the profile — an ordering bug in the
    widget teardown, not a test failure. By the time sessionfinish runs,
    every test has reported its result. The wrapper records pytest's own
    status; the direct exit happens in pytest_unconfigure (after the
    terminal summary is printed) so the cosmetic QtWebEngine shutdown
    abort never fires and real failures keep their exit code.
    """
    global _EXIT_STATUS
    _EXIT_STATUS = int(exitstatus)
    yield


@pytest.fixture(scope="session")
def synthetic_las(tmp_path_factory):
    """A small synthetic LAS with XYZ + RGB + intensity + classification.

    Replaces the hardcoded /home/neo/Projects/TreeAIBox/.../bunny.laz fixture:
    any machine (including CI) can generate it with laspy alone.
    """
    import laspy

    path = str(tmp_path_factory.mktemp("fixtures") / "synthetic.las")
    rng = np.random.default_rng(42)
    n = 20_000
    las = laspy.create(point_format=6, file_version="1.4")
    # ground plane + a few "tree" blobs so octree conversion has structure
    x = rng.uniform(0, 50, n)
    y = rng.uniform(0, 50, n)
    z = rng.uniform(0, 2, n)
    z_mask = z < 2.5
    for cx, cy in ((10, 10), (25, 30), (40, 15), (15, 40), (35, 42)):
        d2 = (x - cx) ** 2 + (y - cy) ** 2
        m = (d2 < 9) & z_mask
        z[m] = rng.uniform(2, 18, int(m.sum()))
    las = laspy.create(point_format=6, file_version="1.4")
    las.x = x
    las.y = y
    las.z = z
    las.intensity = rng.integers(0, 65535, n, dtype=np.uint16)
    cls = np.full(n, 5, dtype=np.uint8)
    cls[z < 2.5] = 2
    las.classification = cls
    las.red = rng.integers(0, 65535, n, dtype=np.uint16)
    las.green = rng.integers(0, 65535, n, dtype=np.uint16)
    las.blue = rng.integers(0, 65535, n, dtype=np.uint16)
    las.write(path)
    return path


@pytest.fixture(scope="session")
def converter_bin():
    """PotreeConverter path, or a clean pytest skip when it is unavailable.

    The converter lives in the gitignored tools/ (177 MB) or comes from
    $POTREE_CONVERTER / PATH — a fresh clone or CI runner will not have it,
    and those tests must skip rather than fail.
    """
    from conversion_dialog import find_potree_converter

    bin_path = find_potree_converter()
    if bin_path is None:
        pytest.skip(
            "PotreeConverter not available: set POTREE_CONVERTER, put it on "
            "PATH, or run setup_potree_converter.sh")
    return bin_path
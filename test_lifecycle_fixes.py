"""
Lifecycle & guard tests (ANALYSIS-2026-12-04 P0#3, C6, C7).

Covers:
  - closeEvent stops/waits commit + trunk workers instead of destroying
    running QThreads
  - TrunkViewerServer falls back to the next free port instead of crashing
    the app when 8190 is occupied
  - slice_by_bands terminates on negative/zero band (old: infinite loop)
  - measurement events from a non-GUI thread don't touch Qt widgets directly

Run:  QT_QPA_PLATFORM=offscreen .venv/bin/python test_lifecycle_fixes.py
"""
import os
import socket
import sys
import tempfile
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QThread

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


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class SlowWorker(QThread):
    """Stands in for CommitWorker/TrunkFitWorker: runs ~0.4 s."""

    def __init__(self):
        super().__init__()
        self.completed = False

    def run(self):
        end = time.time() + 0.4
        while time.time() < end:
            time.sleep(0.02)
        self.completed = True


def test_closeevent_stops_workers():
    from app_window import MainWindow
    from pointcloud_manager import PointCloudManager
    from server import HybridServer

    app = QApplication.instance() or QApplication(sys.argv)
    with tempfile.TemporaryDirectory() as tmp:
        potree_dir = os.path.join(tmp, "potree")
        os.makedirs(potree_dir, exist_ok=True)
        web_dir = os.path.join(os.path.dirname(__file__), "web")
        mgr = PointCloudManager()
        srv = HybridServer(potree_root=potree_dir, web_root=web_dir,
                           manager=mgr, port=free_port())
        win = MainWindow(server=srv, manager=mgr, potree_dir=potree_dir)

        w1, w2 = SlowWorker(), SlowWorker()
        win.commit_worker = w1
        win._trunk_fit_worker = w2
        w1.start()
        w2.start()
        time.sleep(0.05)  # ensure both are running when close happens

        win.close()  # triggers closeEvent

        check("closeEvent waited for commit_worker", not w1.isRunning())
        check("closeEvent waited for trunk worker", not w2.isRunning())
        check("workers completed their run (wait, not kill)",
              w1.completed and w2.completed)
        try:
            srv.stop()
        except Exception:
            pass


def test_trunk_viewer_port_fallback():
    from trunk_viewer import TrunkViewerServer

    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy_port = busy.getsockname()[1]
    busy.listen(1)

    tv = TrunkViewerServer(manager=None, las_path=None, port=busy_port)
    crashed = False
    try:
        tv.start()
    except RuntimeError:
        crashed = True
    check("occupied port does not crash startup", not crashed)
    check("fell back to a different port", tv.port != busy_port, f"port={tv.port}")
    if tv.httpd is not None:
        # The fallback server must actually answer
        import http.client
        try:
            c = http.client.HTTPConnection("127.0.0.1", tv.port, timeout=5)
            c.request("GET", "/")
            r = c.getresponse()
            r.read()
            check("fallback viewer serves HTTP", r.status == 200, f"status={r.status}")
            c.close()
        except Exception as e:
            check("fallback viewer serves HTTP", False, str(e))
        tv.stop()
    busy.close()


def test_negative_band_terminates():
    import numpy as np
    from trunk_flatten import slice_by_bands

    rng = np.random.default_rng(7)
    pts = np.column_stack([
        rng.uniform(0, 5, 2000),
        rng.uniform(0, 5, 2000),
        rng.uniform(0, 20, 2000),
        rng.integers(0, 65535, 2000).astype(np.uint16),
    ])
    result = {}

    def run():
        t0 = time.time()
        result["bands"] = slice_by_bands(pts, band=-5.0, ground=None,
                                         grid_size=0.5, min_intensity=0)
        result["secs"] = time.time() - t0

    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(timeout=10)
    check("negative band terminates (no infinite loop)", not th.is_alive())
    check("negative band clamped to positive slabs",
          isinstance(result.get("bands"), list) and result["secs"] < 10)

    result.clear()
    th = threading.Thread(target=lambda: result.update(
        bands=slice_by_bands(pts, band=0.0, ground=None, grid_size=0.5,
                             min_intensity=0)), daemon=True)
    th.start()
    th.join(timeout=10)
    check("zero band terminates", not th.is_alive())


def test_measurement_event_off_gui_thread():
    """The HTTP-thread measurement branch must route through the signaler,
    not touch widgets. Exercises the real MainWindow._on_server_event code
    with a stub receiver — creating a second QWebEngineView in one process
    crashes QtWebEngine, so no second MainWindow is built here."""
    from app_window import MainWindow, BridgeSignaler

    app = QApplication.instance() or QApplication(sys.argv)

    class Stub:
        def __init__(self):
            self.signaler = BridgeSignaler()
            self.log_console_calls = []
            self.console_msgs = []
            self.signaler.console_log.connect(self.console_msgs.append)

        def log_console(self, *a, **k):
            self.log_console_calls.append(a)

    stub = Stub()
    errors = []

    def fire():
        try:
            MainWindow._on_server_event(stub, "measurement", {"msg": "distance: 3.2 m"})
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    th = threading.Thread(target=fire, name="fake-http-thread")
    th.start()
    th.join(timeout=10)
    check("measurement event from HTTP thread does not raise", not errors,
          str(errors))
    check("measurement branch no longer calls log_console directly",
          not stub.log_console_calls, str(stub.log_console_calls))
    # queued signal delivery needs the GUI loop; drain it
    for _ in range(100):
        app.processEvents()
        if stub.console_msgs:
            break
        time.sleep(0.01)
    check("console line routed through queued signal",
          len(stub.console_msgs) == 1
          and stub.console_msgs[0].get("category") == "MEASURE"
          and "3.2" in stub.console_msgs[0].get("msg", ""),
          str(stub.console_msgs))


def main():
    print("[1] closeEvent worker lifecycle")
    test_closeevent_stops_workers()
    print("[2] TrunkViewer port fallback")
    test_trunk_viewer_port_fallback()
    print("[3] negative/zero band termination")
    test_negative_band_terminates()
    print("[4] measurement event thread safety")
    test_measurement_event_off_gui_thread()
    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
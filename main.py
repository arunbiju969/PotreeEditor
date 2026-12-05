"""
Potree Hybrid Viewer - Application Entry Point.
Launches the hybrid architecture:
- Python HTTP Server (Range request support for Potree 2.0 octree binary streaming)
- PyQt6 GUI with embedded Chromium (QWebEngineView)
- Direct LAS/LAZ point cloud spatial analysis and editing bridge
"""

import os
import sys
from pathlib import Path
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QLibraryInfo, Qt

from pointcloud_manager import PointCloudManager
from server import HybridServer
from app_window import MainWindow


# Files the Potree viewer cannot boot without. index.html loads /build/potree/potree.js
# and /build/potree/potree.css, and app.js imports /libs/three.js/build/three.module.js.
REQUIRED_POTREE_FILES = (
    "build/potree/potree.js",
    "build/potree/potree.css",
    "libs/three.js/build/three.module.js",
    "libs/jquery/jquery-3.1.1.min.js",
)


def potree_is_usable(candidate: Path):
    """Return (ok, reason). build/ is git-ignored in the potree repo, so a fresh
    clone can be present yet unbuilt, which shows up as a blank viewport."""
    if not candidate.is_dir():
        return False, "directory missing"
    missing = [rel for rel in REQUIRED_POTREE_FILES if not (candidate / rel).is_file()]
    if missing:
        return False, "missing " + ", ".join(missing) + " (run: cd potree && npm install)"
    return True, "assets present"


def resolve_potree_dir(app_dir: Path):
    """Return the vendored renderer as (path, source_label), or (None, reason).

    This project is self-contained: the renderer must live at ./potree, at the
    revision pinned in potree.version. No environment variable and no
    sibling-project fallback is consulted, so the app can never silently render
    with a Potree copy that lives outside the project folder.
    """
    vendored = app_dir / "potree"
    ok, reason = potree_is_usable(vendored)
    if ok:
        return vendored, "pinned ./potree clone"
    return None, f"vendored ./potree unusable: {reason}"


def _configure_linux_platform_theme():
    """Use PyQt6's bundled xdgdesktopportal plugin for native file dialogs on Linux
    when no explicit platform theme or custom QT_PLUGIN_PATH is configured."""
    if not sys.platform.startswith("linux"):
        return
    if os.environ.get("POTREEEDITOR_KEEP_QT_PLUGINS") == "1":
        return
    if os.environ.get("QT_QPA_PLATFORMTHEME") or os.environ.get("QT_PLUGIN_PATH"):
        return
    if os.environ.get("QT_QPA_PLATFORM") in ("offscreen", "minimal"):
        return

    plugins_dir = QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)
    portal_plugin = Path(plugins_dir) / "platformthemes" / "libqxdgdesktopportal.so"
    if not portal_plugin.is_file():
        return

    has_dbus = bool(os.environ.get("DBUS_SESSION_BUS_ADDRESS")) or (
        hasattr(os, "getuid") and os.path.exists(f"/run/user/{os.getuid()}/bus")
    )
    if has_dbus:
        os.environ["QT_QPA_PLATFORMTHEME"] = "xdgdesktopportal"


def _warn_if_code_changed(app_dir: Path):
    """Say so when Python sources were edited after this process started them.

    Editing app_window.py / pointcloud_manager.py does NOT hot-reload a running
    Qt app: the classes were compiled at import. Without this notice the fixes
    look applied when they will only take effect after a restart.
    """
    started = getattr(sys, "_potree_started_at", None)
    if started is None:
        return
    newer = []
    for name in ("app_window.py", "pointcloud_manager.py", "server.py", "ff3d_module.py"):
        f = app_dir / name
        try:
            if f.is_file() and f.stat().st_mtime > started:
                newer.append(name)
        except OSError:
            pass
    if newer:
        print("[Init] NOTE: " + ", ".join(newer) + " changed after this process loaded it; "
              "the edits are NOT live. Restart the editor to pick them up.")


def main():
    sys._potree_started_at = __import__("time").time()
    # Configure UTF-8 on Windows
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')

    # Path discovery
    app_dir = Path(__file__).resolve().parent
    web_dir = app_dir / "web"

    potree_dir, why = resolve_potree_dir(app_dir)
    if potree_dir is None:
        print("=================================================================")
        print("      Potree Hybrid Viewer (Experimental Architecture)          ")
        print("=================================================================")
        print(f"[Init] App Directory   : {app_dir}")
        print(f"[Init] Web Assets      : {web_dir}")
        print(f"[Init] ERROR: no usable Potree renderer. {why}")
        print("")
        print("This project ships its own renderer copy under ./potree, but the")
        print("file the viewer renders from (potree/build/potree/potree.js) is not")
        print("tracked by git in the potree repository - it must be built locally.")
        print("")
        print("Run the one-time setup (clones the pinned revision + builds assets):")
        print("    setup_potree_assets.bat")
        print("or, with an existing ./potree checkout:")
        print("    cd potree && npm install")
        print("")
        print("Pinned revision is recorded in potree.version.")
        sys.exit(1)

    print("=================================================================")
    print("      Potree Hybrid Viewer (Experimental Architecture)          ")
    print("=================================================================")
    print(f"[Init] App Directory   : {app_dir}")
    print(f"[Init] Web Assets      : {web_dir}")
    print(f"[Init] Potree Core Lib : {potree_dir}  ({why})")
    _warn_if_code_changed(app_dir)

    # Initialize Point Cloud Manager (Python / laspy)
    manager = PointCloudManager()

    # Initialize & Start Local Server
    server = HybridServer(
        potree_root=str(potree_dir),
        web_root=str(web_dir),
        manager=manager,
        port=8990
    )
    server.start()

    # Standalone debug viewer for the trunk-flatten reconstruction step
    # (http://127.0.0.1:8190). Opt-in via --trunk-viewer [--las <cloud.laz/las>].
    trunk_viewer = None
    if "--trunk-viewer" in sys.argv:
        from trunk_viewer import TrunkViewerServer
        las_arg = None
        if "--las" in sys.argv:
            i = sys.argv.index("--las")
            if i + 1 < len(sys.argv):
                las_arg = sys.argv[i + 1]
                sys.argv = sys.argv[:i] + sys.argv[i + 2:]
        trunk_viewer = TrunkViewerServer(manager=manager, las_path=las_arg, port=8190)
        try:
            trunk_viewer.start()
        except RuntimeError as e:
            # An occupied port range must not prevent the editor from launching.
            print(f"[TrunkViewer] disabled: {e}")
            trunk_viewer = None
        sys.argv = [a for a in sys.argv if a != "--trunk-viewer"]

    # Launch PyQt6 Application
    _configure_linux_platform_theme()
    app = QApplication(sys.argv)
    app.setApplicationName("Potree Hybrid Editor")

    # Optional first arg: a LAS/LAZ file or a converted cloud folder to auto-load.
    initial_path = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else None

    window = MainWindow(server=server, manager=manager, potree_dir=str(potree_dir),
                        initial_path=initial_path)
    window.show()

    exit_code = app.exec()

    # Clean shutdown
    if trunk_viewer is not None:
        trunk_viewer.stop()
    server.stop()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

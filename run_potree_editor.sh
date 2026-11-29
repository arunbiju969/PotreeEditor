#!/usr/bin/env bash
# Linux equivalent of run_potree_editor.bat — launches PotreeEditor on the NVIDIA GPU.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

if [ ! -d .venv ]; then
    echo "[ERROR] .venv missing. Create it with:"
    echo "    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
    exit 1
fi
if [ ! -f potree/build/potree/potree.js ]; then
    echo "[ERROR] Renderer not built. Run:"
    echo "    cd potree && npm install"
    exit 1
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mplcache}"

# PRIME offload: prefer the discrete NVIDIA GPU (RTX 5090) over the Intel iGPU.
# DRI_PRIME only switches Mesa's DRI render node, and Mesa has no proprietary
# NVIDIA driver, so on this dual-GPU box it is what produces the harmless
# "MESA-EGL: warning: pci id for fd ...: 10de:2c18, driver (null)" lines.
# NVIDIA GLX offload only exists on an X11 server, so __GLX_* is a no-op under
# native Wayland, and EGL vendor-pinning (__EGL_VENDOR_LIBRARY_FILENAMES) is
# deliberately NOT set: nvidia's 10_nvidia.json needs GBM, which a Wayland
# session here does not provide, and pinning it kills Qt's EGL entirely.
# If NVIDIA GLX is unusable (e.g. user libs newer than the loaded kernel
# module, the "BadValue"/SIGABRT case), starting on Wayland means Qt still gets
# a working GL context (Mesa/Intel, Vulkan via the nvidia ICD) and the app runs.
_NVIDIA_OFFLOAD=0
for _dev in /dev/dri/renderD*; do
    [ -e "$_dev" ] || continue
    if [ "$(cat "/sys/class/drm/$(basename "$_dev")/device/uevent" 2>/dev/null | sed -n 's/^DRIVER=//p')" = "nvidia" ]; then
        _NVIDIA_OFFLOAD=1
        break
    fi
done
if [ "$_NVIDIA_OFFLOAD" -eq 1 ]; then
    export __NV_PRIME_RENDER_OFFLOAD=1
    export __GLX_VENDOR_LIBRARY_NAME=nvidia   # only effective on an X11 (GLX) server
fi
export DRI_PRIME=1

# Qt platform selection. The old unconditional `QT_QPA_PLATFORM=xcb` (a
# QTBUG-111836 flicker workaround) crashes the app on any machine whose
# NVIDIA GLX cannot initialise — e.g. a driver update that bumped the user
# libraries but not the already-loaded kernel module: glxinfo reports
# "BadValue" and Qt fails with "GLDisplayEGL::Initialize failed" + SIGABRT.
# So: start on native Wayland (EGL, no GBM/Vulkan fallback), and fall back to
# XWayland only if there is no compositor. Override with QT_QPA_PLATFORM.
if [ -z "${QT_QPA_PLATFORM:-}" ]; then
    if [ -n "${WAYLAND_DISPLAY:-}" ]; then
        export QT_QPA_PLATFORM=wayland
    else
        export QT_QPA_PLATFORM=xcb
    fi
fi

# QtWebEngine resolves the platform plugin from inside QtWebEngineProcess and
# does not always see PyQt6's private plugin directory first; put it up front.
_pyqt_qt6="$(.venv/bin/python -c 'import PyQt6, os; print(os.path.join(os.path.dirname(PyQt6.__file__), "Qt6"))' 2>/dev/null || true)"
if [ -n "$_pyqt_qt6" ] && [ -d "$_pyqt_qt6/plugins/platforms" ]; then
    export QT_PLUGIN_PATH="${_pyqt_qt6}/plugins${QT_PLUGIN_PATH:+:$QT_PLUGIN_PATH}"
fi

# Native file dialogs (Linux). PyQt6 bundles its own Qt and only searches its
# private plugin dir, which ships GTK/portal themes but NOT KDEPlasmaPlatformTheme6.so.
# When the system Qt6 minor version matches PyQt6's bundled Qt version, adding the
# distro plugin dir lets Qt load the native KDE/Dolphin theme. When system Qt6 has
# upgraded past PyQt6's bundled Qt (incompatible minor versions), or on desktops
# without KDEPlasmaPlatformTheme6.so (such as Ubuntu/GNOME), Qt rejects the system
# plugins and would otherwise fall back to Fusion's bare dialog; in that case use
# PyQt6's own version-matched xdgdesktopportal plugin over D-Bus instead.
# Override by exporting POTREEEDITOR_KEEP_QT_PLUGINS=1 before launching.
if [ "${POTREEEDITOR_KEEP_QT_PLUGINS:-0}" != "1" ]; then
    _venv_qt="$(.venv/bin/python -c 'from PyQt6.QtCore import QT_VERSION_STR; print(".".join(QT_VERSION_STR.split(".")[:2]))' 2>/dev/null || true)"
    _sys_qt=""
    if command -v qmake6 >/dev/null 2>&1; then
        _sys_qt="$(qmake6 -query QT_VERSION 2>/dev/null | cut -d. -f1,2 || true)"
    elif command -v qtpaths6 >/dev/null 2>&1; then
        _sys_qt="$(qtpaths6 --qt-version 2>/dev/null | cut -d. -f1,2 || true)"
    fi

    _loaded_sys_kde=0
    if [ -n "$_venv_qt" ] && [ "$_venv_qt" = "$_sys_qt" ]; then
        for _qt6_dir in /usr/lib/qt6/plugins /usr/lib/x86_64-linux-gnu/qt6/plugins; do
            if [ -f "$_qt6_dir/platformthemes/KDEPlasmaPlatformTheme6.so" ]; then
                export QT_PLUGIN_PATH="${QT_PLUGIN_PATH:+$QT_PLUGIN_PATH:}$_qt6_dir"
                _loaded_sys_kde=1
            fi
        done
    fi

    if [ "$_loaded_sys_kde" -eq 0 ] && [ -z "${QT_QPA_PLATFORMTHEME:-}" ]; then
        export QT_QPA_PLATFORMTHEME=xdgdesktopportal
    fi
fi

exec .venv/bin/python main.py "$@"

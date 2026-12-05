#!/usr/bin/env bash
# =============================================================================
#  PotreeEditor :: PotreeConverter setup (Linux)
#
#  The editor converts LAS/LAZ into the Potree 2.0 octree format with
#  PotreeConverter, but the whole tools/ directory (177 MB) is git-ignored,
#  so a fresh clone cannot convert anything until the binary is provisioned.
#  This script downloads the official PotreeConverter 2.1.2 release and lands
#  it exactly where conversion_dialog.find_potree_converter looks for it:
#
#      tools/PotreeConverter_2.1.2_x64_linux/PotreeConverter
#
#  Discovery order in the app (read-only reference, conversion_dialog.py):
#      1. $POTREE_CONVERTER environment variable (a file path)
#      2. "PotreeConverter" on PATH
#      3. tools/PotreeConverter_2.1.2_x64_linux/PotreeConverter   <- this script
#      4. tools/PC-2.1.5/build/PotreeConverter (native build)
#      5. potree/libs/PotreeConverter2/PotreeConverter.exe (Windows setup)
#      6. tools/PotreeConverter, tools/PotreeConverter.exe
#
#  2.1.2 is pinned deliberately: 2.1.5 auto-picks shallower octree depths
#  (8 for a 213M-point cloud) where 2.1.2 gives the editor's depth-10 result.
#
#  Safe to re-run: every step is skipped when already satisfied.
#
#  Usage:  ./setup_potree_converter.sh [--force]
#            --force   re-download even if the binary is already present
#
#  Note (Windows): run setup_potree_assets.bat instead — it fetches
#  potree/libs/PotreeConverter2/PotreeConverter.exe as part of the renderer
#  setup.  Known app-side quirk left for the lead: on win32
#  find_potree_converter skips the os.X_OK check, so a stray non-Windows
#  file in tools/ could be returned there.
# =============================================================================
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CONV_VERSION="2.1.2"
CONV_DIR="tools/PotreeConverter_${CONV_VERSION}_x64_linux"
CONV_BIN="${CONV_DIR}/PotreeConverter"
RELEASE_URL="https://github.com/potree/PotreeConverter/releases/download/${CONV_VERSION}/PotreeConverter_${CONV_VERSION}_x64_linux.zip"
RELEASE_SHA256="f4040fc9fb30a42a60a7c86b6ee86706e8ad05100e1ae117b8fa13c717855c97"

C_CYN='\033[1;36m'; C_OK='\033[1;32m'; C_WARN='\033[1;33m'; C_ERR='\033[1;31m'; C_OFF='\033[0m'
ts()   { printf "\n$C_CYN[%s] ══ %s$C_OFF\n" "$(date +%H:%M:%S)" "$*"; }
ok()   { printf "$C_OK[%s] ✔ %s$C_OFF\n" "$(date +%H:%M:%S)" "$*"; }
warn() { printf "$C_WARN[%s] ⚠ %s$C_OFF\n" "$(date +%H:%M:%S)" "$*"; }
die()  { printf "$C_ERR[%s] ✘ %s$C_OFF\n" "$(date +%H:%M:%S)" "$*"; exit 1; }

FORCE=0
for arg in "$@"; do
    case "$arg" in
        --force)     FORCE=1 ;;
        -h|--help)   sed -n '2,40p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)           die "unknown option: $arg (see --help)" ;;
    esac
done

echo "================================================================="
echo "  PotreeEditor :: PotreeConverter setup"
echo "================================================================="

# ---- 0. preflight ------------------------------------------------------------
ts "STEP 0/3  Preflight"
[ "$(uname -s)" = "Linux" ] || warn "this script targets Linux x64; on Windows use setup_potree_assets.bat"
[ "$(uname -m)" = "x86_64" ] || die "x86_64 required (release asset is PotreeConverter_${CONV_VERSION}_x64_linux)"
command -v unzip >/dev/null 2>&1 || die "unzip not found on PATH."
if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then
    die "neither curl nor wget found on PATH."
fi
ok "preflight done"

# ---- 1. already provisioned? ------------------------------------------------
ts "STEP 1/3  Check current state"
if [ -n "${POTREE_CONVERTER:-}" ] && [ -f "${POTREE_CONVERTER}" ]; then
    ok "\$POTREE_CONVERTER is set to ${POTREE_CONVERTER}; app will use it first — nothing to do."
    ok "Hint: unset POTREE_CONVERTER to fall back to the tools/ copy this script provisions."
    [ "$FORCE" = "1" ] || exit 0
fi
if [ -x "$CONV_BIN" ] && [ "$FORCE" != "1" ]; then
    ok "already present and executable: $CONV_BIN"
    exit 0
fi

# ---- 2. download + verify + unpack -------------------------------------------
ts "STEP 2/3  Download PotreeConverter ${CONV_VERSION}"
ZIP="$(mktemp /tmp/potreeconv.XXXXXX.zip)"
trap 'rm -f "$ZIP"' EXIT
echo "[INFO] $RELEASE_URL"
if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 -o "$ZIP" "$RELEASE_URL" || die "download failed (network reachable?)"
else
    wget -O "$ZIP" "$RELEASE_URL"               || die "download failed (network reachable?)"
fi
[ -s "$ZIP" ] || die "downloaded file is empty: $RELEASE_URL"

if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL="$(sha256sum "$ZIP" | awk '{print $1}')"
    if [ "$ACTUAL" != "$RELEASE_SHA256" ]; then
        die "sha256 mismatch!
       expected: $RELEASE_SHA256
       actual:   $ACTUAL
       The release asset may have changed upstream; verify before trusting it."
    fi
    ok "sha256 verified ($ACTUAL)"
else
    warn "sha256sum not available; skipping integrity check"
fi

mkdir -p tools
# The zip carries its own top-level folder (PotreeConverter_2.1.2_x64_linux/),
# so unpacking into tools/ lands the binary at exactly the path the app probes.
unzip -q -o "$ZIP" -d tools/ || die "unzip failed"
chmod +x "$CONV_BIN" 2>/dev/null || true
ok "unpacked into $CONV_DIR"

# ---- 3. verify ---------------------------------------------------------------
ts "STEP 3/3  Verify"
[ -x "$CONV_BIN" ] || die "$CONV_BIN is missing or not executable after unpack"
if "$CONV_BIN" --help >/dev/null 2>&1; then
    ok "$CONV_BIN responds to --help"
else
    warn "$CONV_BIN did not run cleanly with --help (missing shared library?).
       The app will still find it; test a conversion before trusting it."
fi
ok "PotreeConverter ${CONV_VERSION} ready at $CONV_BIN"
echo
echo "Next: the app picks it up automatically (find_potree_converter step 3)."
echo "      Or point \$POTREE_CONVERTER at any other build explicitly."
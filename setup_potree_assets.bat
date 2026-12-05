@echo off
setlocal enableextensions
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8

REM =====================================================================
REM  First-time setup: obtain and build the vendored Potree renderer.
REM  The editor renders from  .\potree\build\potree\potree.js
REM  which is NOT tracked by the potree repository, so it must be built.
REM  Reads the pinned revision from  .\potree.version
REM
REM  The pinned SHA alone does NOT contain the editor's forestry rendering
REM  features (tree-ID golden-angle ramp, pick-window passthrough, frustum
REM  fixes, ground color).  They live in the tracked patch file
REM  .\patches\potree-forestry-rendering.patch, which this script applies
REM  (loud failure if it does not apply) and then verifies in the build by
REM  asserting potree.js contains "color_type_tree_id".
REM =====================================================================

set "POTREE_URL=https://github.com/arunbiju969/potree.git"
set "POTREE_SHA=57473258d220bc75f368377e99348d1306233e39"
set "POTREE_PATCH=%~dp0patches\potree-forestry-rendering.patch"

echo =================================================================
echo   PotreeEditor :: vendored renderer setup
echo =================================================================

REM ---- 1. toolchain preflight -----------------------------------------
where git >nul 2>&1
if errorlevel 1 (
    echo [ERROR] git not found on PATH. Install Git for Windows first.
    pause & exit /b 1
)
where npm >nul 2>&1
if errorlevel 1 (
    echo [ERROR] npm not found on PATH. Install Node.js ^(LTS^) first.
    echo         The renderer is built with gulp + rollup via "npm install".
    pause & exit /b 1
)

REM ---- 2. clone at the pinned SHA (only if missing) -------------------
if not exist "potree\build\potree\potree.js" (
    if not exist "potree\.git" (
        echo [INFO] Cloning %POTREE_URL% at %POTREE_SHA% ...
        git clone --no-checkout "%POTREE_URL%" potree
        if errorlevel 1 ( echo [ERROR] clone failed. & pause & exit /b 1 )
    )
    echo [INFO] Checking out %POTREE_SHA% ...
    git -C potree fetch origin
    git -C potree checkout --detach %POTREE_SHA%
    if errorlevel 1 ( echo [ERROR] checkout of pinned SHA failed. & pause & exit /b 1 )
)

REM ---- 2b. apply the forestry rendering patch (idempotent, loud failure) ----
if not exist "%POTREE_PATCH%" (
    echo [ERROR] patch file missing: %POTREE_PATCH%
    echo         It must be tracked in git alongside this script.
    pause & exit /b 1
)
git -C potree apply --check "%POTREE_PATCH%" >nul 2>&1
if errorlevel 1 (
    git -C potree apply --check --reverse "%POTREE_PATCH%" >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] patches\potree-forestry-rendering.patch does not apply to
        echo         potree at %POTREE_SHA%. The working tree has diverged.
        echo         Fix:  git -C potree checkout -- .
        echo               git -C potree checkout --detach %POTREE_SHA%
        pause & exit /b 1
    )
    echo [INFO] Forestry patch already applied; skipping.
) else (
    echo [INFO] Applying forestry rendering patch ...
    git -C potree apply "%POTREE_PATCH%"
    if errorlevel 1 ( echo [ERROR] git apply failed -- see messages above. & pause & exit /b 1 )
)

REM ---- 3. build the assets (postinstall runs: npm run build) ----------
REM  Also rebuilds when an existing potree.js predates the forestry patch
REM  (i.e. it does not contain the color_type_tree_id marker).
set "NEED_BUILD=1"
if exist "potree\build\potree\potree.js" (
    findstr /C:"color_type_tree_id" "potree\build\potree\potree.js" >nul 2>&1
    if not errorlevel 1 set "NEED_BUILD=0"
)
if "%NEED_BUILD%"=="1" (
    echo [INFO] Installing dependencies and building assets ...
    pushd potree
    call npm install --no-audit --no-fund
    if errorlevel 1 ( popd & echo [ERROR] npm install/build failed. & pause & exit /b 1 )
    popd
)

REM ---- 4. verify the artifacts the editor actually loads --------------
set "OK=1"
for %%F in (
    "potree\build\potree\potree.js"
    "potree\build\potree\potree.css"
    "potree\libs\three.js\build\three.module.js"
    "potree\libs\jquery\jquery-3.1.1.min.js"
    "potree\libs\PotreeConverter2\PotreeConverter.exe"
) do (
    if not exist %%F (
        echo [ERROR] missing required asset: %%~F
        set "OK=0"
    )
)

if "%OK%"=="0" (
    echo.
    echo [ERROR] Renderer is incomplete. Re-run this script, or inside .\potree :
    echo             npm install
    echo             npm run build
    pause & exit /b 1
)

REM ---- 5. assert the build carries the forestry rendering features -----
findstr /C:"color_type_tree_id" "potree\build\potree\potree.js" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] potree.js was built WITHOUT the forestry rendering patch:
    echo         the string "color_type_tree_id" is missing from
    echo         potree\build\potree\potree.js, so the tree-ID ramp and
    echo         pick-window passthrough are not in this build.
    echo         Fix: inside .\potree run  npm run build  then re-run this script.
    pause & exit /b 1
)
echo [INFO] Forestry marker "color_type_tree_id" found in potree.js.

echo [INFO] Renderer revision:
git -C potree rev-parse HEAD
echo [INFO] Renderer assets ready.
echo [INFO] Launch with: run_potree_editor.bat
endlocal

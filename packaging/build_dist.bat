@echo off
setlocal EnableDelayedExpansion

echo =========================================
echo   HETA  --  Build Distribution
echo =========================================
echo.

REM This script lives in packaging\. Switch to the repo root (its parent) so
REM every relative path below (.venv, build, dist, README.md) resolves there
REM no matter where the script was launched from.
cd /d "%~dp0.."

REM uv manages the venv + Python version + dependencies. Bail if it isn't on
REM PATH so the build doesn't silently fall back to a stale .venv.
where uv >nul 2>&1
if errorlevel 1 (
    echo ERROR: uv not found on PATH. Install it with: winget install astral-sh.uv
    pause ^& exit /b 1
)

REM Sync runtime + dev + build groups (pulls PyInstaller in via the `build`
REM group). Resolves the lockfile, creates / updates .venv, fetches Python
REM 3.12 if missing.
echo Syncing dependencies (runtime + dev + build) ...
uv sync --group build --extra spacemouse
if errorlevel 1 (
    echo ERROR: uv sync failed
    pause ^& exit /b 1
)
echo.

REM Wipe previous build artefacts for a clean output
echo Cleaning previous build artefacts...
if exist build  rmdir /s /q build
if exist dist   rmdir /s /q dist
echo.

REM Run PyInstaller using the project spec file (lives next to this script).
REM `uv run` ensures the synced .venv interpreter is used regardless of which
REM shell / activation state the script was launched from.
echo Running PyInstaller ...
echo.
uv run pyinstaller "%~dp0HETA.spec"

if errorlevel 1 (
    echo.
    echo =========================================
    echo   BUILD FAILED -- see output above
    echo =========================================
    pause ^& exit /b 1
)

REM Copy README into the dist folder so it travels with the zip
if exist "README.md" (
    copy /y "README.md" "dist\HETA\README.md" >nul
)

REM Remove the intermediate build folder -- not needed for distribution
echo Removing intermediate build folder...
if exist build rmdir /s /q build

REM Package dist\HETA\ into a single zip for sharing
echo Creating distribution zip...
if exist "dist\HETA.zip" del /q "dist\HETA.zip"

REM Kill any HETA.exe instances from a previous run -- they hold
REM _internal\base_library.zip open and the archiver can't read it
REM while it's mapped into a live process.
taskkill /f /im HETA.exe >nul 2>&1

REM Compress-Archive fails on the first file lock it hits (no internal
REM retry), and Windows Defender often holds freshly written files for
REM a few seconds after PyInstaller finishes. Retry up to 5 times with
REM a short wait so a transient scan doesn't kill the whole build.
set ZIP_TRIES=0
:zip_retry
powershell -NoProfile -Command "Compress-Archive -Path 'dist\HETA' -DestinationPath 'dist\HETA.zip' -Force"
if not errorlevel 1 goto zip_done
set /a ZIP_TRIES+=1
if !ZIP_TRIES! geq 5 (
    echo ERROR: Failed to create dist\HETA.zip after 5 attempts
    echo Possible cause: a process is holding a file under dist\HETA\ open
    echo ^(running HETA.exe, Windows Defender scan, Explorer preview pane^).
    pause ^& exit /b 1
)
echo   zip attempt !ZIP_TRIES! failed, retrying...
timeout /t 2 /nobreak >nul
goto zip_retry
:zip_done

REM Remove the unzipped staging folder -- only the zip should remain in
REM dist\. Same lock-retry pattern as the zip step: rmdir /s exits as soon
REM as one file refuses to delete (commonly mid-Defender-scan) and leaves
REM the folder partially populated.
echo Cleaning staging folder...
set RM_TRIES=0
:rm_retry
if not exist "dist\HETA" goto rm_done
rmdir /s /q "dist\HETA" 2>nul
if not exist "dist\HETA" goto rm_done
set /a RM_TRIES+=1
if !RM_TRIES! geq 5 (
    echo WARNING: Could not fully remove dist\HETA -- leaving leftovers.
    goto rm_done
)
timeout /t 2 /nobreak >nul
goto rm_retry
:rm_done

echo.
echo =========================================
echo   BUILD COMPLETE
echo.
echo   Distribution zip:  dist\HETA.zip
echo.
echo   To distribute: send dist\HETA.zip.
echo   The recipient extracts the zip and
echo   runs HETA.exe inside the extracted
echo   HETA folder. README.md is included.
echo =========================================
echo.
pause

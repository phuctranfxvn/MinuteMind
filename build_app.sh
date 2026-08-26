#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

source venv/bin/activate
pip install -q -r requirements-build.txt

# Retried once: if dist/ is open in Finder, a .DS_Store can get recreated
# mid-delete and make the first rm -rf report "Directory not empty".
rm -rf build dist || (rm -f dist/.DS_Store && rm -rf build dist)
pyinstaller desktop.spec --noconfirm

# PyInstaller's automatic dylib-dependency walker flattens mlx's core.so ->
# libmlx.dylib link to a top-level copy with a broken rpath, instead of using
# the correctly-collocated copy (next to libjaccl.dylib and mlx.metallib)
# that our explicit collect_all('mlx') datas already placed under mlx/lib/.
# Repoint core.so at that copy and re-sign (any binary edit invalidates the
# ad-hoc signature arm64 requires to run at all).
CORE_SO="dist/MinuteMind/_internal/mlx/core.cpython-310-darwin.so"
install_name_tool -delete_rpath "@loader_path/.." "$CORE_SO"
install_name_tool -add_rpath "@loader_path/lib" "$CORE_SO"
codesign --force -s - "$CORE_SO"
codesign --force --deep -s - dist/MinuteMind.app

echo
echo "Built: dist/MinuteMind.app"
du -sh dist/MinuteMind.app

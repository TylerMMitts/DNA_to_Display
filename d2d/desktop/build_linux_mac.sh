#!/bin/bash
# Builds the Linux AppImage and the (unsigned) macOS app zips for the d2d desktop app, inside
# WSL Ubuntu: electron-builder makes Linux targets on Linux, and @electron/packager can make
# macOS apps on Linux (signing and notarising them needs a Mac and an Apple developer ID).
#   wsl -d Ubuntu -u root -- bash /mnt/e/D2D/DNA_to_Display/d2d/desktop/build_linux_mac.sh
set -e
SRC=/mnt/e/D2D/DNA_to_Display/d2d/desktop
WORK=/root/d2d-desktop
command -v node >/dev/null || (apt-get update -qq && apt-get install -y -qq nodejs npm zip >/dev/null)
command -v zip >/dev/null || apt-get install -y -qq zip >/dev/null
rm -rf "$WORK" && mkdir -p "$WORK" && cp "$SRC"/{main.js,splash.html,package.json} "$WORK"/ && cd "$WORK"
npm install --no-audit --no-fund --silent
npx electron-builder --linux AppImage --x64
npx --yes @electron/packager@18.3.6 . "DNA to Display" --platform=darwin --arch=x64,arm64 --out=dist-mac --overwrite --quiet
for a in x64 arm64; do (cd "dist-mac/DNA to Display-darwin-$a" && zip -qry "../../dist/DNA-to-Display-mac-$a.zip" "DNA to Display.app"); done
mkdir -p "$SRC/dist" && cp dist/*.AppImage dist/DNA-to-Display-mac-*.zip "$SRC/dist/"
ls -la "$SRC/dist"

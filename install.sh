#!/bin/sh
# Installs (or updates) Grapher for this user: the AppImage as ~/.local/bin/grapher, plus a menu entry.
# curl -fsSL https://raw.githubusercontent.com/xuefeng1331/Grapher/main/install.sh | sh
set -eu
repo=xuefeng1331/Grapher
data=${XDG_DATA_HOME:-$HOME/.local/share}
bin=$HOME/.local/bin
mkdir -p "$bin" "$data/applications" "$data/icons/hicolor/256x256/apps"
echo "Downloading Grapher…"
curl -fL --progress-bar -o "$bin/grapher.part" "https://github.com/$repo/releases/latest/download/Grapher-x86_64.AppImage"
chmod +x "$bin/grapher.part"
mv "$bin/grapher.part" "$bin/grapher"
curl -fsSL -o "$data/icons/hicolor/256x256/apps/grapher.png" "https://raw.githubusercontent.com/$repo/main/packaging/grapher.png"
cat > "$data/applications/grapher.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Grapher
Comment=Graphing calculator: functions, equations, variation tables and fractals
Exec=$bin/grapher
Icon=grapher
Terminal=false
Categories=Education;Science;Math;
DESKTOP
echo "Installed. Open Grapher from your app menu, or run: $bin/grapher"

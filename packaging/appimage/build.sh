#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $(uname -m) == x86_64 ]]
base="$PWD/build/tools"
app="$PWD/build/Kotowanko.AppDir"
mkdir -p "$base" dist build/wheels
fetch() {
    if [[ ! -f $1 ]]; then
        curl --fail --location --max-filesize 500000000 "$2" -o "$1.part"
        mv "$1.part" "$1"
    fi
    echo "$3  $1" | sha256sum -c -
}
fetch "$base/appimagetool" https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage e8c1169c4af66c3184d7ee110713d4be04befe671fa358e2c1591ee840553b03
fetch "$base/runtime" https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-x86_64 617aa77314d57c8b8e4fae9c3f0b35af7b30d5529cb69e98f64f92510ed98a46
chmod +x "$base/appimagetool"
(cd "$base" && ./appimagetool --appimage-extract >/dev/null)
python=$(uv python find --managed-python --no-python-downloads 3.13)
prefix=$("$python" -I -c 'import sys; print(sys.base_prefix)')
# Use only the managed, relocatable interpreter and stdlib. Exclude local site packages.
rm -rf "$app"
mkdir -p "$app/usr/bin" "$app/usr/lib"
cp -L "$python" "$app/usr/bin/python3.13"
cp -a "$prefix"/lib/libpython3.13.so* "$app/usr/lib/"
tar -C "$prefix/lib" --exclude=site-packages --exclude=__pycache__ -cf - python3.13 | tar -C "$app/usr/lib" -xf -
# uv rewrites build-time sysconfig paths to the installer's private prefix.
"$python" -I - "$app/usr/lib/python3.13" <<'PYTHON'
from pathlib import Path
import sys
for path in Path(sys.argv[1]).glob("_sysconfigdata*.py"):
    path.write_text(path.read_text().replace(str(Path(sys.base_prefix).resolve()), "/usr"))
PYTHON
site="$app/usr/lib/python3.13/site-packages"
# Share the same pinned wheel sources with the Flatpak build.
wheels=()
while read -r url digest; do
    wheels+=("build/wheels/${url##*/}")
    fetch "build/wheels/${url##*/}" "$url" "$digest"
done < <("$python" -I -c 'import json
for w in json.load(open("packaging/flatpak/wheels.json")):
    print(w["url"], w["sha256"])')
uv pip install --offline --no-index --no-deps --target "$site" --python "$python" \
    "${wheels[@]}"
rm -rf "$site/bin"
rm -f "$site"/*.dist-info/direct_url.json "$site"/*.dist-info/uv_cache.json
cp -r src/kotowanko "$site/"
find "$site" -type d -name __pycache__ -prune -exec rm -rf {} +
cp packaging/appimage/AppRun "$app/"
rsvg-convert packaging/kotowanko.svg -o "$app/kotowanko.png"
sed 's|@LAUNCHER@|AppRun|' packaging/kotowanko.desktop > "$app/kotowanko.desktop"
# build next to the target, then rename: a copy that is running right now keeps its old file
ARCH=x86_64 "$base/squashfs-root/AppRun" --runtime-file "$base/runtime" \
    "$app" "$PWD/dist/.Kotowanko-x86_64.AppImage.new"
mv -f "$PWD/dist/.Kotowanko-x86_64.AppImage.new" "$PWD/dist/Kotowanko-x86_64.AppImage"

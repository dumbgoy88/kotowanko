# Linux packaging

Build from the repository root. Both recipes target x86-64. Neither includes
worker environments, weights, UniDic or llama.cpp. Follow the
[installation guide](INSTALL.md) for those. Kotowanko is MIT-licensed
([LICENSE](../LICENSE)). Before you redistribute a package, review the licenses of the
bundled dependencies (PySide6/Qt is LGPL) and of any model you add.

## AppImage

Install Bash, coreutils, curl, tar, librsvg (`rsvg-convert`), uv and a
uv-managed CPython 3.13. For Arch, `sudo pacman -S bash coreutils curl tar librsvg uv`
installs the build tools. The script uses the existing managed Python prefix.
It doesn't install packages into that interpreter.

```fish
uv python install 3.13
./packaging/appimage/build.sh
./dist/Kotowanko-x86_64.AppImage --version
./dist/Kotowanko-x86_64.AppImage --cli doctor --json --no-inference
./dist/Kotowanko-x86_64.AppImage
```

Pass a media or project path to open it in the GUI, or use `--cli` before
any CLI subcommand. For example, replace `kotowanko` in the installation
guide with `./dist/Kotowanko-x86_64.AppImage --cli`. If FUSE is unavailable
try `--appimage-extract-and-run` before other options.

The image includes the relocatable interpreter, application source, PySide6
Essentials, shiboken6, python-mpv, NumPy and fugashi. It expects a glibc
Linux desktop with system FFmpeg/ffprobe, mpv/libmpv, fonts and graphics
drivers. Keeping the codec and playback stack together on the host avoids
mixing incompatible FFmpeg, libmpv and hardware acceleration libraries.
The launcher isolates Python imports without exporting a Python home or
library path to worker processes. The app uses normal XDG paths.

The builder downloads the two official AppImage tools and five PyPI wheels
listed below, checks SHA-256 and caches them under `build/`. It rebuilds
`build/Kotowanko.AppDir` on each run. The continuous release URLs can change.
If a hash fails, review the upstream release before updating the digest and
replacing that cached file. Wheel URLs and hashes are shared with Flatpak in
[the wheel manifest](../packaging/flatpak/wheels.json).

### Local build download record

The reference build reused installed CPython 3.13.18. Sizes below are bytes
transferred for each file. PyPI JSON was queried to select wheels when
preparing the recipe. The build script uses the wheel URLs directly.

| Download | Bytes | Selection metadata | Bytes |
| --- | ---: | --- | ---: |
| [appimagetool](https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage) | 15,133,176 | | |
| [type 2 runtime](https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-x86_64) | 944,632 | | |
| [shiboken6 6.9.3](https://files.pythonhosted.org/packages/be/82/c1c6932f9849bc5e75c93c38a29419505a6e3e0037261e28f3e7ecbf2751/shiboken6-6.9.3-cp39-abi3-manylinux_2_28_x86_64.whl) | 204,927 | [PyPI JSON](https://pypi.org/pypi/shiboken6/6.9.3/json) | 7,159 |
| [PySide6-Essentials 6.9.3](https://files.pythonhosted.org/packages/85/e8/9396cf11a60f80175bb3c5c1d498d84e87b7af653ab4ea001acf821a3981/pyside6_essentials-6.9.3-cp39-abi3-manylinux_2_28_x86_64.whl) | 97,495,307 | [PyPI JSON](https://pypi.org/pypi/PySide6-Essentials/6.9.3/json) | 8,521 |
| [numpy 2.3.4](https://files.pythonhosted.org/packages/9e/7e/7d306ff7cb143e6d975cfa7eb98a93e73495c4deabb7d1b5ecf09ea0fd69/numpy-2.3.4-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl) | 16,636,543 | [PyPI JSON](https://pypi.org/pypi/numpy/2.3.4/json) | 126,948 |
| [fugashi 1.5.2](https://files.pythonhosted.org/packages/c8/b4/07c38f81d69e02d3edce0fa1de545e12aed3f518e0d9304a7a061dc0b79f/fugashi-1.5.2-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl) | 691,438 | [PyPI JSON](https://pypi.org/pypi/fugashi/1.5.2/json) | 42,605 |
| [python-mpv 1.0.8](https://files.pythonhosted.org/packages/22/f3/4c632eaacebfc62ab9414586137aecf6c0ea2a1e99708cf5a4c0dec13ae0/python_mpv-1.0.8-py3-none-any.whl) | 46,169 | [PyPI JSON](https://pypi.org/pypi/python-mpv/1.0.8/json) | 18,038 |

## Flatpak (experimental, unbuilt)

The manifest targets Freedesktop 25.08 with Python 3.13, FFmpeg from the
runtime, PySide6 wheels and source builds of libass, libplacebo and mpv.
Check `flatpak list --runtime` for **both** org.freedesktop.Platform and
org.freedesktop.Sdk 25.08 first. With those and flatpak-builder installed,
the following commands build, install locally and create a bundle. The build
fetches module sources. It does not request missing runtimes.

```fish
mkdir -p build dist
flatpak-builder --user --force-clean --repo=build/repo --install build/flatpak packaging/flatpak/io.github.dumbgoy88.Kotowanko.json
flatpak build-bundle build/repo dist/Kotowanko.flatpak io.github.dumbgoy88.Kotowanko
flatpak run io.github.dumbgoy88.Kotowanko
flatpak run --command=kotowanko io.github.dumbgoy88.Kotowanko doctor --no-inference
```

The desktop ID matches the exported launcher. Native installations keep
`kotowanko.desktop`. The AppStream metadata declares MIT for both the project and
the metadata license.

- **Files** — The sandbox has read-only access to Videos, both default worker
  directories, uv-managed Python installations and the Hugging Face hub cache.
  A host venv must have its interpreter target and libraries available inside
  the sandbox. A system Python symlink can point to a different version there.
  Use managed Pythons and check both workers with doctor.
- **Outputs** — Use the document portal or grant a specific folder with
  `flatpak run --filesystem="$HOME/Videos/Season01" io.github.dumbgoy88.Kotowanko`
  for sidecar writes. Only grant write access where you want exports.
- **Models and settings** — Flatpak has separate XDG directories under
  `~/.var/app/io.github.dumbgoy88.Kotowanko/`. Put the dictionary under
  `data/kotowanko/dicts/`. Import the runtime again using the sandbox CLI.
  Grant external model directories read-only with e.g.
  `flatpak override --user --filesystem="$HOME/Models:ro" io.github.dumbgoy88.Kotowanko`.
  A runtime compiled for a newer host may require rebuilding against the SDK.
- **GPU and network** — `--device=dri` permits graphics acceleration. Network
  sharing is off by default. For optional AniList lookup only, launch with
  `flatpak run --share=network io.github.dumbgoy88.Kotowanko`. This enables
  networking for the whole process, without a domain filter. Stage downloads
  outside the sandbox. A host loopback server is separate from the sandbox's
  private loopback, so prefer an imported runtime.

Remove the installed app with `flatpak uninstall --user io.github.dumbgoy88.Kotowanko`.
Back up projects before deleting sandbox data.

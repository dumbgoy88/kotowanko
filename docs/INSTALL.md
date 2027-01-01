# Install Kotowanko on Linux

The source install gives you both the desktop app and CLI. The
[AppImage](PACKAGING.md) replaces the app environment only. Both need the
same external workers and models for automatic subtitles.

For the most accurate Japanese, also run `kotowanko models install haas-ja` (0.6 GiB) once
the Whisper environment of step 3 is ready: Kotowanko then recognises with Haas-ja by itself.

For English subtitles follow all steps, skipping optional Whisper weights
unless you want the Accurate preset or, without Haas-ja, the automatic recheck (it also needs the
anime-whisper pack: `kotowanko models install anime-whisper`). For Japanese alone skip the
translator. To review imported subtitles you can start after step 2.

## 1. Install system tools

These commands work in fish and bash. Choose your distribution. Use a desktop
session with working OpenGL and your GPU's drivers. Fish is optional except
for the setup helper. FFmpeg must include ffprobe and the codecs you need.

**Arch / CachyOS**

```fish
sudo pacman -S --needed git uv ffmpeg mpv noto-fonts-cjk noto-fonts-emoji fish
```

**Debian 12+ / Ubuntu 24.04+**

```fish
sudo apt update
sudo apt install git curl ffmpeg mpv libmpv2 fonts-noto-cjk fonts-noto-color-emoji libxcb-cursor0 libxkbcommon-x11-0 fish
```

**Fedora**

```fish
sudo dnf install git curl ffmpeg-free mpv mpv-libs google-noto-sans-cjk-fonts google-noto-color-emoji-fonts xcb-util-cursor libxkbcommon-x11 fish
```

Optional: **yt-dlp** makes karaoke videos from YouTube links. On Arch / CachyOS: `sudo pacman -S yt-dlp deno`. Elsewhere
the packaged version is often too old for YouTube: install [Deno](https://deno.com), then
`uv tool install "yt-dlp[default]"`.

Fedora's free codec set can be limited. Check your media with `ffprobe`.
If you don't have [uv](https://docs.astral.sh/uv/), download and inspect
Astral's installer, then run it and reopen your terminal.

```fish
curl -LsSf https://astral.sh/uv/install.sh -o uv-install.sh
less uv-install.sh
sh uv-install.sh
uv --version
```

## 2. Install the app

Use managed Python (the app requires 3.12 or newer). All downloads in this
guide happen when you run the corresponding commands. The app doesn't fetch
missing weights during a job.

```fish
git clone https://github.com/dumbgoy88/kotowanko.git
cd kotowanko
uv python install 3.13 3.12
uv venv --managed-python --python 3.13 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/kotowanko --version
```

Activate the app for the remaining examples with `source .venv/bin/activate.fish`
in fish or `source .venv/bin/activate` in bash. Alternatively, use
`./scripts/kotowanko` and `./scripts/kotowanko-gui` from the checkout.

For an application menu entry run `./scripts/setup.fish --desktop` **after**
creating the managed venv. The helper reuses it, adds development dependencies
and prints dictionary information. It writes a launcher pointing to the checkout
under `~/.local/share/applications`. Rerun it if you move the checkout.

## 3. Install two isolated workers

Use these default paths if unused. If you already have environments there,
check them first or choose fresh paths and configure them below. Keep the
app environment active. The two workers run as separate processes.

```fish
uv venv --managed-python --python 3.12 ~/.venvs/whisper
uv pip install --python ~/.venvs/whisper/bin/python faster-whisper==1.2.1 huggingface_hub
uv venv --managed-python --python 3.12 ~/.venvs/reazonspeech
uv pip install --python ~/.venvs/reazonspeech/bin/python numpy sherpa-onnx==2.0.4 \
  'reazonspeech-k2-asr @ git+https://github.com/reazon-research/ReazonSpeech.git@2d4d4762e7ee294ac8e47a177ac2e9b0e8d0d43f#subdirectory=pkg/k2-asr'
```

ReazonSpeech needs its Python audio helpers as well as sherpa-onnx. It uses
Silero voice detection from faster-whisper, so install the Whisper environment
even if you skip Whisper weights. Workers run with `HF_HUB_OFFLINE=1`.

Defaults below are automatic. For custom locations merge the relevant keys
into `~/.config/kotowanko/config.json` without replacing existing settings.

```json
{
  "workers": {
    "faster-whisper": {"python": "~/.venvs/whisper/bin/python"},
    "reazonspeech-k2": {"python": "~/.venvs/reazonspeech/bin/python"}
  },
  "hf_cache": "~/.cache/huggingface/hub",
  "model_dirs": []
}
```

## 4. Download recognition weights

The following commands use Hugging Face's CLI. Keep its cache at the default
or set `hf_cache` to the actual hub directory. The app checks the newest
snapshot. For the **Make subtitles** and `subtitle` defaults, download the
[Reazon Research float32 files](https://huggingface.co/reazon-research/reazonspeech-k2-v2)
(0.57 GiB installed, Apache-2.0).

```fish
~/.venvs/whisper/bin/hf download reazon-research/reazonspeech-k2-v2 \
  encoder-epoch-99-avg-1.onnx decoder-epoch-99-avg-1.onnx joiner-epoch-99-avg-1.onnx tokens.txt
```

**Optional** — [Systran large-v3](https://huggingface.co/Systran/faster-whisper-large-v3)
for Accurate or Balanced (2.88 GiB) and [small](https://huggingface.co/Systran/faster-whisper-small)
for Zoomies (0.45 GiB) use MIT-licensed Whisper weights converted to CTranslate2.

```fish
~/.venvs/whisper/bin/hf download Systran/faster-whisper-large-v3
~/.venvs/whisper/bin/hf download Systran/faster-whisper-small
kotowanko models list
```

Expect `reazon:k2-v2` and whichever of `fw:large-v3` and `fw:small` you chose.
Extra `model_dirs` are for CTranslate2 directories containing `model.bin`
and `config.json`. Use the hub cache layout for ReazonSpeech.

**Optional, for anime accuracy**: each pack shows its source, size and license
before it downloads.

```fish
kotowanko models install separation    # voices apart from music first (Spleeter)
kotowanko models install haas-ja       # the most accurate recogniser measured, used by default once installed (0.6 GiB)
kotowanko models install anime-whisper # the automatic recheck, with large-v3 (1.4 GiB, MIT)
kotowanko models install ten-vad       # second listen's voice detector (324 KiB)
```

TEN VAD is Apache-2.0 with extra conditions from Agora (not to be used to
compete with Agora's offerings). Kotowanko does not ship it, and uses it only
when you install it. Powered by ten-vad.

## 5. Enable readings and name discovery

The first command previews the download and can exit with code 2 while
awaiting consent. The second downloads [NINJAL UniDic 3.1.0 via the unidic-py mirror](https://cotonoha-dic.s3-ap-northeast-1.amazonaws.com/unidic-3.1.0.zip)
(502 MiB archive, about 775 MiB installed, plus temporary extraction space).
The distributor's `licenses/COPYING` offers BSD, LGPL or GPL.

```fish
kotowanko models get-unidic
kotowanko models get-unidic --yes
kotowanko romanize --text '海に行こうよ。'
```

The default dictionary is `~/.local/share/kotowanko/dicts/unidic-3.1.0`.

## 6. Set up English translation

Review the [Preferred Networks model card and license](https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF)
before downloading. PLaMo Community License terms apply, including conditions
on commercial use. The tested Q4_K_M file takes 4.92 GiB. Use a permanent
location because registration stores the path.

```fish
mkdir -p ~/Models
~/.venvs/whisper/bin/hf download pfnet/plamo-3-translate-8b-GGUF \
  plamo-3-translate-8b-Q4_K_M.gguf --local-dir ~/Models
```

Use a trusted Linux llama.cpp build with the **plamo3** architecture and
tokenizer. The [tested runtime](../BENCHMARKS.md) came from Koharu's Vulkan
build `8c2c4c3`. Upstream build 10931 rejected this tokenizer. If using a
compatible source checkout, install CMake, a C++ compiler, Vulkan headers,
loader and shader compiler first. From that checkout a typical build is

```fish
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --target llama-server --parallel
```

Use the resulting `build/bin` or an existing Koharu `bin` directory containing
`llama-server` and its shared libraries. Substitute that directory below.
Import copies the runtime into XDG data and replaces any previous import with
the same name. It leaves the source alone.

```fish
kotowanko models import-runtime ~/Koharu/bin --name llama.cpp-plamo
kotowanko models add-translator plamo-3-translate \
  --gguf ~/Models/plamo-3-translate-8b-Q4_K_M.gguf \
  --format plamo --runtime llama.cpp-plamo --license 'PLaMo Community License' --default
kotowanko models translators
```

Alternatively register an already running loopback OpenAI-compatible server
with `kotowanko models add-translator local --url http://127.0.0.1:8080 --remote-model MODEL --default`.
Use the server's model name. This defaults to the JSON batch format.

## 7. Verify and launch

```fish
kotowanko doctor
echo '海に行こうよ。' | kotowanko translate - --target en
kotowanko-gui
```

Doctor checks tools, worker interpreters, dictionary and detected weights,
then runs recognition on a synthetic tone. This checks loading and execution,
not transcription quality. Use `doctor --json --no-inference` for discovery
only. Translation loads separately on the first request. For errors see
[Troubleshooting](../TROUBLESHOOTING.md). For batch examples see the
[quick start](../README.md#first-subtitles).

## Uninstall

Close the GUI and deactivate the environment with `deactivate`. Remove the
checkout's `.venv` and the checkout if no longer needed, or delete the
AppImage. Remove `~/.local/share/applications/kotowanko.desktop` if installed.
Delete the two worker environments only if they are dedicated to Kotowanko.
Shared Hugging Face caches, managed Pythons and GGUFs may serve other apps.

Keep or back up projects and glossaries before removing any app data.
Under the default XDG locations, settings, cache, data and state are in
`~/.config/kotowanko`, `~/.cache/kotowanko`, `~/.local/share/kotowanko` and
`~/.local/state/kotowanko`. Exports stay where you saved them.

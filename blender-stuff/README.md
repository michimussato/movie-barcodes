<!-- TOC -->
* [Movie Night - Blender Stuff](#movie-night---blender-stuff)
* [Shell](#shell)
* [Loom](#loom)
  * [Preferences](#preferences)
  * [Script](#script)
* [Blender Python API](#blender-python-api)
  * [Load `.blend` File](#load-blend-file)
* [Command Line Render](#command-line-render)
  * [With `--python-expr `](#with---python-expr-expr)
  * [With `--python `](#with---python-file)
  * [Blender as a Review Player](#blender-as-a-review-player)
  * [Render Settings](#render-settings)
  * [File Output Nodes](#file-output-nodes)
* [Known Issues](#known-issues)
* [Deadline](#deadline)
  * [Submit Job](#submit-job)
  * [Other helpful Command Examples](#other-helpful-command-examples)
    * [Query all Jobs](#query-all-jobs)
    * [Query Job by JobID](#query-job-by-jobid)
* [To Clean-Up](#to-clean-up)
* [Example: Submit Job to Deadline](#example-submit-job-to-deadline)
  * [Payload](#payload)
  * [Headers](#headers)
  * [Raw Request](#raw-request)
  * [Response](#response)
  * [Curl](#curl)
<!-- TOC -->

---

# Movie Night - Blender Stuff

Resources:
- [Stack Overflow - How can i find the python triggered by the GUI?](https://blender.stackexchange.com/a/164008)
- [Python API Documentation (4.4.x)](https://docs.blender.org/api/4.4/)

Enable Python Tooltips
- Preferences -> Interface
  - [x] Developer Extrase
  - [x] Python Tooltips

Blender Context Menu:
- Copy Data Path: `Shift` + `Ctrl` + `C`
- Copy Full Data Path: `Shift` + `Ctrl` + `Alt` + `C`

Target Image Nodes:
- `bpy.data.images["AYON_SCREENSHOT.GENERIC"]`
- `bpy.data.images["AYON_BARCODE.GENERIC"]`
- `bpy.data.images["AYON_POSTER.GENERIC"]`
- `bpy.data.images["AYON_DATE.GENERIC"]`

Target attribute:
- `filepath`

# Shell

```shell
nix develop github:michimussato/flake-prod#blender-4-4-3-devshell --command fhs
```

# Loom

## Preferences

Render -> Loom -> Loom Preferences

## Script

Default Script output path:
- `/home/michael/.local/share/AYON/addons/blender_1.1.9/ayon_blender/blender_addon/loom-render-temp.sh`

> [!TIP]
> 
> For reference:
> 
> ```shell
> #! /bin/sh
> export BLENDER_USER_SCRIPTS="/home/michael/.local/share/AYON/addons/blender_1.1.9/ayon_blender/blender_addon"
> "/data/share/tools/blender-4.4.3-linux-x64/blender" -b "/data/share/projects/ayon/MovieNight/shot/work/rendering/MoN_shot_rendering_v010_4-4-3.blend" --python-expr "import bpy;bpy.ops.render.image_sequence(frames='1001-1059', isolate_numbers=False,render_silent=True, digits=4, render_preset='EMPTY')" -t 8
> read -n1 -r -p "Press any key to continue..." key
> exit
> ```

# Blender Python API

## Load `.blend` File

```shell
MOVIE_NIGHT_BLEND_FILE="/data/share/projects/ayon/MovieNight/shot/work/rendering/MoN_shot_rendering_v034_4-4-3.blend"
```

> [!TIP]
>
> **Application Handlers**
>
> Reference:
> - [Persistent Handler](https://docs.blender.org/api/4.4/bpy.app.handlers.html#persistent-handler-example)
> 
> ```python
> import bpy
> from bpy.app.handlers import persistent
> 
> 
> @persistent
> def load_handler(dummy):
>     print("Load Handler:", bpy.data.filepath)
> 
> 
> bpy.app.handlers.load_post.append(load_handler)
> ```

# Command Line Render

```python
import bpy

bpy.ops.render.image_sequence(
    frames='1001-1059', 
    isolate_numbers=False,
    render_silent=True, 
    digits=4, 
    render_preset='EMPTY',
)
```

## With `--python-expr <expr>`

> [!IMPORTANT]
>
> This is just for reference.
> We actually use [`--python <file>`](#with---python-file).

```shell
export TMUX_SESSION="MoN_shot_rendering_v034_4-4-3"
export BLENDER_USER_SCRIPTS="/home/michael/.local/share/AYON/addons/blender_1.1.9/ayon_blender/blender_addon"
export MOVIE_NIGHT_BLEND_FILE="/data/share/projects/ayon/MovieNight/shot/work/rendering/${TMUX_SESSION}.blend"

export AYON_SCREENSHOT="/data/share/projects/ayon/MovieNight/shot/publish/texture/textureBadSantaScreenshot/hero/MoN_shot_textureBadSantaScreenshot_hero.jpg"
export AYON_DATE="/data/share/projects/ayon/MovieNight/shot/publish/texture/textureBadSantaDate/hero/MoN_shot_textureBadSantaDate_hero.png"
export AYON_BARCODE="/data/share/projects/ayon/MovieNight/shot/publish/texture/textureBadSantaBarcode/hero/MoN_shot_textureBadSantaBarcode_hero.png"
export AYON_POSTER="/data/share/projects/ayon/MovieNight/shot/publish/texture/textureBadSantaPoster/hero/MoN_shot_textureBadSantaPoster_hero.jpg"

tmux new -d -s ${TMUX_SESSION} 'nix develop github:michimussato/flake-prod#blender-4-4-3-devshell --command fhs'
tmux a -t ${TMUX_SESSION}

blender \
    --background \
    ${MOVIE_NIGHT_BLEND_FILE} \
    --python-expr "import bpy; bpy.ops.render.image_sequence(frames='1001-1059', isolate_numbers=False, render_silent=True, digits=4, render_preset='EMPTY')" \
    --threads 8 \
    2>&1 | tee "/data/share/projects/ayon/MovieNight/shot/work/rendering/render/${TMUX_SESSION}_render.log"
```

## With `--python <file>`

```shell
export PY_TMP=$(mktemp --tmpdir="/data/share/projects/ayon/MovieNight/shot/work/rendering/.loom/" --suffix=".py")

tee "${PY_TMP}" < "/home/michael/git/repos/MovieNight/movie-barcodes/blender-stuff/blender.py" | bat --paging=never --file-name "${PY_TMP}" --language Python -

echo "${PY_TMP}"
```

Set `MOVIE_NIGHT_PROJECT`

Examples:
- `"TheWolfOfWallStreet"`
- `"BadSanta"`

```shell
# Texture Sets must be published on to Ayon
# Only 'hero' versions can be used

export MOVIE_NIGHT_PROJECT="TheWolfOfWallStreet"
```

```shell
export MOVIE_NIGHT_BLEND_FILE="/data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend"

# This is needed for the Loom Addon:
#  - [ ] move to globally accessible location (/data)
export BLENDER_USER_SCRIPTS="/home/michael/.local/share/AYON/addons/blender_1.1.9/ayon_blender/blender_addon"

export FRAMES="1001-1059"

export AYON_SCREENSHOT="/data/share/projects/ayon/MovieNight/shot/publish/texture/texture${MOVIE_NIGHT_PROJECT}Screenshot/hero/MoN_shot_texture${MOVIE_NIGHT_PROJECT}Screenshot_hero.jpg"
export AYON_DATE="/data/share/projects/ayon/MovieNight/shot/publish/texture/texture${MOVIE_NIGHT_PROJECT}Date/hero/MoN_shot_texture${MOVIE_NIGHT_PROJECT}Date_hero.png"
export AYON_BARCODE="/data/share/projects/ayon/MovieNight/shot/publish/texture/texture${MOVIE_NIGHT_PROJECT}Barcode/hero/MoN_shot_texture${MOVIE_NIGHT_PROJECT}Barcode_hero.png"
export AYON_POSTER="/data/share/projects/ayon/MovieNight/shot/publish/texture/texture${MOVIE_NIGHT_PROJECT}Poster/hero/MoN_shot_texture${MOVIE_NIGHT_PROJECT}Poster_hero.jpg"

# Note:
# The output is not versioned
export RENDER_ROOT="/data/share/projects/ayon/MovieNight/shot/work/rendering/render/${MOVIE_NIGHT_PROJECT}_test_2"
export RENDER_LOG="${RENDER_ROOT}/render.log"


PYTHONPATH="${PYTHONPATH:+:PYTHONPATH}/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/vendor/python:/data/share/tools/AYON-deps/addons/aftereffects_0.3.7:/data/share/tools/AYON-deps/addons/applications_1.4.6:/data/share/tools/AYON-deps/addons/ayon_ocio_1.2.2:/data/share/tools/AYON-deps/addons/ayon_third_party_1.4.0:/data/share/tools/AYON-deps/addons/blender_1.1.9:/data/share/tools/AYON-deps/addons/celaction_0.2.5:/data/share/tools/AYON-deps/addons/cinema4d_0.2.0:/data/share/tools/AYON-deps/addons/clockify_0.2.2:/data/share/tools/AYON-deps/addons/core_1.9.12:/data/share/tools/AYON-deps/addons/deadline_0.7.3:/data/share/tools/AYON-deps/addons/equalizer_0.2.1:/data/share/tools/AYON-deps/addons/flame_1.4.3:/data/share/tools/AYON-deps/addons/fusion_0.4.2:/data/share/tools/AYON-deps/addons/harmony_0.5.4:/data/share/tools/AYON-deps/addons/hiero_0.6.3:/data/share/tools/AYON-deps/addons/houdini_0.10.7:/data/share/tools/AYON-deps/addons/kitsu_1.2.7:/data/share/tools/AYON-deps/addons/marvelous_designer_1.1.3:/data/share/tools/AYON-deps/addons/max_0.5.1:/data/share/tools/AYON-deps/addons/maya_0.6.12:/data/share/tools/AYON-deps/addons/mocha_1.1.0:/data/share/tools/AYON-deps/addons/motionbuilder_0.2.1:/data/share/tools/AYON-deps/addons/nuke_0.4.15:/data/share/tools/AYON-deps/addons/openrv_1.2.3:/data/share/tools/AYON-deps/addons/photoshop_0.4.7:/data/share/tools/AYON-deps/addons/premiere_0.2.3:/data/share/tools/AYON-deps/addons/resolve_0.6.3:/data/share/tools/AYON-deps/addons/silhouette_0.2.2:/data/share/tools/AYON-deps/addons/sitesync_1.3.2:/data/share/tools/AYON-deps/addons/slack_1.3.1:/data/share/tools/AYON-deps/addons/substancedesigner_0.2.1:/data/share/tools/AYON-deps/addons/substancepainter_0.3.6:/data/share/tools/AYON-deps/addons/timers_manager_0.2.0:/data/share/tools/AYON-deps/addons/traypublisher_0.4.5:/data/share/tools/AYON-deps/addons/tvpaint_0.4.3:/data/share/tools/AYON-deps/addons/unreal_0.4.0:/data/share/tools/AYON-deps/addons/zbrush_0.4.1:/data/share/tools/AYON-deps/dependency_packages/ayon_2609041250_linux-rocky9.zip/dependencies"
PYTHONPATH="/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH
# Traceback (most recent call last):
#   File "/data/share/tools/AYON-deps/addons/blender_1.1.9/ayon_blender/blender_addon/startup/init.py", line 2, in <module>
#     from ayon_core.pipeline import install_host
#   File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/pipeline/__init__.py", line 8, in <module>
#     from .anatomy import Anatomy
#   File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/pipeline/anatomy/__init__.py", line 1, in <module>
#     from .exceptions import (
#   File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/pipeline/anatomy/exceptions.py", line 1, in <module>
#     from ayon_core.lib.path_templates import TemplateUnsolved
#   File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/lib/__init__.py", line 8, in <module>
#     from .local_settings import (
#   File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/lib/local_settings.py", line 15, in <module>
#     import platformdirs
# ModuleNotFoundError: No module named 'platformdirs'
# 
# The above exception was the direct cause of the following exception:
# 
# Traceback (most recent call last):
#   File "/data/share/tools/blender-4.4.3-linux-x64/4.4/scripts/modules/bpy/utils/__init__.py", line 142, in _test_import
#     mod = __import__(module_name)
#           ^^^^^^^^^^^^^^^^^^^^^^^
#   File "/data/share/tools/AYON-deps/addons/blender_1.1.9/ayon_blender/blender_addon/startup/init.py", line 5, in <module>
#     raise ModuleNotFoundError(
# ModuleNotFoundError: No module named 'platformdirs'. This usually happens if Blender is launched without the --python-use-system-env argument. Make sure you have the Blender application 'Arguments' configured correctly so that Blender has access to the launched context's PYTHONPATH.

# Create and start `tmux` session
tmux new -d -s "${MOVIE_NIGHT_PROJECT}" 'nix develop github:michimussato/flake-prod#blender-4-4-3-devshell --command fhs'
tmux a -t "${MOVIE_NIGHT_PROJECT}"


set -x

mkdir -p $(dirname "${RENDER_LOG}")

env | tee "${RENDER_LOG}"

file "${AYON_SCREENSHOT}" | tee --append "${RENDER_LOG}"
file "${AYON_DATE}" | tee --append "${RENDER_LOG}"
file "${AYON_BARCODE}" | tee --append "${RENDER_LOG}"
file "${AYON_POSTER}" | tee --append "${RENDER_LOG}"

blender \
    --background \
    "${MOVIE_NIGHT_BLEND_FILE}" \
    --python "${PY_TMP}" \
    --threads 8 \
    2>&1 | tee --append "${RENDER_LOG}"

set +x
```

Todo:
- [x] possibly set `--render-output <output_dir>` via commandline manually
- [ ] possibly set frame range via commandline manually

```
# Argument Order:
#         Arguments are executed in the order they are given. eg:
#         # blender --background test.blend --render-frame 1 --render-output "/tmp"
#         ...will not render to '/tmp' because '--render-frame 1' renders before the output path is set.
#         # blender --background --render-output /tmp test.blend --render-frame 1
#         ...will not render to '/tmp' because loading the blend-file overwrites the render output that was set.
#         # blender --background test.blend --render-output /tmp --render-frame 1
#         ...works as expected.
```

## Blender as a Review Player

Reference:
- [Animation Player](https://docs.blender.org/manual/en/4.4/render/output/animation_player.html)

```shell
nix develop github:michimussato/flake-prod#blender-4-4-3-devshell --command fhs
blender \
    -a \
    -f 24 1.0 \
    -j 1 \
    -s 1001 \
    -e 1059 \
    /data/share/projects/ayon/MovieNight/shot/work/rendering/render/MoN_shot_rendering_v034_4-4-3/Poster/Image{1001..1059}.png
```

## Render Settings

| Field       | Data Path                              | Default Value |   |
|-------------|----------------------------------------|---------------|---|
| Frame Start | `bpy.data.scenes["Scene"].frame_start` | `1001`        |   |
| Frame End   | `bpy.data.scenes["Scene"].frame_end`   | `1059`        |   |
|             |                                        |               |   |


## File Output Nodes

Render Out
- Key: `bpy.data.scenes["Scene"].render.filepath`
- Value: `//render/$BLEND/LineArt/api_022-01_192_0001.exr`

AnD
- Key: `bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.AND"].base_path`
- Value: `//render/$BLEND/AnD/`

Poster 
- Key: `bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.POSTER"].base_path` 
- Value: `//render/$BLEND/Poster/`

---

# Known Issues

Blender is calling
`~/.local/share/AYON/addons/blender_1.1.9/ayon_blender/blender_addon/startup/init.py`

```
Traceback (most recent call last):
  File "/data/share/tools/blender-4.4.3-linux-x64/4.4/scripts/modules/bpy/utils/__init__.py", line 142, in _test_import
    mod = __import__(module_name)
          ^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/michael/.local/share/AYON/addons/blender_1.1.9/ayon_blender/blender_addon/startup/init.py", line 5, in <module>
    raise ModuleNotFoundError(
ModuleNotFoundError: No module named 'ayon_core'. This usually happens if Blender is launched without the --python-use-system-env argument. Make sure you have the Blender application 'Arguments' configured correctly so that Blender has access to the launched context's PYTHONPATH.
```

If `ayon_core` is not available in `PYTHONPATH` we get 
this error.

```
+ command blender --python-use-system-env --enable-autoexec --verbose 4 --debug --debug-cycles --debug-ffmpeg --background /data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend --python /tmp/tmp.oRUjBll9bW.py --threads 8
Traceback (most recent call last):
  File "/home/michael/.local/share/AYON/addons/blender_1.1.9/ayon_blender/blender_addon/startup/init.py", line 2, in <module>
    from ayon_core.pipeline import install_host
ModuleNotFoundError: No module named 'ayon_core'

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/data/share/tools/blender-4.4.3-linux-x64/4.4/scripts/modules/bpy/utils/__init__.py", line 142, in _test_import
    mod = __import__(module_name)
          ^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/michael/.local/share/AYON/addons/blender_1.1.9/ayon_blender/blender_addon/startup/init.py", line 5, in <module>
    raise ModuleNotFoundError(
ModuleNotFoundError: No module named 'ayon_core'. This usually happens if Blender is launched without the --python-use-system-env argument. Make sure you have the Blender application 'Arguments' configured correctly so that Blender has access to the launched context's PYTHONPATH.
```

```
Traceback (most recent call last):
  File "/data/share/tools/AYON-deps/addons/blender_1.1.9/ayon_blender/blender_addon/startup/init.py", line 2, in <module>
    from ayon_core.pipeline import install_host
  File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/pipeline/__init__.py", line 8, in <module>
    from .anatomy import Anatomy
  File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/pipeline/anatomy/__init__.py", line 1, in <module>
    from .exceptions import (
  File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/pipeline/anatomy/exceptions.py", line 1, in <module>
    from ayon_core.lib.path_templates import TemplateUnsolved
  File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/lib/__init__.py", line 8, in <module>
    from .local_settings import (
  File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/lib/local_settings.py", line 15, in <module>
    import platformdirs
ModuleNotFoundError: No module named 'platformdirs'

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/data/share/tools/blender-4.4.3-linux-x64/4.4/scripts/modules/bpy/utils/__init__.py", line 142, in _test_import
    mod = __import__(module_name)
          ^^^^^^^^^^^^^^^^^^^^^^^
  File "/data/share/tools/AYON-deps/addons/blender_1.1.9/ayon_blender/blender_addon/startup/init.py", line 5, in <module>
    raise ModuleNotFoundError(
ModuleNotFoundError: No module named 'platformdirs'. This usually happens if Blender is launched without the --python-use-system-env argument. Make sure you have the Blender application 'Arguments' configured correctly so that Blender has access to the launched context's PYTHONPATH.
```

# Deadline

## Submit Job

Todo:
- [ ] investigate `CommandLine` Plugin
- [ ] investigate `CommandScript` Plugin
- [ ] investigate `Python` Plugin

### Main Job

- [Output](https://docs.thinkboxsoftware.com/products/deadline/latest/1_User%20Manual/manual/manual-submission.html#output)

```shell
curl \
    --json @/home/michael/git/repos/MovieNight/movie-barcodes/blender-stuff/deadline_job_info.json \
    http://miniboss.meemoo.lan:8899/api/jobs | jq
```

Deadline Webserver via Pangolin
- SSO enabled (https://pangolin.meemoo.ch/meemoo/settings/resources/public/hateful-slowworm/authentication)
  - Basic Header Auth
    - `deadline-webserver`
    - `asdf1234fdsa`
    - user -u `user:password`
    - or -H (`echo -n "deadline-webserver:asdf1234fdsa" | base64`)
      - `ZGVhZGxpbmUtd2Vic2VydmVyOmFzZGYxMjM0ZmRzYQ==`
- No extra rules (https://pangolin.meemoo.ch/meemoo/settings/resources/public/hateful-slowworm/rules)
- Can we use `Require Authentication` in Deadline Webservice Settings?

```shell
# WORKING
curl \
    --user "deadline-webserver:asdf1234fdsa" \
    --json @/home/michael/git/repos/MovieNight/movie-barcodes/blender-stuff/deadline_job_info.json \
    https://deadline-webservice.pangolin.meemoo.ch/api/jobs | jq
```

```shell
# NOT (yet) WORKING
curl \
    --header "ZGVhZGxpbmUtd2Vic2VydmVyOmFzZGYxMjM0ZmRzYQ==" \
    --json @/home/michael/git/repos/MovieNight/movie-barcodes/blender-stuff/deadline_job_info.json \
    https://deadline-webservice.pangolin.meemoo.ch/api/jobs | jq
```

For older versions of `curl`:

```shell
curl \
    -X POST \
    http://miniboss.meemoo.lan:8899/api/jobs \
    -H "Content-Type: application/json" \
    -H "Accept-Charset: UTF-8" \
    -d @/home/michael/git/repos/MovieNight/movie-barcodes/blender-stuff/deadline_job_info.json | jq
```    

Low samples with denoise can take forever

### Children

Ref: https://dagster.openstudiolandscapes.meemoo.ch/asset-groups

Child needs:
- parent JobID `"_id": "6b0af22c1953545025e28541"`

Child JobInfo can then specify:
- `"JobDependencies": "6b0af22c1953545025e28541"`
- `"JobDependencyPercentage": 100`

Child PluginInfo:
- ```
  "PluginInfo": {
    "Arguments": "-c \"oiiotool -i '/data/share/AWSPortalRoot1/out/Test Production/Shot/SH030/Rendering/148/raw/MoN_shot_rendering_v044_4-4-3.<STARTFRAME%4>.exr' --create-dir -o '/data/share/AWSPortalRoot1/out/Test Production/Shot/SH030/Rendering/148/oiio/oiio_png/MoN_shot_rendering_v044_4-4-3.<STARTFRAME%4>.png'\"",
    "Executable": "/usr/bin/ffmpeg"
  }
  ```
  
We have `ffmpeg` on `minions`
```
root@minion01:/opt/Thinkbox# ffmpeg -version
ffmpeg version 4.3.9-0+deb11u2 Copyright (c) 2000-2025 the FFmpeg developers
built with gcc 10 (Debian 10.2.1-6)
configuration: --prefix=/usr --extra-version=0+deb11u2 --toolchain=hardened --libdir=/usr/lib/x86_64-linux-gnu --incdir=/usr/include/x86_64-linux-gnu --arch=amd64 --enable-gpl --disable-stripping --enable-avresample --disable-filter=resample --enable-gnutls --enable-ladspa --enable-libaom --enable-libass --enable-libbluray --enable-libbs2b --enable-libcaca --enable-libcdio --enable-libcodec2 --enable-libdav1d --enable-libflite --enable-libfontconfig --enable-libfreetype --enable-libfribidi --enable-libgme --enable-libgsm --enable-libjack --enable-libmp3lame --enable-libmysofa --enable-libopenjpeg --enable-libopenmpt --enable-libopus --enable-libpulse --enable-librabbitmq --enable-librsvg --enable-librubberband --enable-libshine --enable-libsnappy --enable-libsoxr --enable-libspeex --enable-libsrt --enable-libssh --enable-libtheora --enable-libtwolame --enable-libvidstab --enable-libvorbis --enable-libvpx --enable-libwavpack --enable-libwebp --enable-libx265 --enable-libxml2 --enable-libxvid --enable-libzmq --enable-libzvbi --enable-lv2 --enable-omx --enable-openal --enable-opencl --enable-opengl --enable-sdl2 --enable-pocketsphinx --enable-libmfx --enable-libdc1394 --enable-libdrm --enable-libiec61883 --enable-chromaprint --enable-frei0r --enable-libx264 --enable-shared
libavutil      56. 51.100 / 56. 51.100
libavcodec     58. 91.100 / 58. 91.100
libavformat    58. 45.100 / 58. 45.100
libavdevice    58. 10.100 / 58. 10.100
libavfilter     7. 85.100 /  7. 85.100
libavresample   4.  0.  0 /  4.  0.  0
libswscale      5.  7.100 /  5.  7.100
libswresample   3.  7.100 /  3.  7.100
libpostproc    55.  7.100 / 55.  7.100
```

Version 4... `Option pattern_type not found.`
- https://superuser.com/a/667248
`Could find no file with path '/data/share/projects/ayon/MovieNight/shot/work/rendering/render/BadSanta_test_42/Poster/Image%04d.png' and index in the range 0-4`
- https://stackoverflow.com/a/54974914/2207196
  - `-start_number 1001`
- `no such file or director`
  - https://stackoverflow.com/questions/43571272/ffmpeg-create-output-directory-hierarchy#comment101993465_54465265
    - `-strftime 1 -strftime_mkdir 1`
    - Doesn't work with version 4
- we could leverage Nix
  - ```
    $ nix run nixpkgs#ffmpeg -- -version
    ffmpeg version 8.1.3 Copyright (c) 2000-2026 the FFmpeg developers
    ```
    - results in version 9 on minions :P
  - ```
    $ nix run nixpkgs/release-26.05#ffmpeg -- -version
    ffmpeg version 8.1.3 Copyright (c) 2000-2026 the FFmpeg developers
    ```
    - results in version 8 on minions :P
  - Testing...
    - [ ] success
    - `"Arguments": "mkdir -p $(dirname ${OUTPUT}) && nix run nixpkgs#ffmpeg -- -framerate 24 -start_number 1001 -i ${INPUT} -sws_dither a_dither -y ${OUTPUT}",`

```
root@minion01:/opt/Thinkbox# which ffmpeg
/usr/bin/ffmpeg
```

#### Render Gif

Ref: [ffmpeg to Gif (Single Pass)](../README.md#single-pass)

LAN

```shell
curl \
    --json @/home/michael/git/repos/MovieNight/movie-barcodes/blender-stuff/deadline_job_info_gif.json \
    http://miniboss.meemoo.lan:8899/api/jobs | jq
```

WAN

```shell
curl \
    --user "deadline-webserver:asdf1234fdsa" \
    --json @/home/michael/git/repos/MovieNight/movie-barcodes/blender-stuff/deadline_job_info_gif.json \
    https://deadline-webservice.pangolin.meemoo.ch/api/jobs | jq > job_response.json
```

## Other helpful Command Examples

### Query all Jobs

```shell
curl \
    -X GET \
    http://miniboss.meemoo.lan:8899/api/jobs | jq
```

### Query Job by JobID

```shell
curl \
    -X GET \
    http://miniboss.meemoo.lan:8899/api/jobs?JobID=6b1176dd9578aa36e024e4ec | jq
```

```
# on lenovo:
2026-12-05 12:51:41:  0: STDOUT: /data/share/projects/ayon/MovieNight/shot/work/rendering/render/BadSanta_test_31/Poster/Image1014.png: Permission denied
2026-12-05 12:51:41:  0: STDOUT: Error: Render error (Permission denied) cannot save: '/data/share/projects/ayon/MovieNight/shot/work/rendering/render/BadSanta_test_31/Poster/Image1014.png'
2026-12-05 12:51:41:  0: STDOUT: /data/share/projects/ayon/MovieNight/shot/work/rendering/render/BadSanta_test_31/AnD/Image1014.png: Permission denied
2026-12-05 12:51:41:  0: STDOUT: Error: Render error (Permission denied) cannot save: '/data/share/projects/ayon/MovieNight/shot/work/rendering/render/BadSanta_test_31/AnD/Image1014.png'
2026-12-05 12:51:41:  0: STDOUT: IMB_exr_begin_write: ERROR: Permission denied.
2026-12-05 12:51:41:  0: STDOUT: Time: 01:02.80 (Saving: 00:00.00)
2026-12-05 12:51:41:  0: STDOUT: Traceback (most recent call last):
2026-12-05 12:51:41:  0: STDOUT:   File "/data/share/tools/AYON-deps/addons/blender_1.1.9/ayon_blender/blender_addon/addons/loom.py", line 4214, in execute
2026-12-05 12:51:41:  0: STDOUT:     self.start_render(scn, frame_number, silent=True)
2026-12-05 12:51:41:  0: STDOUT:   File "/data/share/tools/AYON-deps/addons/blender_1.1.9/ayon_blender/blender_addon/addons/loom.py", line 4047, in start_render
2026-12-05 12:51:41:  0: STDOUT:     bpy.ops.render.render(write_still=True)
2026-12-05 12:51:41:  0: STDOUT:   File "/data/share/tools/blender-4.4.3-linux-x64/4.4/scripts/modules/bpy/ops.py", line 109, in __call__
2026-12-05 12:51:41:  0: STDOUT:     ret = _op_call(self.idname_py(), kw)
```
Check `/data/local/.openstudiolandscapes/.landscapes/2026-01-21_17-22-54__seasoned-jelly-wholesale-mixer/OpenStudioLandscapes-Deadline-10-2-Worker/docker_compose/docker-compose.yml`
[OpenStudioLandscapes_Deadline_10_2_Worker/compose](https://openstudiolandscapes.meemoo.ch/assets/OpenStudioLandscapes_Deadline_10_2_Worker/compose)

---

# To Clean-Up



Known Issues

```
mongodb-10-2.2026-01-21_17-22-54__seasoned-jelly-wholesale-mixer                           | Warning: File MONGO_INITDB_ROOT_USERNAME_FILE is deprecated. Use MONGODB_INITDB_ROOT_USERNAME_FILE instead.
mongodb-10-2.2026-01-21_17-22-54__seasoned-jelly-wholesale-mixer                           | Warning: File MONGO_INITDB_ROOT_PASSWORD_FILE is deprecated. Use MONGODB_INITDB_ROOT_PASSWORD_FILE instead.
mongodb-10-2.2026-01-21_17-22-54__seasoned-jelly-wholesale-mixer                           | Traceback (most recent call last):
mongodb-10-2.2026-01-21_17-22-54__seasoned-jelly-wholesale-mixer                           |   File "/usr/local/bin/docker-entrypoint.py", line 637, in <module>
mongodb-10-2.2026-01-21_17-22-54__seasoned-jelly-wholesale-mixer                           |     subprocess.run(get_final_command_line_args(), check=True)
mongodb-10-2.2026-01-21_17-22-54__seasoned-jelly-wholesale-mixer                           |   File "/usr/lib/python3.8/subprocess.py", line 516, in run
mongodb-10-2.2026-01-21_17-22-54__seasoned-jelly-wholesale-mixer                           |     raise CalledProcessError(retcode, process.args,
mongodb-10-2.2026-01-21_17-22-54__seasoned-jelly-wholesale-mixer                           | subprocess.CalledProcessError: Command '['/usr/bin/mongod', '--port', '21017', '--dbpath', '/data/db', '--bind_ip_all', '--noauth', '--storageEngine', 'wiredTiger', '--tlsMode', 'disabled']' returned non-zero exit status 100.
```

```shell
sudo chown -R $(id -u):$(id -g) DeadlineDatabase10
```

# Example: Submit Job to Deadline

## Payload

```json
{
  "AuxFiles": [],
  "IdOnly": false,
  "JobInfo": {
    "BatchName": "Batch: Test Production - SH030 - 0_1001-1059_0 - Rendering - MoN_shot_rendering_v044_4-4-3.blend - 148 - blender",
    "ChunkSize": 1,
    "Comment": "Movie Night Farm Test",
    "ConcurrentTasks": 1,
    "Department": "",
    "ForceReloadPlugin": true,
    "FrameDependencyOffsetEnd": 0,
    "FrameDependencyOffsetStart": 0,
    "Frames": "1001-1059x16,1001-1059x8,1001-1059x4,1001-1059x2,1001-1059x1",
    "Group": null,
    "InitialStatus": "Active",
    "IsFrameDependent": false,
    "JobDependencies": "",
    "JobDependencyPercentage": -1,
    "LimitConcurrentTasksToNumberOfCpus": true,
    "MachineName": "lenovo",
    "Name": "Test Production - SH030 - 0_1001-1059_0 - Rendering - MoN_shot_rendering_v044_4-4-3.blend - 148 - blender",
    "OnJobComplete": "Nothing",
    "Plugin": "CommandLine",
    "Pool": null,
    "Priority": 70,
    "Protected": false,
    "RequiredAssets": "",
    "ResumeOnCompleteDependencies": true,
    "ResumeOnDeletedDependencies": false,
    "ResumeOnFailedDependencies": false,
    "ScriptDependencies": "",
    "SecondaryPool": null,
    "Sequential": false,
    "SuppressEvents": false,
    "SynchronizeAllAuxiliaryFiles": false,
    "UserName": "michael"
  },
  "PluginInfo": {
    "Arguments": "--enable-autoexec --background '/data/share/projects/ayon/MovieNight/shot/work/rendering/MoN_shot_rendering_v044_4-4-3.blend' --render-output '/data/share/AWSPortalRoot1/out/Test Production/Shot/SH030/Rendering/148/raw/MoN_shot_rendering_v044_4-4-3.####.exr' --render-format EXR --engine CYCLES --frame-start <STARTFRAME> --frame-end <ENDFRAME> --threads 0 --render-anim -- --cycles-print-stats",
    "Executable": "/data/share/rez-packages/packages/blender/4.4.3/blender"
  }
}
```

## Headers

```json
{
  "Accept-Charset": "UTF-8",
  "Content-Type": "application/json"
}
```

## Raw Request

```json
{
  "auth": null,
  "cookies": null,
  "data": "{\n  \"AuxFiles\": [],\n  \"IdOnly\": false,\n  \"JobInfo\": {\n    \"BatchName\": \"Batch: Test Production - SH030 - 0_1001-1059_0 - Rendering - MoN_shot_rendering_v044_4-4-3.blend - 148 - blender\",\n    \"ChunkSize\": 1,\n    \"Comment\": \"Movie Night Farm Test\",\n    \"ConcurrentTasks\": 1,\n    \"Department\": \"\",\n    \"ForceReloadPlugin\": true,\n    \"FrameDependencyOffsetEnd\": 0,\n    \"FrameDependencyOffsetStart\": 0,\n    \"Frames\": \"1001-1059x16,1001-1059x8,1001-1059x4,1001-1059x2,1001-1059x1\",\n    \"Group\": null,\n    \"InitialStatus\": \"Active\",\n    \"IsFrameDependent\": false,\n    \"JobDependencies\": \"\",\n    \"JobDependencyPercentage\": -1,\n    \"LimitConcurrentTasksToNumberOfCpus\": true,\n    \"MachineName\": \"lenovo\",\n    \"Name\": \"Test Production - SH030 - 0_1001-1059_0 - Rendering - MoN_shot_rendering_v044_4-4-3.blend - 148 - blender\",\n    \"OnJobComplete\": \"Nothing\",\n    \"Plugin\": \"CommandLine\",\n    \"Pool\": null,\n    \"Priority\": 70,\n    \"Protected\": false,\n    \"RequiredAssets\": \"\",\n    \"ResumeOnCompleteDependencies\": true,\n    \"ResumeOnDeletedDependencies\": false,\n    \"ResumeOnFailedDependencies\": false,\n    \"ScriptDependencies\": \"\",\n    \"SecondaryPool\": null,\n    \"Sequential\": false,\n    \"SuppressEvents\": false,\n    \"SynchronizeAllAuxiliaryFiles\": false,\n    \"UserName\": \"michael\"\n  },\n  \"PluginInfo\": {\n    \"Arguments\": \"--enable-autoexec --background '/data/share/projects/ayon/MovieNight/shot/work/rendering/MoN_shot_rendering_v044_4-4-3.blend' --render-output '/data/share/AWSPortalRoot1/out/Test Production/Shot/SH030/Rendering/148/raw/MoN_shot_rendering_v044_4-4-3.####.exr' --render-format EXR --engine CYCLES --frame-start <STARTFRAME> --frame-end <ENDFRAME> --threads 0 --render-anim -- --cycles-print-stats\",\n    \"Executable\": \"/data/share/rez-packages/packages/blender/4.4.3/blender\"\n  }\n}",
  "files": [],
  "headers": {
    "Accept-Charset": "UTF-8",
    "Content-Type": "application/json"
  },
  "hooks": {
    "response": []
  },
  "json": null,
  "method": "POST",
  "params": {},
  "url": "http://miniboss.meemoo.lan:8899/api/jobs"
}
```

## Response

```json
{
  "Aux": [],
  "Bad": [],
  "ComFra": 0,
  "CompletedChunks": 0,
  "ConcurrencyToken": null,
  "DataSize": -1,
  "Date": "2026-11-28T15:24:28.345+00:00",
  "DateComp": "0001-01-01T00:00:00Z",
  "DateStart": "0001-01-01T00:00:00Z",
  "Errs": 0,
  "ExtraElements": null,
  "FailedChunks": 0,
  "IsSub": false,
  "Mach": "lenovo",
  "Main": false,
  "MainEnd": 0,
  "MainStart": 0,
  "OutDir": [],
  "OutFile": [],
  "PendingChunks": 0,
  "Plug": "CommandLine",
  "Props": {
    "AWSPortalAssetFileWhitelist": [],
    "AWSPortalAssets": [],
    "AutoTime": false,
    "AuxSync": false,
    "Batch": "Batch: Test Production - SH030 - 0_1001-1059_0 - Rendering - MoN_shot_rendering_v044_4-4-3.blend - 148 - blender",
    "Chunk": 1,
    "Cmmt": "Movie Night Farm Test",
    "Conc": 1,
    "ConcLimt": true,
    "Dep": [],
    "DepComp": true,
    "DepDel": false,
    "DepFail": false,
    "DepFrame": false,
    "DepFrameEnd": 0,
    "DepFrameStart": 0,
    "DepPer": -1.0,
    "Dept": "",
    "Env": {},
    "EnvOnly": false,
    "EventDir": "",
    "EventOI": [],
    "Ex0": "",
    "Ex1": "",
    "Ex2": "",
    "Ex3": "",
    "Ex4": "",
    "Ex5": "",
    "Ex6": "",
    "Ex7": "",
    "Ex8": "",
    "Ex9": "",
    "ExDic": {},
    "FrameTimeout": false,
    "Frames": "1001,1017,1033,1049,1009,1025,1041,1057,1005,1013,1021,1029,1037,1045,1053,1003,1007,1011,1015,1019,1023,1027,1031,1035,1039,1043,1047,1051,1055,1059,1002,1004,1006,1008,1010,1012,1014,1016,1018,1020,1022,1024,1026,1028,1030,1032,1034,1036,1038,1040,1042,1044,1046,1048,1050,1052,1054,1056,1058",
    "FriStart": "-10675199.02:48:05.4775808",
    "FriStop": "-10675199.02:48:05.4775808",
    "Grp": "none",
    "InitializePluginTime": 0,
    "Int": false,
    "IntPer": 100,
    "JobFailErr": 0,
    "JobFailOvr": false,
    "Limits": [],
    "ListedSlaves": [],
    "MachLmt": 0,
    "MachLmtProg": -1.0,
    "MaxTime": 0,
    "MinTime": 0,
    "MonStart": "-10675199.02:48:05.4775808",
    "MonStop": "-10675199.02:48:05.4775808",
    "Name": "Test Production - SH030 - 0_1001-1059_0 - Rendering - MoN_shot_rendering_v044_4-4-3.blend - 148 - blender",
    "NoBad": false,
    "NoEvnt": false,
    "NotEmail": [],
    "NotNote": "",
    "NotOvr": false,
    "NotUser": [
      "michael"
    ],
    "OnComp": 2,
    "OptIns": {},
    "OverAutoClean": false,
    "OverClean": false,
    "OverCleanDays": 0,
    "OverCleanType": 1,
    "OvrTaskEINames": false,
    "PathMap": [],
    "PlugDir": "",
    "PlugInfo": {
      "Arguments": "--enable-autoexec --background '/data/share/projects/ayon/MovieNight/shot/work/rendering/MoN_shot_rendering_v044_4-4-3.blend' --render-output '/data/share/AWSPortalRoot1/out/Test Production/Shot/SH030/Rendering/148/raw/MoN_shot_rendering_v044_4-4-3.####.exr' --render-format EXR --engine CYCLES --frame-start <STARTFRAME> --frame-end <ENDFRAME> --threads 0 --render-anim -- --cycles-print-stats",
      "Executable": "/data/share/rez-packages/packages/blender/4.4.3/blender"
    },
    "PoJobScrp": "",
    "PoTskScrp": "",
    "Pool": "none",
    "PrJobScrp": "",
    "PrTskScrp": "",
    "Pri": 70,
    "Protect": false,
    "Region": "",
    "Reload": true,
    "RemTmT": 0,
    "ReqAss": [],
    "SatStart": "-10675199.02:48:05.4775808",
    "SatStop": "-10675199.02:48:05.4775808",
    "Schd": 0,
    "SchdDate": "2026-11-28T15:24:28.3445303+00:00",
    "SchdDays": 1,
    "SchdStop": "0001-01-01T00:00:00Z",
    "ScrDep": [],
    "SecPool": "",
    "Seq": false,
    "SndEmail": false,
    "SndPopup": false,
    "SndWarn": true,
    "StartTime": 0,
    "SunStart": "-10675199.02:48:05.4775808",
    "SunStop": "-10675199.02:48:05.4775808",
    "TaskEx0": "",
    "TaskEx1": "",
    "TaskEx2": "",
    "TaskEx3": "",
    "TaskEx4": "",
    "TaskEx5": "",
    "TaskEx6": "",
    "TaskEx7": "",
    "TaskEx8": "",
    "TaskEx9": "",
    "Tasks": 59,
    "ThuStart": "-10675199.02:48:05.4775808",
    "ThuStop": "-10675199.02:48:05.4775808",
    "TimeScrpt": false,
    "Timeout": 1,
    "TskFailErr": 0,
    "TskFailOvr": false,
    "TueStart": "-10675199.02:48:05.4775808",
    "TueStop": "-10675199.02:48:05.4775808",
    "User": "michael",
    "WedStart": "-10675199.02:48:05.4775808",
    "WedStop": "-10675199.02:48:05.4775808",
    "White": false
  },
  "Purged": false,
  "QueuedChunks": 0,
  "RenderingChunks": 0,
  "SnglTskPrg": "0 %",
  "Stat": 1,
  "SuspendedChunks": 0,
  "Tile": false,
  "TileCount": 0,
  "TileFile": [],
  "TileFrame": 0,
  "TileX": 0,
  "TileY": 0,
  "_id": "6b0af22c1953545025e28541"
}
```

> [!IMPORTANT]
>
> In Deadline’s Command Line plugin, enter environment variables 
> in the job’s Environment settings; they are applied to the 
> rendering process, not parsed from the Arguments field as 
> environment assignments. Arguments are passed to the executable, 
> and shell-style variable expansion works only when 
> Execute In Shell is enabled and the selected shell supports it.
>
> - [ ] Tested and verified
> 
> Command Plugin options:
> - [Submission Options](https://docs.thinkboxsoftware.com/products/deadline/10.2/1_User%20Manual/manual/app-command-line.html#submission-options)
> - How can we set the Shell to be used?
>   > Can I use my preferred SHELL on Linux / OS X?
>   > > Yes, either declare the absolute path to the shell in the command list such as: /bin/sh args or ensure the environment variable $SHELL is set correctly at execution time.


## Curl

```shell
# cd /home/michael/git/backup_copy/repos/OpenStudioLandscapes/.features/OpenStudioLandscapes-Deadline-10-2

# exe: /bin/bash; empty if SHELL is set?
# args: /root/.nix-profile/bin/nix run...

# ExecuteInShell has no effect yet
# -> attr is called ShellExecute

# We should be able to access env var values through the args list
# only _*IF*_ ShellExecute is true

# Example: submit job to Deadline based on job_info.json

curl \
    -X POST \
    http://miniboss.meemoo.lan:8899/api/jobs \
    -H "Content-Type: application/json" \
    -H "Accept-Charset: UTF-8" \
    -d @job_info.json | jq
```

Worker disks are running full
- `/root/.nix-profile/bin/nix --option build-dir /data/local/nix-build-dir`
  - `2026-12-03 15:20:14:  0: STDOUT: error: Path "/data" is world-writable or a symlink. That's not allowed for security.`
- Disable Flamenco-Worker and OpenCue-Worker:
  - ```
    $ df -h /
    Filesystem      Size  Used Avail Use% Mounted on
    /dev/mmcblk0p2   29G   27G  319M  99% /
    ```

```
PYTHONPATH="${PYTHONPATH:+:PYTHONPATH}/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/vendor/python:/data/share/tools/AYON-deps/addons/aftereffects_0.3.7:/data/share/tools/AYON-deps/addons/applications_1.4.6:/data/share/tools/AYON-deps/addons/ayon_ocio_1.2.2:/data/share/tools/AYON-deps/addons/ayon_third_party_1.4.0:/data/share/tools/AYON-deps/addons/blender_1.1.9:/data/share/tools/AYON-deps/addons/celaction_0.2.5:/data/share/tools/AYON-deps/addons/cinema4d_0.2.0:/data/share/tools/AYON-deps/addons/clockify_0.2.2:/data/share/tools/AYON-deps/addons/core_1.9.12:/data/share/tools/AYON-deps/addons/deadline_0.7.3:/data/share/tools/AYON-deps/addons/equalizer_0.2.1:/data/share/tools/AYON-deps/addons/flame_1.4.3:/data/share/tools/AYON-deps/addons/fusion_0.4.2:/data/share/tools/AYON-deps/addons/harmony_0.5.4:/data/share/tools/AYON-deps/addons/hiero_0.6.3:/data/share/tools/AYON-deps/addons/houdini_0.10.7:/data/share/tools/AYON-deps/addons/kitsu_1.2.7:/data/share/tools/AYON-deps/addons/marvelous_designer_1.1.3:/data/share/tools/AYON-deps/addons/max_0.5.1:/data/share/tools/AYON-deps/addons/maya_0.6.12:/data/share/tools/AYON-deps/addons/mocha_1.1.0:/data/share/tools/AYON-deps/addons/motionbuilder_0.2.1:/data/share/tools/AYON-deps/addons/nuke_0.4.15:/data/share/tools/AYON-deps/addons/openrv_1.2.3:/data/share/tools/AYON-deps/addons/photoshop_0.4.7:/data/share/tools/AYON-deps/addons/premiere_0.2.3:/data/share/tools/AYON-deps/addons/resolve_0.6.3:/data/share/tools/AYON-deps/addons/silhouette_0.2.2:/data/share/tools/AYON-deps/addons/sitesync_1.3.2:/data/share/tools/AYON-deps/addons/slack_1.3.1:/data/share/tools/AYON-deps/addons/substancedesigner_0.2.1:/data/share/tools/AYON-deps/addons/substancepainter_0.3.6:/data/share/tools/AYON-deps/addons/timers_manager_0.2.0:/data/share/tools/AYON-deps/addons/traypublisher_0.4.5:/data/share/tools/AYON-deps/addons/tvpaint_0.4.3:/data/share/tools/AYON-deps/addons/unreal_0.4.0:/data/share/tools/AYON-deps/addons/zbrush_0.4.1:/data/share/tools/AYON-deps/dependency_packages/ayon_2609041250_linux-rocky9.zip/dependencies"
PYTHONPATH="/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH

set -x

blender \
    --background \
    "${MOVIE_NIGHT_BLEND_FILE}" \
    --python "${PY_TMP}"

set +x
```

We currently use the [`CommandLine`](https://docs.thinkboxsoftware.com/products/deadline/latest/1_User%20Manual/manual/app-command-line.html) plugin 
- Investigate [`CommandScript`](https://docs.thinkboxsoftware.com/products/deadline/latest/1_User%20Manual/manual/app-command-script.html) plugin
- Investigate [`Python`](https://docs.thinkboxsoftware.com/products/deadline/latest/1_User%20Manual/manual/app-python.html) plugin

Environment Variables:
- [Job Environment Variables](https://docs.thinkboxsoftware.com/products/deadline/latest/1_User%20Manual/manual/environment.html#job-environment-variables)

worker log:
```
2026-11-30 12:29:28:  0: STDOUT: warning: auto-disabling sandboxing because the prerequisite namespaces are not available and 'sandbox-fallback' is enabled; use '--no-sandbox' or specify 'sandbox = false' setting to silence this warning
```

Tests:
```shell
nix run github:michimussato/flake-prod#blender-4-4-3-app -- --background --help
nix develop github:michimussato/flake-prod#blender-4-4-3-devshell
nix --experimental-features "nix-command flakes" run github:michimussato/flake-prod#blender-4-4-3-app -- --background "/data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend" --python /data/share/projects/ayon/MovieNight/tmp.3h1RmVXC0Z.py --render-format EXR --engine CYCLES --frame-start 1001 --frame-end 1001 --threads 0 --render-anim -- --cycles-print-stats
```

```shell
export MOVIE_NIGHT_BLEND_FILE="/data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend"
export FRAMES="1001-1059"
export AYON_SCREENSHOT="/data/share/projects/ayon/MovieNight/shot/publish/texture/textureBadSantaScreenshot/hero/MoN_shot_textureBadSantaScreenshot_hero.jpg"
export AYON_DATE="/data/share/projects/ayon/MovieNight/shot/publish/texture/textureBadSantaDate/hero/MoN_shot_textureBadSantaDate_hero.png"
export AYON_BARCODE="/data/share/projects/ayon/MovieNight/shot/publish/texture/textureBadSantaBarcode/hero/MoN_shot_textureBadSantaBarcode_hero.png"
export AYON_POSTER="/data/share/projects/ayon/MovieNight/shot/publish/texture/textureBadSantaPoster/hero/MoN_shot_textureBadSantaPoster_hero.jpg"
export MOVIE_NIGHT_PROJECT="BadSanta"
export RENDER_ROOT="/data/share/projects/ayon/MovieNight/shot/work/rendering/render/BadSanta_test_17"

export PYTHONPATH="/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core:/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/vendor/python:/data/share/tools/AYON-deps/addons/aftereffects_0.3.7:/data/share/tools/AYON-deps/addons/applications_1.4.6:/data/share/tools/AYON-deps/addons/ayon_ocio_1.2.2:/data/share/tools/AYON-deps/addons/ayon_third_party_1.4.0:/data/share/tools/AYON-deps/addons/blender_1.1.9:/data/share/tools/AYON-deps/addons/celaction_0.2.5:/data/share/tools/AYON-deps/addons/cinema4d_0.2.0:/data/share/tools/AYON-deps/addons/clockify_0.2.2:/data/share/tools/AYON-deps/addons/core_1.9.12:/data/share/tools/AYON-deps/addons/deadline_0.7.3:/data/share/tools/AYON-deps/addons/equalizer_0.2.1:/data/share/tools/AYON-deps/addons/flame_1.4.3:/data/share/tools/AYON-deps/addons/fusion_0.4.2:/data/share/tools/AYON-deps/addons/harmony_0.5.4:/data/share/tools/AYON-deps/addons/hiero_0.6.3:/data/share/tools/AYON-deps/addons/houdini_0.10.7:/data/share/tools/AYON-deps/addons/kitsu_1.2.7:/data/share/tools/AYON-deps/addons/marvelous_designer_1.1.3:/data/share/tools/AYON-deps/addons/max_0.5.1:/data/share/tools/AYON-deps/addons/maya_0.6.12:/data/share/tools/AYON-deps/addons/mocha_1.1.0:/data/share/tools/AYON-deps/addons/motionbuilder_0.2.1:/data/share/tools/AYON-deps/addons/nuke_0.4.15:/data/share/tools/AYON-deps/addons/openrv_1.2.3:/data/share/tools/AYON-deps/addons/photoshop_0.4.7:/data/share/tools/AYON-deps/addons/premiere_0.2.3:/data/share/tools/AYON-deps/addons/resolve_0.6.3:/data/share/tools/AYON-deps/addons/silhouette_0.2.2:/data/share/tools/AYON-deps/addons/sitesync_1.3.2:/data/share/tools/AYON-deps/addons/slack_1.3.1:/data/share/tools/AYON-deps/addons/substancedesigner_0.2.1:/data/share/tools/AYON-deps/addons/substancepainter_0.3.6:/data/share/tools/AYON-deps/addons/timers_manager_0.2.0:/data/share/tools/AYON-deps/addons/traypublisher_0.4.5:/data/share/tools/AYON-deps/addons/tvpaint_0.4.3:/data/share/tools/AYON-deps/addons/unreal_0.4.0:/data/share/tools/AYON-deps/addons/zbrush_0.4.1:/data/share/tools/AYON-deps/dependency_packages/ayon_2609041250_linux-rocky9.zip/dependencies"

# https://wiki.nixos.org/wiki/OpenGL#cite_note-1
# hardware.graphics.enable = true;
nix run github:michimussato/flake-prod#blender-4-4-3-app -- --background "/data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend" --python /data/share/projects/ayon/MovieNight/tmp.3h1RmVXC0Z.py

nix develop github:michimussato/flake-prod#blender-4-4-3-devshell --command fhs
```

Execute in shell:
- no executable (just choose shell)
- and set arguments
```
2026-12-01 00:13:15:  0: INFO: Arguments: /usr/bin/env
2026-12-01 00:13:15:  0: INFO: Execute in Shell: True
2026-12-01 00:13:15:  0: INFO: Running as user: root
2026-12-01 00:13:15:  0: INFO: Executable: "/bin/bash"
2026-12-01 00:13:15:  0: INFO: Argument: -c "/usr/bin/env"
2026-12-01 00:13:15:  0: INFO: Full Command: "/bin/bash" -c "/usr/bin/env"
```

- Do we need a shell?
  - does not look like

```
-> it looks like we're running out of disk space!
- `-rw-------   1 root root 4294967296 Jan 16  2026 swap.img`
```

Working example
```shell
/data/share/rez-packages/packages/blender/4.4.3/blender \
--enable-autoexec --background '/data/share/projects/ayon/MovieNight/shot/work/rendering/MoN_shot_rendering_v044_4-4-3.blend' --render-output '/data/share/AWSPortalRoot1/out/Test Production/Shot/SH030/Rendering/148/raw/MoN_shot_rendering_v044_4-4-3.####.exr' --render-format EXR --engine CYCLES --frame-start 1001 --frame-end 1001 --threads 0 --render-anim -- --cycles-print-stats
```
Working example
```shell
/data/share/rez-packages/packages/blender/4.4.3/blender \
--enable-autoexec --background '/data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend' --render-output '/data/share/projects/ayon/MovieNight/shot/work/rendering/render/BadSanta_test_3/####.exr' --engine CYCLES --frame-start 1001 --frame-end 1001 --threads 0 --render-anim -- --cycles-print-stats
```

Testing in Docker

Test-Hack:
- [x] tested on `lenovo` with `docker run`
  - [x] functional
- [x] tested on `minion05` with `worker-enable` getting job from farm
  - [x] functional
```shell
# $ hostname -f
# lenovo
# $ nix-shell -p nix-info --run "nix-info -m"
#  - system: `"x86_64-linux"`
#  - host os: `Linux 7.3.4, NixOS, 26.05 (Yarara), 26.05.20261116.f684076`
#  - multi-user?: `yes`
#  - sandbox: `yes`
#  - version: `nix-env (Nix) 2.34.9`
#  - nixpkgs: `/nix/store/7a1qazqnjxksfsambziwvyjpycngmyw6-source`
# $ stat /run/opengl-driver
#   File: /run/opengl-driver -> /nix/store/8g729zv483fqk9na44yanaq2p1cq1f7n-graphics-drivers
# $ stat /run/opengl-driver-32
#   File: /run/opengl-driver-32 -> /nix/store/m2hxrqjlvfgxm1hwai2z14piwgcx14ib-graphics-drivers-32bit

NIX_GRAHICS_DRIVERS="/data/local/.openstudiolandscapes/.landscapes/.persistent/nix-graphics-drivers"
sudo mkdir -p "${NIX_GRAHICS_DRIVERS}"

sudo cp --archive --recursive --dereference $(realpath -P /run/opengl-driver) "${NIX_GRAHICS_DRIVERS}/"
ln -sfn ./$(basename $(realpath -P /run/opengl-driver)) "${NIX_GRAHICS_DRIVERS}/opengl-driver"

sudo cp --archive --recursive --dereference $(realpath -P /run/opengl-driver-32) "${NIX_GRAHICS_DRIVERS}/"
ln -sfn ./$(basename $(realpath -P /run/opengl-driver-32)) "${NIX_GRAHICS_DRIVERS}/opengl-driver-32"

OPENGL_DRIVER="$(realpath -P ${NIX_GRAHICS_DRIVERS}/opengl-driver)"
OPENGL_DRIVER_32="$(realpath -P ${NIX_GRAHICS_DRIVERS}/opengl-driver-32)"

echo "${OPENGL_DRIVER}"
echo "${OPENGL_DRIVER_32}"
```
- follow symlinks: `sudo cp --archive --recursive --dereference /run/opengl-drivers ~/.temp/run/`

```shell
# CAPS
# bwrap: Creating new namespace failed: Operation not permitted
# -> CAP_SYS_ADMIN
# bwrap: pivot_root: Operation not permitted
# -> ?

# Two approaches
# 1. mount 
#    --volume "/run/opengl-driver:/run/opengl-driver"
#    --volume "/run/opengl-driver-32:/run/opengl-driver-32"
#    from the host directly
#    - [x] tested
#      - [x] functional
#      - [ ] not functional
# 2. install OpenGL drivers (mesa or mesa-utils) inside the
#    container
#    - [x] tested
#      - [ ] functional
#      - [x] not functional
#
# Only 1.) seems to be working. This means that the 
# OpenGL drivers need to be installed on the host directly
# where the containers will be running.
docker run \
    -it \
    --rm \
    --privileged \
    --volume "${OPENGL_DRIVER}:/run/opengl-driver:ro" \
    --volume "${OPENGL_DRIVER_32}:/run/opengl-driver-32:ro" \
    --volume "/data:/data" \
    docker.io/debian:bullseye-slim

echo 'deb http://archive.debian.org/debian bullseye main' >> /etc/apt/sources.list
echo 'deb http://archive.debian.org/debian-security bullseye-security main' >> /etc/apt/sources.list
echo 'deb http://archive.debian.org/debian bullseye-updates main' >> /etc/apt/sources.list

apt -y update \
    && apt -y install \
        curl \
        xz-utils

curl --proto '=https' --tlsv1.2 -L https://nixos.org/nix/install | sh -s -- --daemon \
    && exec $SHELL

# Verify nix installation:
nix-shell -p nix-info --run "nix-info -m"
# ---- Reminders -----------------------------------------------------------------
# [ 1 ]
# Nix won't work in active shell sessions until you restart them.
# 
# [ 2 ]
# I don't support your init system yet; you may want to add nix-daemon manually.
# -> exec $SHELL

echo "experimental-features = nix-command flakes" >> /etc/nix/nix.conf
```

Render tests:
- [x] ~~[FAIL] `nix run github:michimussato/flake-prod#blender-4-4-3-app -- --background "/data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend" --python /data/share/projects/ayon/MovieNight/tmp.py`~~
- [x] ~~[FAIL] `xvfb-run nix run github:michimussato/flake-prod#blender-4-4-3-app -- --background "/data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend" --python /data/share/projects/ayon/MovieNight/tmp.py`~~
- [x] ~~[SUCCESS] `nix run github:michimussato/flake-prod#blender-4-4-3-app-xvfb -- --background "/data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend" --python /data/share/projects/ayon/MovieNight/tmp.py`~~
- [x] [SUCCESS] `nix run github:michimussato/flake-prod#blender-4-4-3-app-xvfb -- --background "/data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend" --python /data/share/projects/ayon/MovieNight/env.tmp.py`
- [ ] [RESULT] `nix run --impure github:michimussato/flake-prod#blender-4-4-3-app-xvfb -- --background "/data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend" --python /data/share/projects/ayon/MovieNight/tmp.3h1RmVXC0Z.py`

```shell
docker pull ccr.ccs.tencentyun.com/huanngzh/bpyrenderer:v1.0.0
```


Ubuntu 24 VM

```shell
sudo apt -y install curl
curl --proto '=https' --tlsv1.2 -L https://nixos.org/nix/install | sh -s -- --daemon \
    && exec $SHELL

# Needed in /etc/nix/nix.conf?
# experimental-features = nix-command flakes
# build-users-group = nixbld
# 
# -> trusted-users = @users

nix run 'github:numtide/system-manager' -- switch --flake github:michimussato/flake-prod?dir=nix-system-graphics --sudo

nix shell 'nixpkgs#mesa-demos' --command glxgears
```

Ubuntu Server

```shell
# without nix-system-graphics
nix shell 'nixpkgs#mesa-demos' 'nixpkgs#xvfb-run' --command xvfb-run glxgears
# errors with rgb

# which nix-system-graphis
# prints fps stats
```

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
    * [Env](#env)
    * [Tmux](#tmux)
    * [Render Log (Optional)](#render-log-optional)
    * [Pure command line (fhs)](#pure-command-line-fhs)
    * [Flake command (local)](#flake-command-local)
    * [Flake command (Farm)](#flake-command-farm)
      * [Current Farm Command](#current-farm-command)
    * [Check that the setting from the Python file are applied to the Render Process](#check-that-the-setting-from-the-python-file-are-applied-to-the-render-process)
  * [Blender as a Review Player](#blender-as-a-review-player)
  * [Render Settings](#render-settings)
  * [File Output Nodes](#file-output-nodes)
* [Known Issues](#known-issues)
  * [`ayon_core`](#ayon_core)
  * [`otio_burnin`](#otio_burnin)
    * [Issue](#issue)
      * [`ImportError: /data/share/tools/AYON-1.6.3-linux-rocky9/lib/select.cpython-311-x86_64-linux-gnu.so: cannot open shared object file: Operation not permitted`](#importerror-datasharetoolsayon-163-linux-rocky9libselectcpython-311-x86_64-linux-gnuso-cannot-open-shared-object-file-operation-not-permitted)
      * [`PermissionError: [Errno 1] Operation not permitted: '/data/share/tools/AYON-1.6.3-linux-rocky9/lib/library.zip'`](#permissionerror-errno-1-operation-not-permitted-datasharetoolsayon-163-linux-rocky9liblibraryzip)
    * [Reason](#reason)
    * [Fix](#fix)
* [Deadline](#deadline)
  * [Submit Job](#submit-job)
    * [Main Job](#main-job)
    * [Children](#children)
      * [Render Gif](#render-gif)
* [Example: Submit Job to Deadline](#example-submit-job-to-deadline)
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

Examples to expand sequences in Bash:

```
printf '%s\n' {1001..1001} | paste -sd,
seq -s, 1001 +1 1001
seq --separator="," 1001 +1 1001
```

```
nix run github:michimussato/flake-prod#blender-4-4-3-app -- --background "/home/michael/Downloads/test.blend" --render-output /data/share/projects/ayon/MovieNight/shot/work/rendering/render/RENDER_TEST/render####.png --render-frame 1001..1001 --render-anim
# 1001-1010

nix run github:michimussato/flake-prod#blender-4-4-3-app -- --background "/home/michael/Downloads/test.blend" --render-output /data/share/projects/ayon/MovieNight/shot/work/rendering/render/RENDER_TEST/render####.png --frame-start 1001 --frame-end 1002
# nothing

nix run github:michimussato/flake-prod#blender-4-4-3-app -- --background "/home/michael/Downloads/test.blend" --render-output /data/share/projects/ayon/MovieNight/shot/work/rendering/render/RENDER_TEST/render####.png --frame-start 1001 --frame-end 1002 --render-anim
# 1001-1002

nix run github:michimussato/flake-prod#blender-4-4-3-app -- --background "/home/michael/Downloads/test.blend" --render-output /data/share/projects/ayon/MovieNight/shot/work/rendering/render/RENDER_TEST/render####.png --frame-start 1001 --frame-end 1002 --render-ani
# 1001,1003

nix run github:michimussato/flake-prod#blender-4-4-3-app -- --background "/home/michael/Downloads/test.blend" --render-output /data/share/projects/ayon/MovieNight/shot/work/rendering/render/RENDER_TEST/render####.png --render-frame 1001..1010 --frame-jump 3
# 1001-1010

nix run github:michimussato/flake-prod#blender-4-4-3-app -- --background "/home/michael/Downloads/test.blend" --render-output /data/share/projects/ayon/MovieNight/shot/work/rendering/render/RENDER_TEST/render####.png --frame-start 1001 --frame-end 1008 --frame-jump 3 --render-anim
# 1001,1004,1007

# To test
# Seems syntactically correct: --frame-start 1001 --frame-end +0 --render-anim

####

# This is probably the best implementation
nix run github:michimussato/flake-prod#blender-4-4-3-app -- --background "/home/michael/Downloads/test.blend" --render-output /data/share/projects/ayon/MovieNight/shot/work/rendering/render/RENDER_TEST/render####.png --render-frame 1001..1001
# 1001

nix run github:michimussato/flake-prod#blender-4-4-3-app -- --background "/home/michael/Downloads/test.blend" --render-output /data/share/projects/ayon/MovieNight/shot/work/rendering/render/RENDER_TEST/render####.png --render-frame 1001..1002
* 1001-1002

nix run github:michimussato/flake-prod#blender-4-4-3-app -- --background "/home/michael/Downloads/test.blend" --render-output /data/share/projects/ayon/MovieNight/shot/work/rendering/render/RENDER_TEST/render####.png --render-frame $(seq -s, 1001 +2 1010)
# 1001,1003.1005,1007,1009
```

```shell
# umask 0022
export PY_TMP=$(mktemp --tmpdir="/data/share/projects/ayon/MovieNight/shot/work/rendering/.loom/" --suffix=".py")

tee "${PY_TMP}" < "/home/michael/git/repos/MovieNight/movie-barcodes/blender-stuff/blender.py" | bat --paging=never --file-name "${PY_TMP}" --language Python -

echo "${PY_TMP}"
```

Full working examples:
- [fhs](#command-line-render)
- [Flake (local)][flake-command-local]
- [Flake (farm)](#flake-command-farm)

### Env

```shell
export MOVIE_NIGHT_PROJECT="LaEstrategiaDelCaracol"
export BLENDER_USER_SCRIPTS="/home/michael/.local/share/AYON/addons/blender_1.1.9/ayon_blender/blender_addon"
export AYON_SCREENSHOT="/data/share/projects/ayon/MovieNight/shot/publish/texture/textureLaEstrategiaDelCaracolScreenshot/hero/MoN_shot_textureLaEstrategiaDelCaracolScreenshot_hero.jpg"
export AYON_DATE="/data/share/projects/ayon/MovieNight/shot/publish/texture/textureLaEstrategiaDelCaracolDate/hero/MoN_shot_textureLaEstrategiaDelCaracolDate_hero.png"
export AYON_BARCODE="/data/share/projects/ayon/MovieNight/shot/publish/texture/textureLaEstrategiaDelCaracolBarcode/hero/MoN_shot_textureLaEstrategiaDelCaracolBarcode_hero.png"
export AYON_POSTER="/data/share/projects/ayon/MovieNight/shot/publish/texture/textureLaEstrategiaDelCaracolPoster/hero/MoN_shot_textureLaEstrategiaDelCaracolPoster_hero.jpg"
export RENDER_ROOT="/data/share/projects/ayon/MovieNight/shot/work/rendering/render/LaEstrategiaDelCaracol_v012"
export PYTHONPATH="/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core:/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/vendor/python:/data/share/tools/AYON-deps/addons/aftereffects_0.3.7:/data/share/tools/AYON-deps/addons/applications_1.4.6:/data/share/tools/AYON-deps/addons/ayon_ocio_1.2.2:/data/share/tools/AYON-deps/addons/ayon_third_party_1.4.0:/data/share/tools/AYON-deps/addons/blender_1.1.9:/data/share/tools/AYON-deps/addons/celaction_0.2.5:/data/share/tools/AYON-deps/addons/cinema4d_0.2.0:/data/share/tools/AYON-deps/addons/clockify_0.2.2:/data/share/tools/AYON-deps/addons/core_1.9.12:/data/share/tools/AYON-deps/addons/deadline_0.7.3:/data/share/tools/AYON-deps/addons/equalizer_0.2.1:/data/share/tools/AYON-deps/addons/flame_1.4.3:/data/share/tools/AYON-deps/addons/fusion_0.4.2:/data/share/tools/AYON-deps/addons/harmony_0.5.4:/data/share/tools/AYON-deps/addons/hiero_0.6.3:/data/share/tools/AYON-deps/addons/houdini_0.10.7:/data/share/tools/AYON-deps/addons/kitsu_1.2.7:/data/share/tools/AYON-deps/addons/marvelous_designer_1.1.3:/data/share/tools/AYON-deps/addons/max_0.5.1:/data/share/tools/AYON-deps/addons/maya_0.6.12:/data/share/tools/AYON-deps/addons/mocha_1.1.0:/data/share/tools/AYON-deps/addons/motionbuilder_0.2.1:/data/share/tools/AYON-deps/addons/nuke_0.4.15:/data/share/tools/AYON-deps/addons/openrv_1.2.3:/data/share/tools/AYON-deps/addons/photoshop_0.4.7:/data/share/tools/AYON-deps/addons/premiere_0.2.3:/data/share/tools/AYON-deps/addons/resolve_0.6.3:/data/share/tools/AYON-deps/addons/silhouette_0.2.2:/data/share/tools/AYON-deps/addons/sitesync_1.3.2:/data/share/tools/AYON-deps/addons/slack_1.3.1:/data/share/tools/AYON-deps/addons/substancedesigner_0.2.1:/data/share/tools/AYON-deps/addons/substancepainter_0.3.6:/data/share/tools/AYON-deps/addons/timers_manager_0.2.0:/data/share/tools/AYON-deps/addons/traypublisher_0.4.5:/data/share/tools/AYON-deps/addons/tvpaint_0.4.3:/data/share/tools/AYON-deps/addons/unreal_0.4.0:/data/share/tools/AYON-deps/addons/zbrush_0.4.1:/data/share/tools/AYON-deps/dependency_packages/ayon_2609041250_linux-rocky9.zip/dependencies"
export MOVIE_NIGHT_BLEND_FILE="/data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend"
export SHELL="/bin/bash"
export MOVIE_NIGHT_PY_SCRIPT="/data/share/projects/ayon/MovieNight/shot/work/rendering/.loom/tmp.hKvw6S7dLx.py"
export FLAKE_PROD_APP="github:michimussato/flake-prod#blender-4-4-3-app-xvfb"
export RESOLUTION_PERCENTAGE="50"
export SAMPLES="0"
export DENOISER_ENABLE="0"
export MOTION_BLUR_ENABLE="0"
```

### Tmux

We could set up a `tmux` session (optional):

```shell
# Create and start `tmux` session
tmux new -d -s "${MOVIE_NIGHT_PROJECT}" 'nix develop github:michimussato/flake-prod#blender-4-4-3-devshell --command fhs'
tmux a -t "${MOVIE_NIGHT_PROJECT}"
```

### Render Log (Optional)

We could wrap the blender command

```shell
#!/usr/bin/env bash

set -x

RENDER_LOG=./render.log
env | tee "${RENDER_LOG}"

# /data/share/tools/blender-4.4.3-linux-x64/blender ... 2>&1 | tee --append "${RENDER_LOG}"

set +x
```

### Pure command line (fhs)

```shell
# $ nix develop github:michimussato/flake-prod#blender-4-4-3-devshell
# $ fhs
/data/share/tools/blender-4.4.3-linux-x64/blender \
    --python-use-system-env \
    --enable-autoexec \
    --verbose 4 \
    --debug \
    --debug-cycles \
    --debug-ffmpeg \
    --background \
    /data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend \
    --python \
    /data/share/projects/ayon/MovieNight/shot/work/rendering/.loom/tmp.hKvw6S7dLx.py \
    -- \
        --py-frame-start=1017 \
        --py-frame-end=1018
```

### Flake command (local)

```shell
nix run github:michimussato/flake-prod#blender-4-4-3-app \
    -- \
        --background \
        /data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend \
        --python \
        /data/share/projects/ayon/MovieNight/shot/work/rendering/.loom/tmp.hKvw6S7dLx.py \
        -- \
            --py-frame-start=1017 \
            --py-frame-end=1018
```

### Flake command (Farm)

```shell
nix run github:michimussato/flake-prod#blender-4-4-3-app-xvfb \
    -- \
        --background \
        /data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend \
        --python \
        /data/share/projects/ayon/MovieNight/shot/work/rendering/.loom/tmp.hKvw6S7dLx.py \
        -- \
            --py-frame-start=1017 \
            --py-frame-end=1018
```

#### Current Farm Command

```
/run/current-system/sw/bin/nix \
    run ${FLAKE_PROD_APP} \
    -- \
        --background \
        ${MOVIE_NIGHT_BLEND_FILE} \
        --python ${MOVIE_NIGHT_PY_SCRIPT} \
        -- \
            --py-frame-start=<STARTFRAME> \
            --py-frame-end=<ENDFRAME>
```

Testing with

```
/run/current-system/sw/bin/nix \
    run ${FLAKE_PROD_APP} \
    -- \
        --background \
        --python ${MOVIE_NIGHT_PY_SCRIPT} \
        -- \
            --py-frame-start=<STARTFRAME> \
            --py-frame-end=<ENDFRAME>
```

### Check that the setting from the Python file are applied to the Render Process

To verify that the denoiser is disabled when we disabled via env/Python script
while it is actually enabled in the `.blend` file:

```
[...]
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787297 20078 scene.cpp:577] Requested features:
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787304 20078 scene.cpp:578] Use BSDF True
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787309 20078 scene.cpp:579] Use Emission True
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787313 20078 scene.cpp:581] Use Volume False
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787318 20078 scene.cpp:582] Use Bump False
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787322 20078 scene.cpp:583] Use Voronoi False
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787328 20078 scene.cpp:585] Use Shader Raytrace False
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787331 20078 scene.cpp:587] Use MNEE False
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787335 20078 scene.cpp:588] Use Transparent False
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787340 20078 scene.cpp:590] Use Denoising False
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787345 20078 scene.cpp:591] Use Path Tracing True
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787349 20078 scene.cpp:593] Use Hair False
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787353 20078 scene.cpp:594] Use Pointclouds False
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787358 20078 scene.cpp:596] Use Object Motion False
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787362 20078 scene.cpp:598] Use Baking False
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787367 20078 scene.cpp:599] Use Subsurface True
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787371 20078 scene.cpp:600] Use Volume False
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787375 20078 scene.cpp:601] Use Patch Evaluation False
2026-12-13 13:17:14:  0: STDOUT: I1213 13:17:13.787380 20078 scene.cpp:603] Use Shadow Catcher False
[...]
```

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

## `ayon_core`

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

## `otio_burnin`

### Issue

Error when publishing image sequence

```
$ ll /data/share/projects/ayon/MovieNight/shot/work/rendering/render/LaEstrategiaDelCaracol_v007/Poster
total 224680
drwxrwxrwx 2 root root    4096 Dec 13 00:14 ./
drwxrwxrwx 6 root root    4096 Dec 12 04:54 ../
-rw-rw-rw- 1 root root 3895910 Dec 12 00:36 Image1001.png
[...]
-rw-rw-rw- 1 root root 3895910 Dec 12 02:36 Image1059.png
```

#### `ImportError: /data/share/tools/AYON-1.6.3-linux-rocky9/lib/select.cpython-311-x86_64-linux-gnu.so: cannot open shared object file: Operation not permitted`

```
[...]
2026/12/13 01:06:14 DEBUG: Executing: run /data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/scripts/otio_burnin.py /home/michael/.local/share/OpenStudioLandscapes/OpenStudioLandscapes-Ayon/logs.temp/tmp9dhxj4xj.json --headless
2026/12/13 01:06:14 INFO: Traceback (most recent call last):
  File "__startup__.py", line 137, in run
  File "console.py", line 27, in run
  File "start.py", line 84, in <module>
  File "subprocess.py", line 118, in <module>
ImportError: /data/share/tools/AYON-1.6.3-linux-rocky9/lib/select.cpython-311-x86_64-linux-gnu.so: cannot open shared object file: Operation not permitted

TRACEBACK: Traceback (most recent call last):
  File "/data/share/tools/AYON-deps/dependency_packages/ayon_2609041250_linux-rocky9.zip/dependencies/pyblish/plugin.py", line 528, in __explicit_process
    runner(*args)
  File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/plugins/publish/extract_burnin.py", line 74, in process
    self.main_process(instance)
  File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/plugins/publish/extract_burnin.py", line 373, in main_process
    run_ayon_launcher_process(*args, **process_kwargs)
  File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/lib/execute.py", line 335, in run_ayon_launcher_process
    return run_subprocess(args, env=env, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/lib/execute.py", line 182, in run_subprocess
    raise RuntimeError(exc_msg)
RuntimeError: Executing arguments was not successful: "(['/data/share/tools/AYON-1.6.3-linux-rocky9/ayon', 'run', '/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/scripts/otio_burnin.py', '/home/michael/.local/share/OpenStudioLandscapes/OpenStudioLandscapes-Ayon/logs.temp/tmp9dhxj4xj.json', '--headless'],)"Error:
Traceback (most recent call last):
  File "__startup__.py", line 137, in run
  File "console.py", line 27, in run
  File "start.py", line 84, in <module>
  File "subprocess.py", line 118, in <module>
ImportError: /data/share/tools/AYON-1.6.3-linux-rocky9/lib/select.cpython-311-x86_64-linux-gnu.so: cannot open shared object file: Operation not permitted
```

#### `PermissionError: [Errno 1] Operation not permitted: '/data/share/tools/AYON-1.6.3-linux-rocky9/lib/library.zip'`

```
[...]
2026/12/13 00:56:39 DEBUG: Executing: run /data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/scripts/otio_burnin.py /home/michael/.local/share/OpenStudioLandscapes/OpenStudioLandscapes-Ayon/logs.temp/tmpzowhhthb.json --headless
2026/12/13 00:56:40 INFO: Traceback (most recent call last):
  File "__startup__.py", line 137, in run
  File "console.py", line 27, in run
  File "start.py", line 84, in <module>
  File "subprocess.py", line 119, in <module>
  File "<frozen importlib._bootstrap>", line 1176, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1138, in _find_and_load_unlocked
  File "<frozen importlib._bootstrap>", line 1078, in _find_spec
  File "<frozen importlib._bootstrap_external>", line 1507, in find_spec
  File "<frozen importlib._bootstrap_external>", line 1479, in _get_spec
  File "<frozen zipimport>", line 169, in find_spec
  File "<frozen importlib._bootstrap>", line 435, in spec_from_loader
  File "<frozen importlib._bootstrap_external>", line 798, in spec_from_file_location
  File "<frozen zipimport>", line 228, in get_filename
  File "<frozen zipimport>", line 758, in _get_module_code
  File "<frozen zipimport>", line 592, in _get_data
PermissionError: [Errno 1] Operation not permitted: '/data/share/tools/AYON-1.6.3-linux-rocky9/lib/library.zip'

TRACEBACK: Traceback (most recent call last):
  File "/data/share/tools/AYON-deps/dependency_packages/ayon_2609041250_linux-rocky9.zip/dependencies/pyblish/plugin.py", line 528, in __explicit_process
    runner(*args)
  File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/plugins/publish/extract_burnin.py", line 74, in process
    self.main_process(instance)
  File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/plugins/publish/extract_burnin.py", line 373, in main_process
    run_ayon_launcher_process(*args, **process_kwargs)
  File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/lib/execute.py", line 335, in run_ayon_launcher_process
    return run_subprocess(args, env=env, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/lib/execute.py", line 182, in run_subprocess
    raise RuntimeError(exc_msg)
RuntimeError: Executing arguments was not successful: "(['/data/share/tools/AYON-1.6.3-linux-rocky9/ayon', 'run', '/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/scripts/otio_burnin.py', '/home/michael/.local/share/OpenStudioLandscapes/OpenStudioLandscapes-Ayon/logs.temp/tmpzowhhthb.json', '--headless'],)"Error:
Traceback (most recent call last):
  File "__startup__.py", line 137, in run
  File "console.py", line 27, in run
  File "start.py", line 84, in <module>
  File "subprocess.py", line 119, in <module>
  File "<frozen importlib._bootstrap>", line 1176, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1138, in _find_and_load_unlocked
  File "<frozen importlib._bootstrap>", line 1078, in _find_spec
  File "<frozen importlib._bootstrap_external>", line 1507, in find_spec
  File "<frozen importlib._bootstrap_external>", line 1479, in _get_spec
  File "<frozen zipimport>", line 169, in find_spec
  File "<frozen importlib._bootstrap>", line 435, in spec_from_loader
  File "<frozen importlib._bootstrap_external>", line 798, in spec_from_file_location
  File "<frozen zipimport>", line 228, in get_filename
  File "<frozen zipimport>", line 758, in _get_module_code
  File "<frozen zipimport>", line 592, in _get_data
PermissionError: [Errno 1] Operation not permitted: '/data/share/tools/AYON-1.6.3-linux-rocky9/lib/library.zip'
```

### Reason

Unknown.

This is the log output of a successful
`2026/12/13 01:06:14 DEBUG: Executing: run /data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/scripts/otio_burnin.py /home/michael/.local/share/OpenStudioLandscapes/OpenStudioLandscapes-Ayon/logs.temp/tmp9dhxj4xj.json --headless`
command:

```
[...]
... running: /data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/scripts/otio_burnin.py /home/michael/.local/share/OpenStudioLandscapes/OpenStudioLandscapes-Ayon/logs.temp/tmp8mllnzfz.json
* Burnin script started
Filters: drawtext@top_left=fontfile='/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/resources/fonts/LiberationSans/LiberationSans-Regular.ttf':fontsize=42:fontcolor=#FFFFFF@1.0:y_align=font:box=1:boxcolor=#000000@0.5:boxborderw=0|5|0|5:x=5:y=0:text='26-12-14',drawtext@top_right=fontfile='/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/resources/fonts/LiberationSans/LiberationSans-Regular.ttf':fontsize=42:fontcolor=#FFFFFF@1.0:y_align=font:box=1:boxcolor=#000000@0.5:boxborderw=0|5|0|5:x=w-97:y=0:text='v002',drawtext@bottom_right=fontfile='/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/resources/fonts/LiberationSans/LiberationSans-Regular.ttf':fontsize=42:fontcolor=#FFFFFF@1.0:y_align=font:box=1:boxcolor=#000000@0.5:boxborderw=0|5|0|5:x=w-314:y=h-48:text='1001-%{eif\:n+1001\:d\:4}-1059',drawtext@bottom_centered=fontfile='/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/resources/fonts/LiberationSans/LiberationSans-Regular.ttf':fontsize=42:fontcolor=#FFFFFF@1.0:y_align=font:box=1:boxcolor=#000000@0.5:boxborderw=0|5|0|5:x=w/2-tw/2:y=h-48:text='shot',drawtext@bottom_left=fontfile='/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/resources/fonts/LiberationSans/LiberationSans-Regular.ttf':fontsize=42:fontcolor=#FFFFFF@1.0:y_align=font:box=1:boxcolor=#000000@0.5:boxborderw=0|5|0|5:x=5:y=h-48:text='openstudiolandscapes'
Launching command: /data/share/tools/AYON-deps/addons_resources/ayon_third_party/ffmpeg_linux_ec85a324/ffmpeg -i "/data/share/projects/ayon/MovieNight/shot/work/rendering/render/LaEstrategiaDelCaracol_v014/Poster/poster_h264.mp4" -filter_script:v "/home/michael/.local/share/OpenStudioLandscapes/OpenStudioLandscapes-Ayon/logs.temp/ayon_burnin_i2ny_0ng" -codec:v h264 -crf 18 -pix_fmt yuv420p -g 1 -y "/data/share/projects/ayon/MovieNight/shot/work/rendering/render/LaEstrategiaDelCaracol_v014/Poster/poster_h264burnin.mp4"
ffmpeg version 7.1-https://www.martin-riedl.de Copyright (c) 2000-2024 the FFmpeg developers
  built with gcc 10 (Debian 10.2.1-6)
  configuration: --prefix=/home/ffmpegBuild/out --pkg-config-flags=--static --extra-version='https://www.martin-riedl.de' --enable-gray --enable-libxml2 --enable-nonfree --enable-gpl --enable-libfreetype --enable-fontconfig --enable-libharfbuzz --enable-libsnappy --enable-libsrt --enable-libvmaf --enable-libass --enable-libklvanc --enable-libzimg --enable-libzvbi --enable-libaom --enable-libdav1d --enable-libopenh264 --enable-libopenjpeg --enable-librav1e --enable-libsvtav1 --enable-libvpx --enable-libwebp --enable-libx264 --enable-libx265 --enable-libmp3lame --enable-libopus --enable-libvorbis --enable-libtheora --enable-decklink
  libavutil      59. 39.100 / 59. 39.100
  libavcodec     61. 19.100 / 61. 19.100
  libavformat    61.  7.100 / 61.  7.100
  libavdevice    61.  3.100 / 61.  3.100
  libavfilter    10.  4.100 / 10.  4.100
  libswscale      8.  3.100 /  8.  3.100
  libswresample   5.  3.100 /  5.  3.100
  libpostproc    58.  3.100 / 58.  3.100
Input #0, mov,mp4,m4a,3gp,3g2,mj2, from '/data/share/projects/ayon/MovieNight/shot/work/rendering/render/LaEstrategiaDelCaracol_v014/Poster/poster_h264.mp4':
  Metadata:
    major_brand     : isom
    minor_version   : 512
    compatible_brands: isomiso2avc1mp41
    encoder         : Lavf61.7.100
  Duration: 00:00:01.97, start: 0.000000, bitrate: 14079 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709/unknown/unknown, progressive), 810x1200 [SAR 1:1 DAR 27:40], 14075 kb/s, 30 fps, 30 tbr, 15360 tbn (default)
      Metadata:
        handler_name    : VideoHandler
        vendor_id       : [0][0][0][0]
        encoder         : Lavc61.19.100 libx264
Stream mapping:
  Stream #0:0 -> #0:0 (h264 (native) -> h264 (libx264))
Press [q] to stop, [?] for help
[libx264 @ 0x56a033f42300] using SAR=1/1
[libx264 @ 0x56a033f42300] using cpu capabilities: MMX2 SSE2Fast SSSE3 SSE4.2 AVX FMA3 BMI2 AVX2 AVX512
[libx264 @ 0x56a033f42300] profile High, level 3.2, 4:2:0, 8-bit
[libx264 @ 0x56a033f42300] 264 - core 164 - H.264/MPEG-4 AVC codec - Copyleft 2003-2024 - http://www.videolan.org/x264.html - options: cabac=1 ref=1 deblock=1:0:0 analyse=0x3:0x113 me=hex subme=7 psy=1 psy_rd=1.00:0.00 mixed_ref=0 me_range=16 chroma_me=1 trellis=1 8x8dct=1 cqm=0 deadzone=21,11 fast_pskip=1 chroma_qp_offset=-2 threads=12 lookahead_threads=2 sliced_threads=0 nr=0 decimate=1 interlaced=0 bluray_compat=0 constrained_intra=0 bframes=0 weightp=0 keyint=1 keyint_min=1 scenecut=40 intra_refresh=0 rc=crf mbtree=0 crf=18.0 qcomp=0.60 qpmin=0 qpmax=69 qpstep=4 ip_ratio=1.40 aq=1:1.00
Output #0, mp4, to '/data/share/projects/ayon/MovieNight/shot/work/rendering/render/LaEstrategiaDelCaracol_v014/Poster/poster_h264burnin.mp4':
  Metadata:
    major_brand     : isom
    minor_version   : 512
    compatible_brands: isomiso2avc1mp41
    encoder         : Lavf61.7.100
  Stream #0:0(und): Video: h264 (avc1 / 0x31637661), yuv420p(tv, bt709/unknown/unknown, progressive), 810x1200 [SAR 1:1 DAR 27:40], q=2-31, 30 fps, 15360 tbn (default)
      Metadata:
        handler_name    : VideoHandler
        vendor_id       : [0][0][0][0]
        encoder         : Lavc61.19.100 libx264
      Side data:
        cpb: bitrate max/min/avg: 0/0/0 buffer size: 0 vbv_delay: N/A
frame=   26 fps=0.0 q=24.0 size=    1536KiB time=00:00:00.86 bitrate=14519.2kbits/s speed=1.72x    
[out#0/mp4 @ 0x56a033f47900] video:3595KiB audio:0KiB subtitle:0KiB other streams:0KiB global headers:0KiB muxing overhead: 0.030231%
frame=   59 fps=0.0 q=-1.0 Lsize=    3596KiB time=00:00:01.96 bitrate=14980.8kbits/s speed=3.12x    
[libx264 @ 0x56a033f42300] frame I:59    Avg QP:22.68  size: 62391
[libx264 @ 0x56a033f42300] mb I  I16..4: 31.1% 35.9% 32.9%
[libx264 @ 0x56a033f42300] 8x8 transform intra:35.9%
[libx264 @ 0x56a033f42300] coded y,uvDC,uvAC intra: 59.3% 63.7% 36.9%
[libx264 @ 0x56a033f42300] i16 v,h,dc,p: 71%  8%  2% 19%
[libx264 @ 0x56a033f42300] i8 v,h,dc,ddl,ddr,vr,hd,vl,hu: 37% 21% 11%  5%  4%  6%  4%  6%  6%
[libx264 @ 0x56a033f42300] i4 v,h,dc,ddl,ddr,vr,hd,vl,hu: 44% 17%  8%  5%  5%  6%  4%  5%  5%
[libx264 @ 0x56a033f42300] i8c dc,h,v,p: 41% 16% 34%  9%
[libx264 @ 0x56a033f42300] kb/s:14973.89

* Burnin script has finished

2026/12/14 08:54:50 INFO:   - { AddonsManager }: [  *** AYON addons initialization.  ] 
*** WRN: >>> { clockify }: [  Clockify Workspace is not set in settings.  ] 
  - { AddonsManager }: [  [X] aftereffects (0.3.7)  ] 
  - { AddonsManager }: [  [X] applications (1.4.6)  ] 
  - { AddonsManager }: [  [X] ayon_ocio (1.2.2)  ] 
  - { AddonsManager }: [  [X] ayon_third_party (1.4.0)  ] 
  - { AddonsManager }: [  [X] blender (1.1.9)  ] 
  - { AddonsManager }: [  [X] celaction (0.2.5)  ] 
  - { AddonsManager }: [  [X] cinema4d (0.2.0)  ] 
  - { AddonsManager }: [  [ ] clockify (0.2.2)  ] 
  - { AddonsManager }: [  [X] deadline (0.7.3)  ] 
  - { AddonsManager }: [  [X] djv (1.2.0)  ] 
  - { AddonsManager }: [  [X] equalizer (0.2.1)  ] 
  - { AddonsManager }: [  [X] flame (1.4.3)  ] 
  - { AddonsManager }: [  [X] fusion (0.4.2)  ] 
  - { AddonsManager }: [  [X] harmony (0.5.4)  ] 
  - { AddonsManager }: [  [X] hiero (0.6.3)  ] 
  - { AddonsManager }: [  [X] houdini (0.10.7)  ] 
  - { AddonsManager }: [  [X] kitsu (1.2.7)  ] 
  - { AddonsManager }: [  [X] marvelous_designer (1.1.3)  ] 
  - { AddonsManager }: [  [X] max (0.5.1)  ] 
  - { AddonsManager }: [  [X] maya (0.6.12)  ] 
  - { AddonsManager }: [  [X] mocha (1.1.0)  ] 
  - { AddonsManager }: [  [X] motionbuilder (0.2.1)  ] 
  - { AddonsManager }: [  [X] nuke (0.4.15)  ] 
  - { AddonsManager }: [  [X] openrv (1.2.3)  ] 
  - { AddonsManager }: [  [X] photoshop (0.4.7)  ] 
  - { AddonsManager }: [  [X] premiere (0.2.3)  ] 
  - { AddonsManager }: [  [X] resolve (0.6.3)  ] 
  - { AddonsManager }: [  [X] silhouette (0.2.2)  ] 
  - { AddonsManager }: [  [X] sitesync (1.3.2)  ] 
  - { AddonsManager }: [  [X] slack (1.3.1)  ] 
  - { AddonsManager }: [  [X] substancedesigner (0.2.1)  ] 
  - { AddonsManager }: [  [X] substancepainter (0.3.6)  ] 
  - { AddonsManager }: [  [X] timers_manager (0.2.0)  ] 
  - { AddonsManager }: [  [X] traypublisher (0.4.5)  ] 
  - { AddonsManager }: [  [X] tvpaint (0.4.3)  ] 
  - { AddonsManager }: [  [X] unreal (0.4.0)  ] 
  - { AddonsManager }: [  [X] usd (0.1.9)  ] 
  - { AddonsManager }: [  [ ] version_control (0.1.0)  ] 
  - { AddonsManager }: [  [X] zbrush (0.4.1)  ] 
  - { AddonsManager }: [  Has 37 enabled addons.  ] 
ffmpeg version 7.1-https://www.martin-riedl.de Copyright (c) 2000-2024 the FFmpeg developers
  built with gcc 10 (Debian 10.2.1-6)
  configuration: --prefix=/home/ffmpegBuild/out --pkg-config-flags=--static --extra-version='https://www.martin-riedl.de' --enable-gray --enable-libxml2 --enable-nonfree --enable-gpl --enable-libfreetype --enable-fontconfig --enable-libharfbuzz --enable-libsnappy --enable-libsrt --enable-libvmaf --enable-libass --enable-libklvanc --enable-libzimg --enable-libzvbi --enable-libaom --enable-libdav1d --enable-libopenh264 --enable-libopenjpeg --enable-librav1e --enable-libsvtav1 --enable-libvpx --enable-libwebp --enable-libx264 --enable-libx265 --enable-libmp3lame --enable-libopus --enable-libvorbis --enable-libtheora --enable-decklink
  libavutil      59. 39.100 / 59. 39.100
  libavcodec     61. 19.100 / 61. 19.100
  libavformat    61.  7.100 / 61.  7.100
  libavdevice    61.  3.100 / 61.  3.100
  libavfilter    10.  4.100 / 10.  4.100
  libswscale      8.  3.100 /  8.  3.100
  libswresample   5.  3.100 /  5.  3.100
  libpostproc    58.  3.100 / 58.  3.100

2026/12/14 08:54:50 DEBUG: Files to delete: ['/data/share/projects/ayon/MovieNight/shot/work/rendering/render/LaEstrategiaDelCaracol_v014/Poster/poster_h264.mp4']
2026/12/14 08:54:50 DEBUG: Removed: "/data/share/projects/ayon/MovieNight/shot/work/rendering/render/LaEstrategiaDelCaracol_v014/Poster/poster_h264.mp4"
```
### Fix

Steps performed previously:
- `sudo chmod 0755 /data/share/tools/AYON-1.6.3-linux-rocky9/lib/library.zip`
  - [ ] Undone
    - ```
      $ stat /data/share/tools/AYON-1.6.3-linux-rocky9/lib/library.zip
        File: /data/share/tools/AYON-1.6.3-linux-rocky9/lib/library.zip
        Size: 2434061         Blocks: 4760       IO Block: 4096   regular file
      Device: 801h/2049d      Inode: 71605391    Links: 1
      Access: (0644/-rw-r--r--)  Uid: ( 1000/    user)   Gid: (  100/   users)
      Access: 2026-12-12 09:56:52.694468244 +0000
      Modify: 2026-06-25 09:52:43.643381400 +0000
      Change: 2026-10-22 12:20:46.242629873 +0000
       Birth: 2026-10-22 12:20:45.882624127 +0000
      ```

Self healed.
Ayon launched via `ayon-flake-app`.

# Deadline

## Submit Job

Todo:
- [ ] investigate `CommandLine` Plugin
- [x] investigate `CommandScript` Plugin
- [ ] investigate `Python` Plugin

### Main Job

```shell
curl \
    --json @/home/michael/git/repos/MovieNight/movie-barcodes/blender-stuff/deadline_job_info.json \
    http://miniboss.meemoo.lan:8899/api/jobs | jq
```

Deadline Webserver via Pangolin
- No extra rules (https://pangolin.meemoo.ch/meemoo/settings/resources/public/hateful-slowworm/rules)
- Can we use `Require Authentication` in Deadline Webservice Settings?

Low samples with denoise can take forever

### Children

Ref: https://dagster.openstudiolandscapes.meemoo.ch/asset-groups

Child needs:
- parent JobID `"_id": "6b0af22c1953545025e28541"`

Child JobInfo can then specify:
- `"JobDependencies": "6b0af22c1953545025e28541"`
- `"JobDependencyPercentage": 100`

#### Render Gif

Ref: [ffmpeg to Gif (Single Pass)](../README.md#single-pass)

Dither comparison:
- [Methods](../dither-methods)
- `-sws_dither auto` (the default) seems to result in `ed`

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

---

To Clean-Up

# Example: Submit Job to Deadline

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

Is this something we want?

```
--factory-startup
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

Ayon Commandline Publishing?
- https://docs.ayon.dev/ayon-core/1.9.10/autoapi/client/ayon_core/cli.html#client.ayon_core.cli.publish
- `ayon publish --targets`
Ayon ReST API Publishing?
- https://docs.ayon.dev/docs/dev_api_rest
- https://community.ynput.io/t/ayon-rest-api-guide/1268
- https://nbviewer.org/gist/MustafaJafar/c35745d064e467e5483912091e0ad912

---

- denoising active
- output path `$BLEND`
- Python script has no effect??

Does that mean that we can run a blender 
command with `--python` ignores everything 
that comes afterward? Does the order matter?
Was it a problem that we load the blend file
inside the Python script BUT ALSO in the 
command itself?

[flake-command-local]: #flake-command-local
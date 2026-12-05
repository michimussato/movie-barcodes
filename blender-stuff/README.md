<!-- TOC -->
* [Movie Night - Blender Stuff](#movie-night---blender-stuff)
* [Shell](#shell)
* [Loom](#loom)
  * [Preferences](#preferences)
  * [Script](#script)
* [Blender Python API](#blender-python-api)
  * [Load `.blend` File](#load-blend-file)
* [Command Line Render](#command-line-render)
  * [With `--python-expr <expr>`](#with---python-expr-expr)
  * [With `--python <file>`](#with---python-file)
  * [Blender as a Review Player](#blender-as-a-review-player)
  * [Render Settings](#render-settings)
  * [File Output Nodes](#file-output-nodes)
* [Known Issues](#known-issues)
* [Deadline](#deadline)
  * [Submit Job](#submit-job)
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
export PY_TMP=$(mktemp --suffix=".py")

tee "${PY_TMP}" < "./blender.py" | bat --paging=never --file-name "${PY_TMP}" --language Python -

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

```shell
curl \
    -X POST \
    http://miniboss.meemoo.lan:8899/api/jobs \
    -H "Content-Type: application/json" \
    -H "Accept-Charset: UTF-8" \
    -d @/home/michael/git/repos/MovieNight/movie-barcodes/blender-stuff/deadline_job_info.json | jq
```    

or

```shell
curl \
    --json @/home/michael/git/repos/MovieNight/movie-barcodes/blender-stuff/deadline_job_info.json \
    http://miniboss.meemoo.lan:8899/api/jobs | jq
```

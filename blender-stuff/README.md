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

Expand sequences in Bash:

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

> [!IMPORTANT]
>
> In theory, the above examples should show how to use the command line args
> `--frame-start`, `--render-frame`, `--render-anim` etc. 
> > I'm assuming that the image_sequence operator
> > is injected by loom:
> > - https://github.com/p2or/blender-loom/blob/d2395cf87d87226ba3b6c7aae20d2d31d91da75b/loom.py#L3839
> > - https://github.com/p2or/blender-loom/blob/d2395cf87d87226ba3b6c7aae20d2d31d91da75b/loom.py#L1330-L1342
> > I can't find any docs
> > on official Blender references:
> > - https://docs.blender.org/api/4.5/bpy.ops.render.html#module-bpy.ops.render
> > 
> > Accepted ranges:
> > - image_sequence
> > ```
> > 2026-12-12 21:23:19:  0: INFO: Executable: "/bin/bash"
> > 2026-12-12 21:23:19:  0: INFO: Argument: -c "/run/current-system/sw/bin/nix run ${FLAKE_PROD_APP} -- --background ${MOVIE_NIGHT_BLEND_FILE} --python ${MOVIE_NIGHT_PY_SCRIPT} --frame-start-script 1049 --frame-end-script 1049"
> > 2026-12-12 21:23:19:  0: INFO: Full Command: "/bin/bash" -c "/run/current-system/sw/bin/nix run ${FLAKE_PROD_APP} -- --background ${MOVIE_NIGHT_BLEND_FILE} --python ${MOVIE_NIGHT_PY_SCRIPT} --frame-start-script 1049 --frame-end-script 1049"
> > 2026-12-12 21:23:19:  0: INFO: Startup Directory: "/bin"  <= Maybe we can fix this
> > ```
> > 
> > if blender does not know an argument, this would be the error message:
> > unknown argument, loading as file: --frame-start-script
> > Error: Cannot read file "/home/michael/--frame-start-script": No such file or directory
> But it seems like loom and blender commandline args are messing things up a bit 
> because loom presumably implements its own render function which are
> not related to the `blender --help` documented args.
> Therefore, we need a wrapper to accept args for loom, leaving the 
> rest to the Python script.

```shell
umask 0022
export PY_TMP=$(mktemp --tmpdir="/data/share/projects/ayon/MovieNight/shot/work/rendering/.loom/" --suffix=".py")

tee "${PY_TMP}" < "/home/michael/git/repos/MovieNight/movie-barcodes/blender-stuff/blender.py" | bat --paging=never --file-name "${PY_TMP}" --language Python -

echo "${PY_TMP}"
```

Full working example:
- fhs
- Flake (local)
- Flake (farm)

Env:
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

Pure command line (fhs)
```shell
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

Flake command (lobal)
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

Flake command (Farm)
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

# Had no effect:
# Todo:
#  - [x] prepend ayon_core and try again
#        - [x] tested
#        - [ ] working

# ayon_core = "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core"
# ayon_python_paths = [
#     "/data/share/tools/AYON-deps/addons/core_1.9.12/ayon_core/vendor/python",
#     "/data/share/tools/AYON-deps/addons/aftereffects_0.3.7",
#     "/data/share/tools/AYON-deps/addons/applications_1.4.6",
#     "/data/share/tools/AYON-deps/addons/ayon_ocio_1.2.2",
#     "/data/share/tools/AYON-deps/addons/ayon_third_party_1.4.0",
#     "/data/share/tools/AYON-deps/addons/blender_1.1.9",
#     "/data/share/tools/AYON-deps/addons/celaction_0.2.5",
#     "/data/share/tools/AYON-deps/addons/cinema4d_0.2.0",
#     "/data/share/tools/AYON-deps/addons/clockify_0.2.2",
#     "/data/share/tools/AYON-deps/addons/core_1.9.12",
#     "/data/share/tools/AYON-deps/addons/deadline_0.7.3",
#     "/data/share/tools/AYON-deps/addons/equalizer_0.2.1",
#     "/data/share/tools/AYON-deps/addons/flame_1.4.3",
#     "/data/share/tools/AYON-deps/addons/fusion_0.4.2",
#     "/data/share/tools/AYON-deps/addons/harmony_0.5.4",
#     "/data/share/tools/AYON-deps/addons/hiero_0.6.3",
#     "/data/share/tools/AYON-deps/addons/houdini_0.10.7",
#     "/data/share/tools/AYON-deps/addons/kitsu_1.2.7",
#     "/data/share/tools/AYON-deps/addons/marvelous_designer_1.1.3",
#     "/data/share/tools/AYON-deps/addons/max_0.5.1",
#     "/data/share/tools/AYON-deps/addons/maya_0.6.12",
#     "/data/share/tools/AYON-deps/addons/mocha_1.1.0",
#     "/data/share/tools/AYON-deps/addons/motionbuilder_0.2.1",
#     "/data/share/tools/AYON-deps/addons/nuke_0.4.15",
#     "/data/share/tools/AYON-deps/addons/openrv_1.2.3",
#     "/data/share/tools/AYON-deps/addons/photoshop_0.4.7",
#     "/data/share/tools/AYON-deps/addons/premiere_0.2.3",
#     "/data/share/tools/AYON-deps/addons/resolve_0.6.3",
#     "/data/share/tools/AYON-deps/addons/silhouette_0.2.2",
#     "/data/share/tools/AYON-deps/addons/sitesync_1.3.2",
#     "/data/share/tools/AYON-deps/addons/slack_1.3.1",
#     "/data/share/tools/AYON-deps/addons/substancedesigner_0.2.1",
#     "/data/share/tools/AYON-deps/addons/substancepainter_0.3.6",
#     "/data/share/tools/AYON-deps/addons/timers_manager_0.2.0",
#     "/data/share/tools/AYON-deps/addons/traypublisher_0.4.5",
#     "/data/share/tools/AYON-deps/addons/tvpaint_0.4.3",
#     "/data/share/tools/AYON-deps/addons/unreal_0.4.0",
#     "/data/share/tools/AYON-deps/addons/zbrush_0.4.1",
#     "/data/share/tools/AYON-deps/dependency_packages/ayon_2609041250_linux-rocky9.zip/dependencies",
# ]
#
# import sys
#
# if ayon_core not in sys.path:
#     sys.path.insert(0, ayon_core)
#
# for p in ayon_python_paths:
#     if p in sys.path:
#         continue
#     sys.path.append(p)

import os
import pathlib
import bpy


# Enable Loom
# Bugged via CLI in 4.4.3
# - https://projects.blender.org/blender/blender/issues/126029
# - https://projects.blender.org/blender/blender/issues/87629
# `bpy.ops.preferences.addon_enable(module="loom")` works fine though


# Do we also have to disable it again?
bpy.ops.preferences.addon_enable(module="loom")


OVERRIDE_LOOM_OUTPUT_PATHS: bool = True


_blend_file: str = os.environ["MOVIE_NIGHT_BLEND_FILE"]
blend_file: pathlib.Path = pathlib.Path(_blend_file)

assert blend_file.exists(), "Blend file %s does not exist" % blend_file.as_posix()

bpy.ops.wm.open_mainfile(
    filepath=blend_file.as_posix()
)

frames = os.environ["FRAMES"]

# Always use "hero" versions
screenshot: str = os.environ["AYON_SCREENSHOT"]
date: str = os.environ["AYON_DATE"]
poster: str = os.environ["AYON_POSTER"]
barcode: str = os.environ["AYON_BARCODE"]

texture_set = {
    # "NODE_NAME": texture_source_path,
    "AYON_SCREENSHOT.GENERIC": pathlib.Path(screenshot),
    "AYON_BARCODE.GENERIC": pathlib.Path(barcode),
    "AYON_POSTER.GENERIC": pathlib.Path(poster),
    "AYON_DATE.GENERIC": pathlib.Path(date),
}

# loom
# - https://github.com/p2or/blender-loom#loom
# LOOM_PG_scene_settings.frame_input
# bpy.data.scenes["Scene"].loom.guess_frames()
bpy.data.scenes["Scene"].loom.frame_input = str(frames)
bpy.data.scenes["Scene"].loom.command_line = False

# Todo:
#  - [x] use absoute path for MOVIE_NIGHT_TEXTURE node
#  - [x] publish to Ayon
#  - [ ] publish `.xcf` workfile (is source for `date` and `movie night` textures) to Ayon
#        `/home/michael/Documents/Obsidian/Michael/Projects/Ap n Daun Movie Night/fonts/kalieb_luxury_font_purchased_003.xcf`
# bpy.data.images["MOVIE_NIGHT_TEXTURE"].filepath = "/data/share/projects/ayon/MovieNight/shot/publish/texture/textureMovieNightFontTexture/hero/MoN_shot_textureMovieNightFontTexture_hero.png"

if OVERRIDE_LOOM_OUTPUT_PATHS:
    movie_night_project: str = os.environ["MOVIE_NIGHT_PROJECT"]

    # Default render root is:
    # `//render`
    # `//` means `relative to the .blend file`
    #
    # Override here to set absolute path
    # so that the render does not end up
    # where the `hero` blend file lives
    # (`/data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/`).
    #
    # For now, we set to
    # `/data/share/projects/ayon/MovieNight/shot/work/rendering/render/`
    # but this is arbitrary. Maybe there is
    # a better target directory.
    render_root: pathlib.Path = pathlib.Path(os.environ["RENDER_ROOT"])
    render_root.mkdir(
        exist_ok=True,
        parents=True,
    )

    bpy.data.scenes["Scene"].render.filepath = \
        render_root.joinpath(
            "LineArt",
            "api_022-01_192_0001.exr",
        ).as_posix()  # Todo: change the file name after test
    bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.AND"].base_path = \
        render_root.joinpath(
            "AnD",
        ).as_posix()
    bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.POSTER"].base_path = \
        render_root.joinpath(
            "Poster",
        ).as_posix()

# set the texture file paths in the texture nodes
# for node in nodes:
for node, texture_path in texture_set.items():
    assert texture_path.exists(), "Texture file %s does not exist" % texture_path.as_posix()
    bpy.data.images[node].filepath = texture_path.as_posix()

# Disable Text Texture Switches so that we always
# use the provided textures from the generic texture nodes
# Todo
#  - [ ] we could also just set a dummy texture to the generic nodes
#        and override their values here. Let's do that later.
bpy.data.scenes["Scene"].node_tree.nodes["Switch.AYON_SCREENSHOT"].check = False
bpy.data.scenes["Scene"].node_tree.nodes["Switch.AYON_BARCODE"].check = False
bpy.data.scenes["Scene"].node_tree.nodes["Switch.AYON_POSTER"].check = False
bpy.data.scenes["Scene"].node_tree.nodes["Switch.AYON_DATE"].check = False

bpy.ops.render.image_sequence(
    frames=str(frames),
    isolate_numbers=False,
    render_silent=True,
    digits=4,
    validate_scene=False,
    render_preset='EMPTY',
)

bpy.ops.preferences.addon_disable(module="loom")

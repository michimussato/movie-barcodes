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

# "Arguments": "/root/.nix-profile/bin/nix run ${FLAKE_PROD_APP} -- --background ${MOVIE_NIGHT_BLEND_FILE} --python-expr <QUOTE>import bpy;bpy.ops.render.image_sequence(frames=\"<STARTFRAME>-<ENDFRAME>\", isolate_numbers=False, render_silent=False, digits=4, render_preset='EMPTY')<QUOTE>",


import os
import pathlib
import bpy
import sys

import argparse

print("sys.argv = %s" % sys.argv)
# ['/data/share/tools/blender-4.4.3-linux-x64/blender', '--python-use-system-env', '--enable-autoexec', '--verbose', '4', '--debug', '--debug-cycles', '--debug-ffmpeg', '--background', '/data/share/projects/ayon/MovieNight/shot/publish/workfile/workfileRendering/hero/MoN_shot_workfileRendering_hero.blend', '--python', '/data/share/projects/ayon/MovieNight/env.tmp.py', '--frame-start', '1001', '--frame-end', '1001', '--render-anim']


# https://blender.stackexchange.com/a/134596
class ArgumentParserForBlender(argparse.ArgumentParser):
    """
    This class is identical to its superclass, except for the parse_args
    method (see docstring). It resolves the ambiguity generated when calling
    Blender from the CLI with a python script, and both Blender and the script
    have arguments. E.g., the following call will make Blender crash because
    it will try to process the script's -a and -b flags:
    >>> blender --python my_script.py -a 1 -b 2

    To bypass this issue this class uses the fact that Blender will ignore all
    arguments given after a double-dash ('--'). The approach is that all
    arguments before '--' go to Blender, arguments after go to the script.
    The following calls work fine:
    >>> blender --python my_script.py -- -a 1 -b 2
    >>> blender --python my_script.py --
    """

    def _get_argv_after_doubledash(self):
        """
        Given the sys.argv as a list of strings, this method returns the
        sublist right after the '--' element (if present, otherwise returns
        an empty list).
        """
        try:
            idx = sys.argv.index("--")
            return sys.argv[idx+1:] # the list after '--'
        except ValueError as e: # '--' not in the list:
            return []

    # overrides superclass
    def parse_args(self, args=None, namespace=None):
        """
        This method is expected to behave identically as in the superclass,
        except that the sys.argv list will be pre-processed using
        _get_argv_after_doubledash before. See the docstring of the class for
        usage examples and details.
        """
        return super().parse_args(
            args=self._get_argv_after_doubledash(),
            namespace=namespace,
        )

    def parse_known_args(self, args=None, namespace=None):
        return super().parse_known_args(
            args=self._get_argv_after_doubledash(),
            namespace=namespace,
        )


    # def parse_args(self, args=None, namespace=None):
    #     args, argv = self.parse_known_args(args, namespace)
    #     if argv:
    #         msg = _('unrecognized arguments: %s') % ' '.join(argv)
    #         if self.exit_on_error:
    #             self.error(msg)
    #         else:
    #             raise ArgumentError(None, msg)
    #     return args

    # def parse_known_args(self, args=None, namespace=None):
    #     return self._parse_known_args2(args, namespace, intermixed=False)

# parser = ArgumentParserForBlender()


# Enable Loom
# Bugged via CLI in 4.4.3
# - https://projects.blender.org/blender/blender/issues/126029
# - https://projects.blender.org/blender/blender/issues/87629
# `bpy.ops.preferences.addon_enable(module="loom")` works fine though

USE_LOOM_ADDON = False


def parse_args(args):
    parser = ArgumentParserForBlender()

    parser.add_argument(
        "--py-frame-start",
        dest="frame_start",
        type=int,
        required=True,
        # help="Verbosity level.",
    )

    # ignored for now. can't find resources on bpy.ops.render.image_sequence()
    parser.add_argument(
        "--py-frame-end",
        dest="frame_end",
        type=int,
        required=True,
        # help="Verbosity level.",
    )

    # parser.add_argument(
    #     "--render-anim",
    #     dest="render_anim",
    #     action="store_true",
    #     default=False,
    #     required=False,
    #     # help="Verbosity level.",
    # )

    # print("args = %s" % args)

    parsed_known = parser.parse_args(args)

    return parsed_known


def main(args):

    parsed_known_args = parse_args(args)
    print("parsed_known_args %s" % parsed_known_args)

    # sys.exit(1)

    if USE_LOOM_ADDON:
        # Do we also have to disable it again?
        bpy.ops.preferences.addon_enable(module="loom")

    _blend_file: str = os.environ["MOVIE_NIGHT_BLEND_FILE"]
    blend_file: pathlib.Path = pathlib.Path(_blend_file)

    assert blend_file.exists(), "Blend file %s does not exist" % blend_file.as_posix()

    bpy.ops.wm.open_mainfile(
        filepath=blend_file.as_posix()
    )

    # frames = os.environ["FRAMES"]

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
    # bpy.data.scenes["Scene"].loom.frame_input = bpy.context.scene.frame_current
    # bpy.data.scenes["Scene"].loom.command_line = False

    # Todo:
    #  - [x] use absoute path for MOVIE_NIGHT_TEXTURE node
    #  - [x] publish to Ayon
    #  - [ ] publish `.xcf` workfile (is source for `date` and `movie night` textures) to Ayon
    #        `/home/michael/Documents/Obsidian/Michael/Projects/Ap n Daun Movie Night/fonts/kalieb_luxury_font_purchased_003.xcf`
    # bpy.data.images["MOVIE_NIGHT_TEXTURE"].filepath = "/data/share/projects/ayon/MovieNight/shot/publish/texture/textureMovieNightFontTexture/hero/MoN_shot_textureMovieNightFontTexture_hero.png"

    # if OVERRIDE_LOOM_OUTPUT_PATHS:
    # movie_night_project: str = os.environ["MOVIE_NIGHT_PROJECT"]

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

    # Set EXR to Float (half)
    # - https://docs.blender.org/api/4.4/bpy.types.ImageFormatSettings.html?utm_source=blender-4.4.3#bpy.types.ImageFormatSettings.color_depth
    bpy.data.scenes["Scene"].render.image_settings.color_depth = "16"
    out_root = render_root.joinpath(
        "EXR",
        # "image.####.exr",  # padding only works when rendering "animation"
    )
    # bpy.data.scenes["Scene"].render.filepath = \
    #     render_root.joinpath(
    #         "EXR",
    #         "image.####.exr",  # padding only works when rendering "animation"
    #     ).as_posix()  # Todo: change the file name after test
    # Don't re-render if resulting file already exists
    bpy.data.scenes["Scene"].render.use_overwrite = False

    # THIS GETS DISABLED
    # bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.AND"].base_path = \
    #     render_root.joinpath(
    #         "AnD",
    #     ).as_posix()
    # This had no effect:
    # bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.AND"].save_as_render = False
    # This seems to have an effect:
    # - no effect if used individually?
    bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.AND"].mute = True

    # https://docs.blender.org/api/4.4/bpy.types.ImageFormatSettings.html?utm_source=blender-4.4.3#bpy.types.ImageFormatSettings.file_format
    bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.POSTER"].format.file_format = "PNG"
    # https://docs.blender.org/api/4.4/bpy.types.ImageFormatSettings.html?utm_source=blender-4.4.3#bpy.types.ImageFormatSettings.color_mode
    bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.POSTER"].format.color_mode = "RGB"
    bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.POSTER"].format.color_depth = "8"
    # https://docs.blender.org/api/4.4/bpy.types.ImageFormatSettings.html?utm_source=blender-4.4.3#bpy.types.ImageFormatSettings.compression
    bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.POSTER"].format.compression = 0
    # Set base_path here.
    # final file name will be provided in the render function
    bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.POSTER"].base_path = \
        render_root.joinpath(
            "Poster",
            #"image.####.png",
        ).as_posix()

    # As a next step:
    # Instead of handing it over to Loom, we could set
    # the correct output paths here and get rid or the
    # wrapper script again. But that's just
    # an idea with no proof of concept yet.
    #
    #
    # This is the full EXR and is the basis for comp further down
    # the pipeline
    # bpy.data.scenes["Scene"].render.filepath
    # bpy.data.scenes["Scene"].render.use_overwrite <= potentially disable
    #
    # FILE_OUTPUT.POSTER
    # bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.POSTER"].name str
    # bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.POSTER"].base_path str
    #
    # FILE_OUTPUT.AND
    # We probably don't even need that: bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.AND"].save_as_render bool
    # - [ ] let's disable this and see if it causes problems
    # bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.AND"].name str
    # bpy.data.scenes["Scene"].node_tree.nodes["FILE_OUTPUT.AND"].base_path str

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

    # Reduce samples and disable Denoiser
    # # Viewport
    bpy.data.scenes["Scene"].cycles.use_preview_denoising = bool(int(os.environ["DENOISER_ENABLE"]))
    bpy.data.scenes["Scene"].cycles.preview_samples = int(os.environ["SAMPLES"])
    # # Render
    bpy.data.scenes["Scene"].cycles.use_denoising = bool(int(os.environ["DENOISER_ENABLE"]))
    bpy.data.scenes["Scene"].cycles.samples = int(os.environ["SAMPLES"])

    # Disable Motion Blur
    bpy.data.scenes["Scene"].render.use_motion_blur = bool(int(os.environ["MOTION_BLUR_ENABLE"]))

    # Resolutiton Scale (Default 200%)
    # other values result in misalignment, but for testing ok.
    bpy.data.scenes["Scene"].render.resolution_percentage = int(os.environ["RESOLUTION_PERCENTAGE"])

    # bpy.data.scenes["Scene"].frame_start =
    # bpy.data.scenes["Scene"].frame_end =

    # bpy.data.scenes["Scene"].loom.frame_input = False
    # bpy.data.scenes["Scene"].loom.command_line = False

    # Example render commands via loom
    # bpy.ops.render.image_sequence(frames="1001", isolate_numbers=False, render_silent=False, validate_scene=False)
    # command Line
    # bpy.ops.loom.render_terminal(frames="1001", threads=8, isolate_numbers=False, render_preset="EMPTY")
    # --python-expr import bpy;bpy.render.image_sequence(frames='1001', isolate_numbers=False, render_silent=True, digits=4, render_preset='EMPTY')

    # bpy.ops.loom.guess_frames()

    # # Disable GPU for Minions
    # # COMPAT_ENGINES = {
    # #    'BLENDER_RENDER',
    # #    'BLENDER_EEVEE_NEXT',
    # #    'BLENDER_WORKBENCH',
    # # }
    # bpy.data.scenes["Scene"].render.engine = 'BLENDER_RENDER'

    # preferences = bpy.context.preferences
    # cycles_preferences = preferences.addons["cycles"].preferences
    # cycles_preferences.refresh_devices()
    # devices = cycles_preferences.devices

    # device_types = ['NONE', 'CUDA', 'OPTIX', 'HIP', 'ONEAPI']
    # cycles_preferences.compute_device_type = 'NONE'
    # print(f"{cycles_preferences.compute_device_type = }")

    # if not devices:
    #     raise RuntimeError("Unsupported device type")
    # activated_gpus = []


    # cycles_device_types = ['CPU', 'GPU']
    # bpy.data.scenes["Scene"].cycles.device = 'CPU'

    # for device in devices:
    #     print(f"{device = }")
        # if device.type == "GPU":
        #     device.use = False
        #     # activated_gpus.append(device.name)
        # else:
        #     device.use = True
        #
        # print(f"{device.name} [{list(devices).index(device)}] enabled: {device.use}")

    # bpy.context.scene.cycles.device = "CPU"

    # print(f"Activated GPUs: {activated_gpus}")

    if USE_LOOM_ADDON:
        bpy.ops.render.image_sequence(
            # We want to render every frame for the entire range specified
            # frame splitting and jumping is performed by Deadline
            # anyway. Something like:
            # "1001-1059x16,1001-1059x8,1001-1059x4,1001-1059x2,1001-1059x1"
            frames=f"{os.environ['LOOM_FRAME_START']}-{os.environ['LOOM_FRAME_END']}",
            isolate_numbers=False,
            render_silent=True,
            digits=4,
            validate_scene=False,
            render_preset='EMPTY',
        )

        bpy.ops.preferences.addon_disable(module="loom")

    else:
        for frame in range(parsed_known_args.frame_start, parsed_known_args.frame_end+1):
            # https://docs.blender.org/api/4.5/bpy.ops.render.html#bpy.ops.render.render
            bpy.data.scenes["Scene"].frame_set(frame)
            # write_still=True implies that no automatic frame numbering
            # will be applied. We must take care of this manually.
            bpy.data.scenes["Scene"].render.filepath = out_root.joinpath(
                # f"image.{frame:04d}.exr"
                f"image.{frame}.exr"
            ).as_posix()
            # write_still=False will not write the EXR
            bpy.ops.render.render(
                write_still=True,
            )


# with xterm
# nix run github:michimussato/flake-prod#blender-4-4-3-app-xvfb -- -b /data/share/projects/ayon/MovieNight/shot/work/rendering/MoN_shot_rendering_v045_4-4-3.blend --python-expr import bpy;bpy.ops.render.image_sequence(frames='1001', isolate_numbers=False, render_silent=True, digits=4, render_preset='EMPTY')
# Problem with $@/$* ???:
# argv[0] = /data/share/tools/blender-4.4.3-linux-x64/blender
# argv[1] = --python-use-system-env
# argv[2] = --enable-autoexec
# argv[3] = --verbose
# argv[4] = 4
# argv[5] = --debug
# argv[6] = --debug-cycles
# argv[7] = --debug-ffmpeg
# argv[8] = -b
# argv[9] = /data/share/projects/ayon/MovieNight/shot/work/rendering/MoN_shot_rendering_v045_4-4-3.blend
# argv[10] = --python-expr
# argv[11] = import
# argv[12] = bpy;bpy.ops.render.image_sequence(frames="1001",
# argv[13] = isolate_numbers=False,
# argv[14] = render_silent=True,
# argv[15] = digits=4,
# argv[16] = render_preset="EMPTY")


# This would be better
# argv[10] = --python-expr
# argv[11] = import bpy;bpy.ops.render.image_sequence(frames='1001', isolate_numbers=False, render_silent=True, digits=4, render_preset='EMPTY')


# nix develop github:michimussato/flake-prod#blender-4-4-3-devshell
# fhs
# blender --background /data/share/projects/ayon/MovieNight/shot/work/rendering/MoN_shot_rendering_v045_4-4-3.blend --python-expr "import bpy;bpy.ops.render.image_sequence(frames='1021', isolate_numbers=False, render_silent=True, digits=4, render_preset='EMPTY')"
# for f in {1040..1049}; do blender --background /data/share/projects/ayon/MovieNight/shot/work/rendering/MoN_shot_rendering_v045_4-4-3.blend --python-expr "import bpy;bpy.ops.render.image_sequence(frames=\"${f}\", isolate_numbers=False, render_silent=True, digits=4, render_preset='EMPTY')"; done

# I don't know how to provide a space separated --python-expr as a single argument
# to Deadline. Deadline always splits it into multiple arguments.


if __name__ == "__main__":
    main(sys.argv[1:])

#!/usr/bin/env bash

# This is not used anymore but we
# keep it for reference
#
# When the loom addon is used, we implement
# this wrapper. Usage:
# loom_wrapper.sh --loom-frame-start=1001 --loom-frame-end=1010
#
# We the MUST not specify blender native args, such as
# --frame-start
# --frame-end
# --render-anim
# --render-frame
# etc.
# as shown in the exec command further down

# An alternative:
# - https://stackoverflow.com/a/10863965/2207196
# - https://stackoverflow.com/a/71455504/2207196

# wrapper is now fully obsolete

export LOOM_FRAME_START
export LOOM_FRAME_END

# https://stackoverflow.com/a/14203146/2207196
for i in "$@"; do
  case $i in
    --loom-frame-start=*)
      LOOM_FRAME_START="${i#*=}"
      shift # past argument=value
      ;;
    --loom-frame-end=*)
      LOOM_FRAME_END="${i#*=}"
      shift # past argument=value
      ;;
    -*|--*)
      echo "Unknown option $i"
      exit 1
      ;;
    *)
      ;;
  esac
done


exec /run/current-system/sw/bin/nix \
    run ${FLAKE_PROD_APP} \
    -- \
        --background ${MOVIE_NIGHT_BLEND_FILE} \
        --python ${MOVIE_NIGHT_PY_SCRIPT}

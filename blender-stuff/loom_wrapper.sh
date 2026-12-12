#!/usr/bin/env bash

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

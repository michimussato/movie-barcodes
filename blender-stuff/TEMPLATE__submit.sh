#!/usr/bin/env bash

echo "This script is not ready for execution"
exit 1

# MainRender
curl \
    --json @job_info_MainRender.json \
    http://miniboss.meemoo.lan:8899/api/jobs | jq --raw-output '._id'

# GifRender
# Fetch parent JobID first
curl \
    --json @job_info_GifRender.json \
    http://miniboss.meemoo.lan:8899/api/jobs
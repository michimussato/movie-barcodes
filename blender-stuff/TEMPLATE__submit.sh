#!/usr/bin/env bash

echo "This script is not ready for execution. Set dependency Manually for now."
exit 1

# MainRender
curl \
    --json @job_info_MainRender.json \
    http://miniboss.meemoo.lan:8899/api/jobs | jq --raw-output '._id'

# GifRender
# Fetch parent JobID first
curl \
    --json @job_info_GifRender_LQ.json \
    http://miniboss.meemoo.lan:8899/api/jobs | jq
curl \
    --json @job_info_GifRender_HQ.json \
    http://miniboss.meemoo.lan:8899/api/jobs | jq

#!/bin/sh
set -eu

cli="$1"
sample_json="$2"
ssv_json="$3"
gmc_json="$4"

sample_output="$($cli "$sample_json")"
echo "$sample_output" | grep -q "frame=0 det=0 track_id=1 state=NEW occluded=0"
echo "$sample_output" | grep -q "frame=1 det=0 track_id=1 state=MATCHED occluded=0"

ssv_output="$($cli "$ssv_json")"
echo "$ssv_output" | grep -q "frame=0 det=0 track_id=1 state=NEW occluded=0 class_id=1"
echo "$ssv_output" | grep -q "frame=1 det=0 track_id=1 state=MATCHED occluded=1 class_id=1"
if echo "$ssv_output" | grep -q "frame=2"; then
  exit 1
fi
echo "$ssv_output" | grep -q "frame=3 det=0 track_id=1 state=MATCHED occluded=0 class_id=1"
echo "$ssv_output" | grep -q "frame=4 det=0 track_id=2 state=NEW occluded=0 class_id=2"

gmc_output="$($cli "$gmc_json")"
echo "$gmc_output" | grep -q "frame=0 det=0 track_id=1 state=NEW occluded=0 class_id=1"
echo "$gmc_output" | grep -q "frame=1 det=0 track_id=1 state=MATCHED occluded=0 class_id=1"

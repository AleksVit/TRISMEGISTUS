#!/bin/bash -ue
validate_spec.py \
    --config t7_gfp.yaml \
    --n-cells 12 \
    --grid-points 72 \
    --out-spec validated_spec.json \
    --out-baseline openloop_baseline.json

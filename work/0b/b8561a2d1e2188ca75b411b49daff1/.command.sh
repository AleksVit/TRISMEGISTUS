#!/bin/bash -ue
oracle_calibrator.py \
    --spec validated_spec.json \
    --baseline openloop_baseline.json \
    --n-cells 24 \
    --n-knots 12 \
    --out-oracle oracle_profile.json \
    --out-corridors calibrated_corridors.json

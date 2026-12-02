#!/bin/bash -ue
evolve_island.py \
    --spec validated_spec.json \
    --oracle oracle_profile.json \
    --corridors calibrated_corridors.json \
    --branch branch_a_low_burden \
    --seed 1 \
    --sa-steps 30 \
    --k-scout 3 \
    --k-audit 12 \
    --plant-uncertainty 0.20 \
    --ctrl-uncertainty 0.15 \
    --out candidates_branch_a_low_burden_island_1.json

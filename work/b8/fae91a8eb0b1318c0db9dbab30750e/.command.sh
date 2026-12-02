#!/bin/bash -ue
evolve_island.py \
    --spec validated_spec.json \
    --oracle oracle_profile.json \
    --corridors calibrated_corridors.json \
    --branch branch_b_strict_noise \
    --seed 1 \
    --sa-steps 30 \
    --k-scout 3 \
    --k-audit 12 \
    --plant-uncertainty 0.20 \
    --ctrl-uncertainty 0.15 \
    --out candidates_branch_b_strict_noise_island_1.json

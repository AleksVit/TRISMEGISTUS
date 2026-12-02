#!/bin/bash -ue
pareto_audit.py \
    --spec validated_spec.json \
    --oracle oracle_profile.json \
    --corridors calibrated_corridors.json \
    --parts igem_parts_library.json \
    --candidates candidates_branch_a_low_burden_island_1.json candidates_branch_a_low_burden_island_2.json candidates_branch_b_strict_noise_island_2.json candidates_branch_b_strict_noise_island_1.json \
    --n-final-cells 32 \
    --plant-uncertainty 0.20 \
    --ctrl-uncertainty 0.15 \
    --out-json pareto_front_circuits.json \
    --out-report pareto_tradeoff_report.md

plot_results.py \
    --spec validated_spec.json \
    --baseline openloop_baseline.json \
    --oracle oracle_profile.json \
    --corridors calibrated_corridors.json \
    --pareto pareto_front_circuits.json \
    --n-cells 32 \
    --outdir figures

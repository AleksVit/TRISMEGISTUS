nextflow.enable.dsl = 2

process VALIDATE_AND_OPENLOOP {
    tag "${spec_file.baseName}"
    publishDir "${params.outdir}/01_spec_audit", mode: 'copy'

    input:
    path spec_file

    output:
    path "validated_spec.json", emit: spec
    path "openloop_baseline.json", emit: baseline

    script:
    """
    validate_spec.py \\
        --config ${spec_file} \\
        --n-cells ${params.openloop_cells} \\
        --grid-points ${params.grid_points} \\
        --out-spec validated_spec.json \\
        --out-baseline openloop_baseline.json
    """
}

process ORACLE_AND_NOISE_FLOOR {
    tag "${spec.baseName}"
    publishDir "${params.outdir}/02_oracle", mode: 'copy'

    input:
    path spec
    path baseline

    output:
    tuple path(spec), path("oracle_profile.json"), path("calibrated_corridors.json"), emit: oracle_bundle

    script:
    """
    oracle_calibrator.py \\
        --spec ${spec} \\
        --baseline ${baseline} \\
        --n-cells ${params.oracle_cells} \\
        --n-knots ${params.oracle_knots} \\
        --out-oracle oracle_profile.json \\
        --out-corridors calibrated_corridors.json
    """
}

process EVOLVE_ISLAND {
    tag "${branch}_island_${island_id}"
    publishDir "${params.outdir}/03_evolution/${branch}", mode: 'copy'

    input:
    tuple path(spec), path(oracle), path(corridors), val(branch), val(island_id)

    output:
    path "candidates_${branch}_island_${island_id}.json", emit: candidates

    script:
    """
    evolve_island.py \\
        --spec ${spec} \\
        --oracle ${oracle} \\
        --corridors ${corridors} \\
        --branch ${branch} \\
        --seed ${island_id} \\
        --sa-steps ${params.sa_steps} \\
        --k-scout ${params.k_scout} \\
        --k-audit ${params.k_audit} \\
        --plant-uncertainty ${params.plant_uncertainty} \\
        --ctrl-uncertainty ${params.ctrl_uncertainty} \\
        --out candidates_${branch}_island_${island_id}.json
    """
}

process PARETO_PART_AUDIT {
    tag "pareto_final"
    publishDir "${params.outdir}/04_pareto_results", mode: 'copy'

    input:
    path spec
    path baseline
    path oracle
    path corridors
    path parts_lib
    path all_candidates

    output:
    path "pareto_front_circuits.json"
    path "pareto_tradeoff_report.md"
    path "figures/*.png"

    script:
    """
    pareto_audit.py \\
        --spec ${spec} \\
        --oracle ${oracle} \\
        --corridors ${corridors} \\
        --parts ${parts_lib} \\
        --candidates ${all_candidates} \\
        --n-final-cells ${params.n_final_cells} \\
        --plant-uncertainty ${params.plant_uncertainty} \\
        --ctrl-uncertainty ${params.ctrl_uncertainty} \\
        --out-json pareto_front_circuits.json \\
        --out-report pareto_tradeoff_report.md

    plot_results.py \\
        --spec ${spec} \\
        --baseline ${baseline} \\
        --oracle ${oracle} \\
        --corridors ${corridors} \\
        --pareto pareto_front_circuits.json \\
        --n-cells ${params.n_final_cells} \\
        --outdir figures
    """
}

workflow {
    spec_ch  = Channel.fromPath(params.config, checkIfExists: true)
    parts_ch = Channel.fromPath(params.parts_lib, checkIfExists: true)

    VALIDATE_AND_OPENLOOP(spec_ch)
    ORACLE_AND_NOISE_FLOOR(VALIDATE_AND_OPENLOOP.out.spec, VALIDATE_AND_OPENLOOP.out.baseline)

    branches_ch = Channel.of('branch_a_low_burden', 'branch_b_strict_noise')
    islands_ch  = Channel.of(1..params.n_islands)

    evolve_tasks_ch = ORACLE_AND_NOISE_FLOOR.out.oracle_bundle
        .combine(branches_ch)
        .combine(islands_ch)

    EVOLVE_ISLAND(evolve_tasks_ch)

    ORACLE_AND_NOISE_FLOOR.out.oracle_bundle.map { it[0] }.set { spec_ready }
    ORACLE_AND_NOISE_FLOOR.out.oracle_bundle.map { it[1] }.set { oracle_ready }
    ORACLE_AND_NOISE_FLOOR.out.oracle_bundle.map { it[2] }.set { corridors_ready }

    PARETO_PART_AUDIT(
        spec_ready,
        VALIDATE_AND_OPENLOOP.out.baseline,
        oracle_ready,
        corridors_ready,
        parts_ch,
        EVOLVE_ISLAND.out.candidates.collect()
    )
}

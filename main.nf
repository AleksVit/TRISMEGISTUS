nextflow.enable.dsl = 2

process VALIDATE_AND_OPENLOOP {
    tag "${spec_file.baseName}"
    publishDir "${params.outdir}/01_spec_audit", mode: 'copy'

    input:
    path spec_file
    path parts_lib

    output:
    path "validated_spec.json", emit: spec
    path "openloop_baseline.json", emit: baseline

    script:
    """
    validate_spec.py \\
        --config ${spec_file} \\
        --parts ${parts_lib} \\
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
        --corridor-center ${params.corridor_center} \\
        --out-oracle oracle_profile.json \\
        --out-corridors calibrated_corridors.json
    """
}

process TRAIN_SUPERGRAPH {
    tag "supergraph_${params.supergraph_profile}"
    publishDir "${params.outdir}/03_supergraph", mode: 'copy'

    input:
    tuple path(spec), path(oracle), path(corridors)

    output:
    tuple path(spec), path(oracle), path(corridors), path("supergraph_candidates.json"), emit: candidates_bundle
    path "supergraph_report.md", emit: report

    script:
    def oracle_tgt_flag = params.use_oracle_target ? "--use-oracle-target" : ""
    def max_port_flag   = params.max_portfolios ? "--max-portfolios ${params.max_portfolios}" : ""
    """
    train_supergraph.py \\
        --spec ${spec} \\
        --oracle ${oracle} \\
        ${oracle_tgt_flag} \\
        --grid-points ${params.grid_points} \\
        --profile ${params.supergraph_profile} \\
        --activate-gain ${params.activate_gain} \\
        --srna-deg-rate ${params.srna_deg_rate} \\
        --top-k ${params.supergraph_top_k} \\
        ${max_port_flag} \\
        --out-candidates supergraph_candidates.json \\
        --out-report supergraph_report.md
    """
}

process DENOISE_CONTROLLER {
    tag "intrinsic_denoise"
    publishDir "${params.outdir}/04_denoising", mode: 'copy'

    input:
    tuple path(spec), path(oracle), path(corridors), path(s3_candidates)

    output:
    tuple path(spec), path(oracle), path(corridors), path("denoised_candidates.json"), emit: denoised_bundle
    path "denoising_report.md", emit: report

    script:
    def skip_lna_flag = params.skip_lna ? "--no-lna" : ""
    def skip_all_flag = params.skip_denoising ? "--skip-denoising" : ""
    """
    denoise_controller.py \\
        --spec ${spec} \\
        --candidates ${s3_candidates} \\
        --oracle ${oracle} \\
        --top-k ${params.denoise_top_k} \\
        --lna-steps ${params.lna_steps} \\
        --crn-cells ${params.crn_cells} \\
        --val-cells ${params.val_cells} \\
        --trssa-evals ${params.trssa_evals} \\
        ${skip_lna_flag} \\
        ${skip_all_flag} \\
        --out-denoised denoised_candidates.json \\
        --out-report denoising_report.md
    """
}

process PARETO_PART_AUDIT {
    tag "pareto_final"
    publishDir "${params.outdir}/05_pareto_results", mode: 'copy'

    input:
    tuple path(spec), path(oracle), path(corridors), path(denoised_json)
    path baseline
    path parts_lib
    path extra_parts

    output:
    path "pareto_front_circuits.json", emit: pareto_json
    path "pareto_tradeoff_report.md", emit: report
    path "figures/*.png", emit: figures

    script:
    def denoised_flag = denoised_json ? "--denoised ${denoised_json}" : ""
    def extra_list = (extra_parts instanceof Collection)
        ? extra_parts.findAll { it }
        : (extra_parts ? [extra_parts] : [])
    def extra_flag = extra_list
        ? "--extra-parts ${extra_list.collect { "'${it}'" }.join(' ')}"
        : ""
    def pairing_flag = params.pairing_mode ? "--pairing-mode ${params.pairing_mode}" : ""
    """
    pareto_audit.py \\
        --spec ${spec} \\
        --oracle ${oracle} \\
        --parts ${parts_lib} \\
        ${extra_flag} \\
        ${pairing_flag} \\
        ${denoised_flag} \\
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
    parts_ch = Channel.fromPath(params.parts_lib, checkIfExists: true).first()
    def extra_list = params.extra_parts
        ? params.extra_parts.toString().split(',').collect { it.trim() }.findAll { it }
        : []
    extra_parts_ch = extra_list
        ? Channel.fromPath(extra_list, checkIfExists: true).collect()
        : Channel.value([])

    VALIDATE_AND_OPENLOOP(spec_ch, parts_ch)
    ORACLE_AND_NOISE_FLOOR(VALIDATE_AND_OPENLOOP.out.spec, VALIDATE_AND_OPENLOOP.out.baseline)

    // Skip Stage 3-4 automatically when design_mode == 'evaluate'
    oracle_branched = ORACLE_AND_NOISE_FLOOR.out.oracle_bundle.branch { spec, oracle, corridors ->
        def parsed = new groovy.json.JsonSlurper().parseText(spec.text)
        def mode   = parsed?.interface?.design_mode ?: 'synthesize'
        evaluate: mode == 'evaluate'
        evolve:   true
    }

    TRAIN_SUPERGRAPH(oracle_branched.evolve)
    DENOISE_CONTROLLER(TRAIN_SUPERGRAPH.out.candidates_bundle)

    evaluate_audit_ch = oracle_branched.evaluate
        .map { spec, oracle, corridors -> tuple(spec, oracle, corridors, []) }

    audit_inputs_ch = DENOISE_CONTROLLER.out.denoised_bundle.mix(evaluate_audit_ch)

    PARETO_PART_AUDIT(
        audit_inputs_ch,
        VALIDATE_AND_OPENLOOP.out.baseline.first(),
        parts_ch,
        extra_parts_ch
    )
}

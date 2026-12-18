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
    def parts_flag = parts_lib ? "--parts '${parts_lib}'" : ""
    """
    validate_spec.py \\
        --config ${spec_file} \\
        ${parts_flag} \\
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
    path parts_lib
    path extra_parts

    output:
    tuple path(spec), path(oracle), path(corridors), path("supergraph_candidates.json"), emit: candidates_bundle
    path "supergraph_report.md", emit: report

    script:
    def parts_flag = parts_lib ? "--parts '${parts_lib}'" : ""
    def extra_list = (extra_parts instanceof Collection)
        ? extra_parts.findAll { it }
        : (extra_parts ? [extra_parts] : [])
    def extra_flag = extra_list
        ? "--extra-parts ${extra_list.collect { "'${it}'" }.join(' ')}"
        : ""
    def replace_flag = (params.replace_base == null)
        ? ""
        : (params.replace_base ? "--replace-base" : "--no-replace-base")
    def exclude_list = (params.exclude_parts instanceof Collection)
        ? params.exclude_parts.collect { it.toString().trim() }.findAll { it }
        : (params.exclude_parts ? params.exclude_parts.toString().split(/[,;\s]+/).collect { it.trim() }.findAll { it } : [])
    def exclude_flag = exclude_list
        ? "--exclude-parts ${exclude_list.collect { "'${it}'" }.join(' ')}"
        : ""
    def pairing_flag       = params.pairing_mode ? "--pairing-mode ${params.pairing_mode}" : ""
    def bounds_margin_flag = (params.bounds_log_margin != null) ? "--bounds-log-margin ${params.bounds_log_margin}" : ""
    def oracle_tgt_flag    = params.use_oracle_target ? "--use-oracle-target" : ""
    def max_port_flag      = (params.max_portfolios != null && params.max_portfolios.toInteger() > 0)
        ? "--max-portfolios ${params.max_portfolios}"
        : ""
    """
    train_supergraph.py \\
        --spec ${spec} \\
        --oracle ${oracle} \\
        ${parts_flag} \\
        ${extra_flag} \\
        ${replace_flag} \\
        ${exclude_flag} \\
        ${pairing_flag} \\
        ${bounds_margin_flag} \\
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
    path parts_lib
    path extra_parts

    output:
    tuple path(spec), path(oracle), path(corridors), path("denoised_candidates.json"), emit: denoised_bundle
    path "denoising_report.md", emit: report

    script:
    def parts_flag = parts_lib ? "--parts '${parts_lib}'" : ""
    def extra_list = (extra_parts instanceof Collection)
        ? extra_parts.findAll { it }
        : (extra_parts ? [extra_parts] : [])
    def extra_flag = extra_list
        ? "--extra-parts ${extra_list.collect { "'${it}'" }.join(' ')}"
        : ""
    def k_weight_flag = (params.k_bound_weight != null) ? "--k-bound-weight ${params.k_bound_weight}" : ""
    def k_margin_flag = (params.k_bound_margin != null) ? "--k-bound-margin ${params.k_bound_margin}" : ""
    def oracle_tgt_flag = (params.use_oracle_target == null)
        ? ""
        : (params.use_oracle_target ? "--use-oracle-target" : "--no-use-oracle-target")
    def skip_lna_flag = params.skip_lna ? "--no-lna" : ""
    def skip_all_flag = params.skip_denoising ? "--skip-denoising" : ""
    """
    denoise_controller.py \\
        --spec ${spec} \\
        --candidates ${s3_candidates} \\
        --oracle ${oracle} \\
        ${parts_flag} \\
        ${extra_flag} \\
        ${k_weight_flag} \\
        ${k_margin_flag} \\
        ${oracle_tgt_flag} \\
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
    def parts_flag    = parts_lib ? "--parts '${parts_lib}'" : ""
    def extra_list    = (extra_parts instanceof Collection)
        ? extra_parts.findAll { it }
        : (extra_parts ? [extra_parts] : [])
    def extra_flag = extra_list
        ? "--extra-parts ${extra_list.collect { "'${it}'" }.join(' ')}"
        : ""
    def replace_flag = (params.replace_base == null)
        ? ""
        : (params.replace_base ? "--replace-base" : "--no-replace-base")
    def exclude_list = (params.exclude_parts instanceof Collection)
        ? params.exclude_parts.collect { it.toString().trim() }.findAll { it }
        : (params.exclude_parts ? params.exclude_parts.toString().split(/[,;\s]+/).collect { it.trim() }.findAll { it } : [])
    def exclude_flag = exclude_list
        ? "--exclude-parts ${exclude_list.collect { "'${it}'" }.join(' ')}"
        : ""
    def pairing_flag       = params.pairing_mode ? "--pairing-mode ${params.pairing_mode}" : ""
    def bounds_margin_flag = (params.bounds_log_margin != null) ? "--bounds-log-margin ${params.bounds_log_margin}" : ""
    def clip_hill_n_flag   = params.clip_hill_n ? "--clip-hill-n" : ""
    """
    pareto_audit.py \\
        --spec ${spec} \\
        --oracle ${oracle} \\
        ${parts_flag} \\
        ${extra_flag} \\
        ${replace_flag} \\
        ${exclude_flag} \\
        ${pairing_flag} \\
        ${bounds_margin_flag} \\
        ${clip_hill_n_flag} \\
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
    def extra_paths = (params.extra_parts instanceof Collection)
        ? params.extra_parts.collect { it.toString().trim() }.findAll { it }
        : (params.extra_parts ? params.extra_parts.toString().split(',').collect { it.trim() }.findAll { it } : [])

    if (!params.parts_lib && !extra_paths) {
        error "Specify --parts_lib and/or --extra_parts (with --replace_base true)."
    }
    if (params.replace_base == true && !extra_paths) {
        error "--replace_base true requires --extra_parts to be provided."
    }

    spec_ch = Channel.fromPath(params.config, checkIfExists: true)
    parts_ch = params.parts_lib
        ? Channel.fromPath(params.parts_lib, checkIfExists: true).first()
        : Channel.value([])
    extra_parts_ch = extra_paths
        ? Channel.fromPath(extra_paths, checkIfExists: true).collect()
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

    TRAIN_SUPERGRAPH(oracle_branched.evolve, parts_ch, extra_parts_ch)
    DENOISE_CONTROLLER(TRAIN_SUPERGRAPH.out.candidates_bundle, parts_ch, extra_parts_ch)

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

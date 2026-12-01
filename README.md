TRISMEGISTUS

Trajectory-Regulated In-Silico Modeling & Evolution of Genetic Interface & Synthetic Topologies Under Stochasticity

TRISMEGISTUS is a host-aware, bi-level evolutionary framework and Nextflow DSL2 pipeline for the de novo synthesis of closed-loop genetic controllers. Instead of re-engineering native cellular pathways, TRISMEGISTUS treats the host cell as a fixed, noisy, resource-limited "plant" ($\mathcal{P}$) and automatically evolves a modular external controller ($\mathcal{C}$) wired into native sensors and actuators ($\mathcal{I}$) to steer single-cell trajectories along user-defined time profiles.

Core Capabilities & Architecture

Unlike static logic compilers (such as Cello) or deterministic ODE optimizers, TRISMEGISTUS accounts for low-copy-number molecular noise, transcriptional/translational delays, and shared cellular resource bottlenecks:

Structural Audit & Timescale Filtering (VALIDATE_AND_OPENLOOP):

Checks structural controllability and observability across the reaction stoichiometry graph (Lin's structural criterion) before running any simulations.

Simulates the uncontrolled (Open Loop) stochastic ensemble to establish baseline operating ranges.

Passes ideal user-defined target curves $y_{\text{ideal}, i}(t)$ through a first-order physical relaxation filter ($\tau_i \dot{y}_{\text{ref}, i} + y_{\text{ref}, i} = y_{\text{ideal}, i}(t)$) matched to each variable's characteristic timescale $\tau_i$.

Biophysically-Constrained Oracle & Noise-Floor Calibration (ORACLE_AND_NOISE_FLOOR):

Computes an idealized, inertia-limited control signal $\mathbf{u}^*(t)$ on a fast ODE model to verify whether the target trajectory is physically reachable by the cell.

Runs exact stochastic simulation (RSSA for 0D systems or spatial tRSSA for chemotaxis gradients) driven by $\mathbf{u}^*(t)$ to measure the irreducible intrinsic noise floor of the plant $\sigma_{\text{plant}}(t \mid \mathbf{u}^*)$ and calibrate adaptive "breathing" tolerance corridors $\delta_i(t)$.

Two-Branch Multi-Fidelity Evolution (EVOLVE_ISLAND):

Branch A (branch_a_low_burden): Prioritizes minimal genetic complexity and low host resource consumption ($\Phi_{\text{TX}}, \Phi_{\text{TL}}$), tolerating natural noise on transient intervals.

Branch B (branch_b_strict_noise): Enforces tight corridor tracking across the entire time horizon $[0, T]$, driving evolution to assemble fast sRNA regulators ($\tau \sim 2\text{–}5\text{ min}$, zero ribosome load) or stoichiometric sequestration motifs to actively suppress cell-to-cell variance.

Uses a cascade filter (ODE + Jacobian stability check $\to$ $K=4$ stochastic scout $\to$ $K=48$ robust audit with simultaneous $\pm 20\%$ plant and $\pm 15\%$ controller parameter randomization).

Part Matching & Pareto Audit (PARETO_PART_AUDIT):

Maps continuous kinetic parameters $(\alpha, K, n, \gamma)$ to characterized biological parts (promoters, RBSs, sRNAs, ssrA degradation tags) and outputs a Pareto front illustrating trade-offs between resource burden, noise suppression, and circuit complexity.

Installation & Quick Start

Prerequisites

Nextflow (>= 23.04.0)

Python (>= 3.11) with numpy, scipy, numba, pyyaml, matplotlib (or Conda / Docker)

Setup

git clone git@github.com:AleksVit/TRISMEGISTUS.git
cd TRISMEGISTUS

# Create environment via Conda (optional if running with -profile conda)
conda env create -f environment.yml
conda activate biocontroller


Running the Pipeline

Smoke Test (-profile test): Runs a fast, lightweight check (< 1 minute) to verify dependencies and YAML syntax:

nextflow run main.nf -profile test


Standard Local Run: Executes the full multi-island synthesis on your system configuration:

nextflow run main.nf --config systems/t7_gfp.yaml --outdir results/t7_run


Using Conda, Docker, or SLURM:

nextflow run main.nf -profile conda --config systems/t7_gfp.yaml
nextflow run main.nf -profile slurm --config systems/chemotaxis_grad.yaml


Resuming Cached Runs: Nextflow caches expensive steps (ORACLE_AND_NOISE_FLOOR, individual islands). If you tweak Pareto weights or part libraries, resume without recomputing from scratch:

nextflow run main.nf --config systems/t7_gfp.yaml -resume


Input YAML Configuration Syntax

Biological models and control objectives are defined declaratively in a single YAML file passed via --config. Every configuration file consists of five top-level sections: host, species, parameters, reactions, interface, and objective.

1. host — Cellular Environment & Resource Pools

Defines global physiological parameters of the host organism:

host:
  mu_max: 1.04                 # Maximum cell division rate [1/h] (scaled dynamically by free ribosomes Phi_TL)
  v_cell_fL: 1.0               # Effective cell volume [fL]
  k_rnase_saturation: 500.0    # Michaelis-Menten saturation threshold of RNase E / Hfq for sRNA [molecules/cell]
  spatial_field: null          # null for 0D well-mixed models; expression/grid for 1D/2D chemotaxis


2. species & parameters — Molecular Components

Each entry in species defines a state variable, its initial molecule count, characteristic relaxation timescale (tau_min), and metabolic load weights on the transcription (w_tx) and translation (w_tl) resource buses:

$$\Phi_{\text{TX}} = \frac{1}{1 + \sum_i w^{\text{TX}}_i x_i}, \qquad \Phi_{\text{TL}} = \frac{1}{1 + \sum_i w^{\text{TL}}_i x_i}$$

species:
  - name: T7_RNAP
    x0: 20.0                   # Initial copy number [molecules/cell]
    tau_min: 35.0              # Characteristic relaxation timescale [min]
    w_tx: 0.02                 # Transcriptional burden weight (RNAP pool)
    w_tl: 0.05                 # Translational burden weight (Ribosome pool)

  - name: mRNA_G
    x0: 1.0
    tau_min: 3.0
    w_tx: 0.04
    w_tl: 0.12

  - name: GFP_sol
    x0: 0.0
    tau_min: 40.0
    w_tx: 0.0
    w_tl: 0.0

parameters:
  k_tx_gfp: 120.0              # Nominal kinetic constants [1/h or molecules/h]
  deg_mrna: 12.0               # (Perturbed by ±20% during Domain Randomization)


3. reactions — Stoichiometry & Propensity Laws

Reactions are written in human-readable stoichiometry maps. Inside rate, you may reference any species name, parameter name, and the built-in dynamic host variables phi_tx, phi_tl, and mu ($\mu = \mu_{\max} \cdot \Phi_{\text{TL}}$):

reactions:
  - id: R2_tx_mRNA
    reactants: {}
    products: { mRNA_G: 1 }
    rate: "k_tx_gfp * T7_RNAP * phi_tx"

  - id: R6_deg_mRNA
    reactants: { mRNA_G: 1 }
    products: {}
    rate: "(deg_mrna + mu) * mRNA_G"


4. interface — Controller Wiring & Biophysical Bounds

Specifies which plant species the controller can observe (sensors), which reactions/species it can modulate (actuators), and what synthetic parts are permitted:

interface:
  sensors: ["Stress", "GFP_sol"]
  actuators:
    - reaction: R2_tx_mRNA             # Transcriptional repression/activation via Hill function
      mode: repress                    # Options: 'repress', 'activate'
    - target_species: mRNA_G           # Direct stoichiometric co-degradation via antisense sRNA
      mode: srna_degrade
  library:
    allow_srna: true                   # Fast RNA regulators (tau ~ 2-5 min, w_tl = 0)
    allow_proteins: true               # Slower protein transcription factors (tau ~ 20-45 min)
    max_nodes: 3                       # Maximum synthetic regulator nodes
    max_edges: 5                       # Maximum regulatory interactions
    hill_n_bounds: [1.2, 3.8]          # Effective non-integer Hill cooperativity range
    ctrl_param_uncertainty: 0.15       # ±15% perturbation on controller part parameters


5. objective — Pointwise Trajectory Targets & Safety Ceilings

Objectives are evaluated at every grid point $t \in [0, T]$ rather than as a single terminal snapshot. Each item in targets pairs an observable expression (any algebraic combination of species) with a reference profile:

Analytical Formula (type: formula): Supports arithmetic (+, -, *, /, **), math functions (exp, sin, cos, log), time t, and bitwise boolean operators (>, <, &, |, ~) for specifying logic gates.

Numerical Table (type: table): Loads an arbitrary user-drawn trajectory from a two-column CSV file (time_min,value) and interpolates it onto the simulation grid.

objective:
  t_horizon_min: 720.0                 # Total simulation duration [min]

  targets:
    # 1. Analytical trajectory formula
    - name: "Soluble_GFP_Ramp"
      observable: "GFP_sol"
      weight: 1.0
      reference:
        type: formula
        expr: "12000.0 * (1.0 - exp(-t / 90.0))"

    # 2. Multi-variable coupling (e.g., maintaining >= 90% soluble protein fraction)
    - name: "Soluble_Fraction"
      observable: "GFP_sol / (GFP_sol + GFP_ib + 1.0)"
      weight: 0.8
      reference:
        type: formula
        expr: "0.90"

    # 3. Numerical CSV trajectory or Boolean logic gate example:
    # - name: "Custom_Wave_Or_Gate"
    #   observable: "GFP_sol"
    #   reference:
    #     type: table                  # Or type: formula with expr: "10000.0 * ((IPTG > 0.5) & (aTc < 0.2))"
    #     file: "systems/targets/gfp_wave.csv"

  # Hard one-sided upper limits enforced at every time step t
  safety_ceilings:
    GFP_ib: 1500.0
    Stress: 120.0
  min_free_ribosomes: 0.55             # Minimum allowed free ribosome fraction Phi_TL(t)


Output Directory Structure

After completion, results are organized in ${params.outdir} (default: results/):

01_spec_audit/ — Validated model JSON and Open Loop stochastic baseline trajectories.

02_oracle/ — Idealized control profile $\mathbf{u}^*(t)$, intrinsic plant noise floor $\sigma_{\text{plant}}(t)$, and calibrated tolerance corridors.

03_evolution/ — Best candidate circuits discovered by each island in branch_a_low_burden and branch_b_strict_noise.

04_pareto_results/ — pareto_front_circuits.json and pareto_tradeoff_report.md summarizing part-matched circuits, resource costs, and noise suppression metrics.

pipeline_info/ — Nextflow execution timeline, CPU/memory report, and trace logs.

License

This project is released under the open-source license specified in LICENSE.# TRISMEGISTUS

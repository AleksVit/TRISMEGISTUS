# TRISMEGISTUS

**Trajectory-Regulated In-Silico Modeling & Evolution of Genetic Interface & Synthetic Topologies Under Stochasticity**

`TRISMEGISTUS` is a reproducible **Nextflow DSL2** pipeline for automated *de novo* synthesis, stochastic verification, and BioBrick part quantization of intracellular genetic feedback controllers. Unlike classical control design tools that treat the cell as an infinite-resource black box, `TRISMEGISTUS` explicitly couples controller circuits to host transcriptional/translational resource budgets, growth dilution, RNase E saturation, and intrinsic single-cell stochastic noise.

---

## Key Features

* **Two-Channel Host Resource Bus & Growth Coupling:** Dynamically tracks free RNA polymerase ($\Phi_{\text{TX}}$) and free ribosome ($\Phi_{\text{TL}}$) pools across both the host plant and synthetic controller nodes, coupling growth dilution $\mu(\Phi_{\text{TL}})$ and saturation of RNase E / Hfq degradation machinery.
* **Dual-Timescale Genetic Circuit Alphabet:** Evolves hybrid regulatory topologies combining fast post-transcriptional **sRNA regulators** ($\tau \approx 2\text{--}5\text{ min}$, zero ribosomal load $w_{\text{TL}} = 0$) and slow **$\text{ssrA}$-tagged transcription factors** ($\tau \approx 20\text{--}45\text{ min}$) with fractional Hill cooperativity $n \in [1.2, 3.8]$.
* **Strict Biophysical Port Control & Controllability Audit:** Enforces white-listed/black-listed molecular sensors (`sensors`, `forbidden_sensors`), toggleable sRNA/protein alphabets (`allow_srna`, `allow_proteins`), indirect sensing constraints (`direct_sensor_actuation`), and Lin's structural graph controllability before simulation begins.
* **4-Stage Cascade Synthesis Funnel:**
  1. **`VALIDATE_AND_OPENLOOP`:** Parses YAML specifications, audits graph controllability, smooths target reference curves, and benchmarks uncontrolled deterministic (LSODA ODE) and exact stochastic (RSSA) baselines.
  2. **`ORACLE_AND_NOISE_FLOOR`:** Solves a spline-parameterized Weighted Oracle optimal control problem $u^*(t) \in [0, 1]^M$, injects $u^*(t)$ into RSSA to measure the irreducible single-cell noise floor $\sigma_{\text{plant}}(t \mid u^*)$, and calibrates time-varying "breathing" tracking corridors.
  3. **`EVOLVE_ISLAND`:** Runs parallel multi-island structural + continuous simulated annealing across two competing design philosophies (**Branch A: Low Host Burden** vs. **Branch B: Strict Noise Suppression**), filtering candidates via Jacobian stability, fast RSSA scouting, and $\text{CVaR}_{0.25}$ tail-risk Monte Carlo audits under simultaneous host ($\pm 20\%$) and controller ($\pm 15\%$) parameter uncertainty.
  4. **`PARETO_PART_AUDIT` & Visualization:** Maps continuous evolved parameters onto characterized DNA parts (`data/igem_parts_library.json`), re-audits quantized constructs on a large stochastic ensemble, extracts the 3D non-dominated Pareto front (Risk vs. Host Burden vs. Genetic Complexity), and renders publication-ready 300-DPI figures.

---

## Repository Structure

```text
trismegistus/
├── main.nf                         # Nextflow DSL2 workflow orchestration
├── nextflow.config                 # Execution profiles (test, standard, hpc, conda) & parameters
├── environment.yml                 # Conda environment specification
├── bin/
│   ├── validate_spec.py            # Stage 1: YAML parser, Lin controllability & Open-Loop RSSA
│   ├── oracle_calibrator.py        # Stage 2: Weighted Oracle u*(t) & noise-floor corridor calibration
│   ├── evolve_island.py            # Stage 3: Two-branch dual-timescale island evolution
│   ├── pareto_audit.py             # Stage 4: DNA part quantization, final RSSA audit & Pareto front
│   └── plot_results.py             # Automated 300-DPI figure rendering suite
├── lib/
│   ├── spec.py                     # Declarative YAML schema, safe AST math parser & graph checks
│   └── sim_kernels.py              # Host-aware ODE & exact discrete RSSA simulation kernels
├── data/
│   └── igem_parts_library.json     # Characterized promoters, RBSs, sRNAs & ssrA-tagged TFs
├── systems/
│   └── t7_gfp.yaml                 # Reference model: T7-driven GFP inclusion-body homeostasis
└── results/                        # Generated pipeline artifacts (created on run)
```

---

## Installation & Quickstart

### 1. Prerequisites

* **Nextflow** (`>= 24.04.0`)
* **Python** (`>= 3.11`) with `pyyaml`, `numpy`, `scipy`, `numba`, and `matplotlib`

### 2. Environment Setup

```bash
git clone [https://github.com/AleksVit/TRISMEGISTUS.git](https://github.com/AleksVit/TRISMEGISTUS.git)
cd TRISMEGISTUS

# Option A: Create Conda environment
conda env create -f environment.yml
conda activate biocontroller

# Option B: Install via pip into an active Python 3.11+ environment
pip install pyyaml numpy scipy numba matplotlib

# Ensure all pipeline stage scripts are executable for Nextflow
chmod +x bin/*.py
```

### 3. Running the Pipeline

```bash
# Fast end-to-end smoke test (~1–2 minutes)
nextflow run main.nf -profile test

# Standard local workstation run (4 islands x 2 branches, 200-cell final RSSA audit)
nextflow run main.nf -profile standard

# High-throughput run (8 islands x 2 branches, 300 SA steps, 500-cell final audit)
nextflow run main.nf -profile hpc

# Run on a custom biological system specification
nextflow run main.nf -profile standard --config systems/my_circuit.yaml --outdir results_custom
```

---

## Pipeline Outputs

All outputs are published under `${params.outdir}` (default: `results/`):

| Directory | Key Artifacts | Description |
| :--- | :--- | :--- |
| `01_spec_audit/` | `validated_spec.json`, `openloop_baseline.json` | Audited specification, smoothed references, and uncontrolled ODE/RSSA metrics. |
| `02_oracle/` | `oracle_profile.json`, `calibrated_corridors.json` | Ideal actuator trajectory $u^*(t)$, intrinsic noise floor $\sigma_{\text{plant}}(t)$, and Branch A/B corridors. |
| `03_evolution/` | `branch_a_low_burden/*.json`, `branch_b_strict_noise/*.json` | Top robust candidate circuits archived from each evolutionary island. |
| `04_pareto_results/` | `pareto_front_circuits.json`, `pareto_tradeoff_report.md` | Non-dominated DNA-matched designs and wet-lab Bill of Materials (BoM). |
| `04_pareto_results/figures/` | `fig1_closed_loop_dynamics.png`, `fig2_pareto_tradeoffs.png`, `fig3_circuit_architecture.png` | 300-DPI closed-loop trajectories, multi-objective Pareto trade-off plots, and annotated BioBrick circuit blueprints. |
| `pipeline_info/` | `execution_report.html`, `execution_timeline.html`, `execution_trace.txt` | Nextflow resource utilization and task execution diagnostics. |

---

## Declarative System YAML Syntax (`systems/*.yaml`)

New biological control problems are defined purely in YAML without modifying Python source code.

### Complete Example (`systems/t7_gfp.yaml`)

```yaml
name: "T7_GFP_Inclusion_Bodies"

# 1. Host Physiology
host:
  mu_max: 1.04                 # Maximal specific growth rate (1/h)
  v_cell_fL: 1.0               # Cell volume (fL)
  k_rnase_saturation: 500.0    # RNase E / Hfq saturation threshold for sRNAs (molecules)
  spatial_field: null          # Reserved for spatial gradient tasks (null for well-mixed 0D)

# 2. Molecular Species
species:
  - name: T7_RNAP
    x0: 20.0                   # Initial molecule count
    tau_min: 35.0              # Characteristic response timescale (minutes)
    w_tx: 0.015                # RNAP burden weight per molecule
    w_tl: 0.030                # Ribosome burden weight per molecule
  - name: mRNA_G
    x0: 1.0
    tau_min: 3.0
    w_tx: 0.025
    w_tl: 0.090
  - name: GFP_sol
    x0: 0.0
    tau_min: 40.0
    w_tx: 0.0
    w_tl: 0.0
  - name: GFP_ib
    x0: 0.0
    tau_min: 60.0
    w_tx: 0.0
    w_tl: 0.0
  - name: Stress
    x0: 5.0
    tau_min: 15.0
    w_tx: 0.005
    w_tl: 0.010

# 3. Nominal Kinetic Parameters (perturbed by ±plant_uncertainty during robust audits)
parameters:
  k_t7_ind: 15.0
  k_tx_gfp: 120.0
  k_tl_gfp: 300.0
  k_agg: 1.5e-7
  k_stress: 0.08
  deg_mrna: 12.0
  deg_stress: 2.0

# 4. Plant Reactions
# Built-in dynamic host variables available in rate formulas:
#   phi_tx : free RNAP fraction in (0, 1]
#   phi_tl : free ribosome fraction in (0, 1]
#   mu     : instantaneous growth dilution rate (1/h) = mu_max * phi_tl
#   t      : simulation time (minutes)
reactions:
  - id: R1_synth_T7
    reactants: {}
    products: { T7_RNAP: 1 }
    rate: "k_t7_ind * phi_tx * phi_tl"
  - id: R2_tx_mRNA
    reactants: {}
    products: { mRNA_G: 1 }
    rate: "k_tx_gfp * T7_RNAP * phi_tx"
  - id: R3_tl_GFP
    reactants: {}
    products: { GFP_sol: 1 }
    rate: "k_tl_gfp * mRNA_G * phi_tl"
  - id: R4_aggregation
    reactants: { GFP_sol: 2 }
    products: { GFP_ib: 1 }
    rate: "k_agg * (GFP_sol ** 2.9)"
  - id: R5_stress_response
    reactants: {}
    products: { Stress: 1 }
    rate: "k_stress * GFP_ib * phi_tx * phi_tl"
  - id: R6_deg_mRNA
    reactants: { mRNA_G: 1 }
    products: {}
    rate: "(deg_mrna + mu) * mRNA_G"
  - id: R7_dilute_T7
    reactants: { T7_RNAP: 1 }
    products: {}
    rate: "mu * T7_RNAP"
  - id: R8_dilute_GFP
    reactants: { GFP_sol: 1 }
    products: {}
    rate: "mu * GFP_sol"
  - id: R9_deg_Stress
    reactants: { Stress: 1 }
    products: {}
    rate: "(deg_stress + mu) * Stress"

# 5. Controller Interface & Biophysical Port Constraints
interface:
  sensors: ["Stress", "GFP_sol"]          # Allowed molecular inputs readable by the controller
  forbidden_sensors: ["GFP_ib"]           # Explicitly barred from direct sensing (verified at parse time)

  actuators:
    - reaction: R2_tx_mRNA                # Scales propensity of reaction R2_tx_mRNA by (1 - u)
      mode: repress
      enabled: true
    - target_species: mRNA_G              # Adds sRNA-mediated degradation reaction on mRNA_G
      mode: srna_degrade                  # Automatically disabled if library.allow_srna is false
      enabled: true

  library:
    allow_srna: true                      # Enable fast sRNA nodes (w_tl = 0)
    allow_proteins: true                  # Enable transcription factor protein nodes
    direct_sensor_actuation: false        # Require at least one intermediate regulator gene
    max_nodes: 3                          # Maximum regulator genes in synthesized circuit
    max_edges: 5                          # Maximum regulatory interactions
    hill_n_bounds: [1.2, 3.8]             # Allowed fractional Hill cooperativity range
    ctrl_param_uncertainty: 0.15          # Part parameter spread (±15%) during robust audit

# 6. Control Objectives & Safety Constraints
objective:
  t_horizon_min: 720.0                    # Simulation duration (minutes)

  targets:
    - name: "Soluble_GFP_Profile"
      observable: "GFP_sol"               # Any safe AST math expression over species & parameters
      weight: 1.0
      reference:
        type: formula                     # Supports 'formula' or 'table' (CSV file interpolation)
        expr: "12000.0 * (1.0 - exp(-t / 90.0))"

    - name: "Soluble_Fraction"
      observable: "GFP_sol / (GFP_sol + GFP_ib + 1.0)"
      weight: 0.8
      reference:
        type: formula
        expr: "0.90"

  safety_ceilings:
    GFP_ib: 1500.0                        # Hard upper bound enforced across the entire trajectory
    Stress: 120.0
  min_free_ribosomes: 0.55                # Minimum viable free ribosome fraction Phi_TL
```

### Tabular Reference Trajectories (`type: table`)

In addition to analytical `formula` expressions (which support `exp`, `log`, `sqrt`, `sin`, `cos`, `tanh`, `min`, `max`, `abs`, `clip`, and `where`), any target `reference` can load time-series data from a CSV file:

```yaml
      reference:
        type: table
        file: "data/desired_gfp_curve.csv"
        time_col: "time_min"
        value_col: "target_molecules"
```

---

## Customizing Nextflow Parameters

All execution parameters in `nextflow.config` can be overridden from the command line using `--<param_name>`:

| Parameter | Default (`standard`) | `test` Profile | Description |
| :--- | :---: | :---: | :--- |
| `--config` | `systems/t7_gfp.yaml` | `systems/t7_gfp.yaml` | Path to input biological system YAML file. |
| `--parts_lib` | `data/igem_parts_library.json` | `data/igem_parts_library.json` | Characterized DNA parts catalog for Stage 4 matching. |
| `--grid_points` | `144` | `72` | Number of uniform evaluation time grid points. |
| `--openloop_cells` | `64` | `12` | Stochastic RSSA ensemble size for Stage 1 Open-Loop baseline. |
| `--oracle_cells` | `100` | `24` | Stochastic RSSA ensemble size for Stage 2 noise-floor calibration. |
| `--n_islands` | `4` | `2` | Independent evolutionary islands per optimization branch. |
| `--sa_steps` | `120` | `30` | Simulated annealing iterations per island. |
| `--k_scout` / `--k_audit` | `4` / `48` | `3` / `12` | Stage 3.2 scouting and Stage 3.3 robust audit RSSA cell counts. |
| `--n_final_cells` | `200` | `32` | Final high-precision RSSA ensemble size for Stage 4 Pareto audit. |

---

## License

This project is released under the terms specified in [`LICENSE`](LICENSE).

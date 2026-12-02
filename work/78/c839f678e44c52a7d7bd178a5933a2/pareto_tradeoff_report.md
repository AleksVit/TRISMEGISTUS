# TRISMEGISTUS Pareto Synthesis Report: `T7_GFP_Inclusion_Bodies`
- **Horizon:** 720 min | **Allowed Sensors:** `Stress, GFP_sol` | **sRNA Enabled:** `True`
- **Oracle Feasibility:** `TIGHT CONSTRAINTS` (Ideal Oracle Loss = `0.6571`)
- **Candidate Pool:** 24 island elites $\to$ 14 unique DNA-matched constructs $\to$ **5 Pareto-optimal designs**
## 1. Pareto-Optimal Controller Trade-Offs
| Rank | Source Branch | Architecture | Risk Score | CVaR_25 | Mean $\Phi_{\text{TL}}$ | Safety Viol. | Resource Burden | Quant. Drift |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | `branch_a_low_burden` | 1 sRNA + 0 protein (3 edges) | 50.861 | 52.556 | 0.526 | 4.3% | 0.742 | 0.413 |
| **#2** | `branch_b_strict_noise` | 2 sRNA + 0 protein (4 edges) | 51.405 | 53.024 | 0.552 | 0.4% | 0.741 | 0.501 |
| **#3** | `branch_a_low_burden` | 2 sRNA + 0 protein (4 edges) | 51.508 | 53.216 | 0.542 | 0.4% | 0.734 | 0.355 |
| **#4** | `branch_b_strict_noise` | 1 sRNA + 1 protein (3 edges) | 51.729 | 53.416 | 0.556 | 1.1% | 0.729 | 0.571 |
| **#5** | `branch_a_low_burden` | 1 sRNA + 0 protein (2 edges) | 51.977 | 53.708 | 0.556 | 1.9% | 0.727 | 0.681 |

## 2. Wet-Lab Bill of Materials (Characterized Bio-Parts)
### Design #1 (`branch_a_low_burden`)
**Regulator Nodes:**
- `C1` (srna): **`BBa_K115003_SgrS_med`** — Synthetic SgrS-S sRNA (medium) ($\tau = 3.2$ min, $\alpha_{\max} = 280.0$ mol/h)
**Regulatory Interfaces:**
- `GFP_sol --(activate)--> C1`: **`IF_high_threshold_graded`** — Attenuated RBS + single operator (K_half ~ 1200 mol, n = 1.5) ($K_{1/2} = 1200.0$ mol, $n = 1.5$)
- `C1 --(repress)--> act:1`: **`IF_ultra_sensitive_lowK`** — High-affinity cooperative operator (K_half ~ 15 mol, n = 3.2) ($K_{1/2} = 15.0$ mol, $n = 3.2$)
- `C1 --(activate)--> act:0`: **`IF_sharp_midK`** — Tandem operator pair (K_half ~ 60 mol, n = 2.6) ($K_{1/2} = 60.0$ mol, $n = 2.6$)

### Design #2 (`branch_b_strict_noise`)
**Regulator Nodes:**
- `C0` (srna): **`BBa_K115004_RyhB_strong`** — Synthetic RyhB-R2 sRNA (strong/stabilized) ($\tau = 4.5$ min, $\alpha_{\max} = 550.0$ mol/h)
- `C1` (srna): **`BBa_K115003_SgrS_med`** — Synthetic SgrS-S sRNA (medium) ($\tau = 3.2$ min, $\alpha_{\max} = 280.0$ mol/h)
**Regulatory Interfaces:**
- `Stress --(repress)--> C0`: **`IF_ultra_sensitive_lowK`** — High-affinity cooperative operator (K_half ~ 15 mol, n = 3.2) ($K_{1/2} = 15.0$ mol, $n = 3.2$)
- `GFP_sol --(activate)--> C1`: **`IF_high_threshold_graded`** — Attenuated RBS + single operator (K_half ~ 1200 mol, n = 1.5) ($K_{1/2} = 1200.0$ mol, $n = 1.5$)
- `C1 --(activate)--> act:1`: **`IF_ultra_sensitive_lowK`** — High-affinity cooperative operator (K_half ~ 15 mol, n = 3.2) ($K_{1/2} = 15.0$ mol, $n = 3.2$)
- `C0 --(activate)--> act:1`: **`IF_ultra_sensitive_lowK`** — High-affinity cooperative operator (K_half ~ 15 mol, n = 3.2) ($K_{1/2} = 15.0$ mol, $n = 3.2$)

### Design #3 (`branch_a_low_burden`)
**Regulator Nodes:**
- `C0` (srna): **`BBa_K115004_RyhB_strong`** — Synthetic RyhB-R2 sRNA (strong/stabilized) ($\tau = 4.5$ min, $\alpha_{\max} = 550.0$ mol/h)
- `C1` (srna): **`BBa_K115003_SgrS_med`** — Synthetic SgrS-S sRNA (medium) ($\tau = 3.2$ min, $\alpha_{\max} = 280.0$ mol/h)
**Regulatory Interfaces:**
- `GFP_sol --(activate)--> C0`: **`IF_high_threshold_graded`** — Attenuated RBS + single operator (K_half ~ 1200 mol, n = 1.5) ($K_{1/2} = 1200.0$ mol, $n = 1.5$)
- `GFP_sol --(activate)--> C1`: **`IF_high_threshold_graded`** — Attenuated RBS + single operator (K_half ~ 1200 mol, n = 1.5) ($K_{1/2} = 1200.0$ mol, $n = 1.5$)
- `C1 --(repress)--> act:1`: **`IF_ultra_sensitive_lowK`** — High-affinity cooperative operator (K_half ~ 15 mol, n = 3.2) ($K_{1/2} = 15.0$ mol, $n = 3.2$)
- `C1 --(activate)--> act:0`: **`IF_sharp_midK`** — Tandem operator pair (K_half ~ 60 mol, n = 2.6) ($K_{1/2} = 60.0$ mol, $n = 2.6$)

### Design #4 (`branch_b_strict_noise`)
**Regulator Nodes:**
- `C0` (srna): **`BBa_K115004_RyhB_strong`** — Synthetic RyhB-R2 sRNA (strong/stabilized) ($\tau = 4.5$ min, $\alpha_{\max} = 550.0$ mol/h)
- `C1` (protein): **`BBa_C0012_AAV`** — LacI-AAV (medium ssrA tag, medium RBS BBa_B0034) ($\tau = 30.0$ min, $\alpha_{\max} = 130.0$ mol/h)
**Regulatory Interfaces:**
- `Stress --(repress)--> C0`: **`IF_ultra_sensitive_lowK`** — High-affinity cooperative operator (K_half ~ 15 mol, n = 3.2) ($K_{1/2} = 15.0$ mol, $n = 3.2$)
- `C1 --(activate)--> act:1`: **`IF_ultra_sensitive_lowK`** — High-affinity cooperative operator (K_half ~ 15 mol, n = 3.2) ($K_{1/2} = 15.0$ mol, $n = 3.2$)
- `C0 --(activate)--> act:1`: **`IF_ultra_sensitive_lowK`** — High-affinity cooperative operator (K_half ~ 15 mol, n = 3.2) ($K_{1/2} = 15.0$ mol, $n = 3.2$)

### Design #5 (`branch_a_low_burden`)
**Regulator Nodes:**
- `C0` (srna): **`BBa_K115004_RyhB_strong`** — Synthetic RyhB-R2 sRNA (strong/stabilized) ($\tau = 4.5$ min, $\alpha_{\max} = 550.0$ mol/h)
**Regulatory Interfaces:**
- `Stress --(repress)--> C0`: **`IF_ultra_sensitive_lowK`** — High-affinity cooperative operator (K_half ~ 15 mol, n = 3.2) ($K_{1/2} = 15.0$ mol, $n = 3.2$)
- `C0 --(activate)--> act:1`: **`IF_ultra_sensitive_lowK`** — High-affinity cooperative operator (K_half ~ 15 mol, n = 3.2) ($K_{1/2} = 15.0$ mol, $n = 3.2$)


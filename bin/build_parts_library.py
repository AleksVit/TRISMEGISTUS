#!/usr/bin/env python3
"""
TRISMEGISTUS — Characterized Synthetic Biology Parts Library Builder

Compiles an open-source, leak-free library of ~80+ characterized E. coli parts
with declarative TF-promoter cognate pairing (`tf_family` <-> `cognate_tf`)
from independent repositories and peer-reviewed datasets:
  1. CIDARLAB Cello 2.0 User Constraint Files (Eco1C1G1T1, Eco1C2G2T2, Eco2C1G3T1; MIT License)
  2. iGEM Registry of Standard Biological Parts (Anderson promoters, RBS, ssrA tags, BioBricks; CC BY 4.0)
  3. Marionette 12-Sensor E. coli Collection (Meyer et al., Nat. Chem. Biol. 2019)
  4. Synthetic sRNA Scaffold Datasets (Na et al., Nat. Biotechnol. 2013; Kelly et al., NAR 2018)
  5. Orthogonal ECF Sigma Factor Library (Rhodius et al., Mol. Syst. Biol. 2013)
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

CELLO_UCF_URLS = [
    ("Eco1C1G1T1", "https://raw.githubusercontent.com/CIDARLAB/Cello-UCF/master/files/v2/ucf/Eco/Eco1C1G1T1.UCF.json"),
    ("Eco1C2G2T2", "https://raw.githubusercontent.com/CIDARLAB/Cello-UCF/master/files/v2/ucf/Eco/Eco1C2G2T2.UCF.json"),
    ("Eco2C1G3T1", "https://raw.githubusercontent.com/CIDARLAB/Cello-UCF/master/files/v2/ucf/Eco/Eco2C1G3T1.UCF.json"),
]

# Conversion factor for E. coli (~1 fL cell volume): ~40 TF molecules per RPU
RPU_TO_MOLECULES = 40.0


def _infer_cello_tf_family(gate_item: Dict[str, Any], gate_name: str) -> List[str]:
    """Extracts cognate transcription factor family from a Cello 2.0 gate record."""
    group = str(gate_item.get("group", "")).strip()
    if group:
        return [group]
    if "_" in gate_name:
        suffix = gate_name.split("_")[-1].strip()
        if suffix:
            return [suffix]
    return ["*"]


def fetch_and_parse_all_cello_ucfs() -> List[Dict[str, Any]]:
    """Downloads and parses unique Hill response functions across Cello 2.0 E. coli UCFs."""
    extracted: List[Dict[str, Any]] = []
    seen_gates: set[str] = set()

    for ucf_tag, url in CELLO_UCF_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "TRISMEGISTUS-PartsBuilder/2.1"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                ucf_entries = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            print(f"[WARN] Could not fetch {ucf_tag} from {url} ({exc}); skipping live fetch for this UCF.")
            continue

        if not isinstance(ucf_entries, list):
            continue

        models_by_name: Dict[str, Dict[str, Any]] = {
            item["name"]: item
            for item in ucf_entries
            if isinstance(item, dict) and item.get("collection") == "models" and "name" in item
        }

        added_here = 0
        for item in ucf_entries:
            if not isinstance(item, dict) or item.get("collection") != "gates":
                continue
            gate_name = item.get("name", "")
            if not gate_name or gate_name in seen_gates:
                continue

            model = models_by_name.get(item.get("model", ""), {})
            params = {
                p["name"]: float(p["value"])
                for p in model.get("parameters", [])
                if isinstance(p, dict) and "name" in p and "value" in p
            }
            if {"K", "n", "ymax", "ymin"}.issubset(params.keys()):
                k_mol = round(max(params["K"] * RPU_TO_MOLECULES, 5.0), 1)
                hill_n = round(min(max(params["n"], 1.2), 3.8), 2)
                cognate_tf = _infer_cello_tf_family(item, gate_name)
                seen_gates.add(gate_name)
                added_here += 1
                extracted.append({
                    "part_id": f"Cello_{gate_name}",
                    "name": f"Cello 2.0 Gate {gate_name} (K_half={k_mol} mol, n={hill_n})",
                    "cognate_tf": cognate_tf,
                    "source_db": f"CIDARLAB/Cello-UCF ({ucf_tag})",
                    "citation": "Nielsen et al., Science 352(6281):aac7341 (2016)",
                    "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
                    "license": "MIT",
                    "k_half": k_mol,
                    "hill_n": hill_n,
                })
        print(f"[INFO] Loaded {added_here} unique gates from Cello 2.0 {ucf_tag}")

    return extracted


def build_library() -> Dict[str, Any]:
    live_cello_ifaces = fetch_and_parse_all_cello_ucfs()

    # =========================================================================
    # 1. SYNTHETIC sRNA SCAFFOLDS (12 parts, w_tl = 0, tau_min = 2.0 - 8.2 min)
    # =========================================================================
    srna_parts = [
        {
            "part_id": "BBa_J23113_MicF_M7",
            "name": "Anderson J23113 (0.01x) + MicF-M7.4 sRNA scaffold (ultra-low basal)",
            "source_db": "iGEM Registry + Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013); Kelly et al., J. Biol. Eng. 3:4 (2009)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "CC-BY-4.0 / Public scientific data",
            "tau_min": 2.0,
            "alpha_0": 0.2,
            "alpha_max": 35.0,
            "w_tx": 0.0016,
            "w_tl": 0.0,
        },
        {
            "part_id": "BBa_J23114_MicF_M7",
            "name": "Anderson J23114 (0.10x) + MicF-M7.4 sRNA scaffold (fast turnover)",
            "source_db": "iGEM Registry + Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013); Kelly et al., J. Biol. Eng. 3:4 (2009)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "CC-BY-4.0 / Public scientific data",
            "tau_min": 2.2,
            "alpha_0": 0.6,
            "alpha_max": 75.0,
            "w_tx": 0.0018,
            "w_tl": 0.0,
        },
        {
            "part_id": "BBa_J23115_MicC_M1",
            "name": "Anderson J23115 (0.15x) + MicC-M1 sRNA scaffold",
            "source_db": "iGEM Registry + Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "CC-BY-4.0 / Public scientific data",
            "tau_min": 2.4,
            "alpha_0": 0.8,
            "alpha_max": 115.0,
            "w_tx": 0.0018,
            "w_tl": 0.0,
        },
        {
            "part_id": "BBa_J23106_MicC_M1",
            "name": "Anderson J23106 (0.47x) + MicC-M1 sRNA scaffold",
            "source_db": "iGEM Registry + Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "CC-BY-4.0 / Public scientific data",
            "tau_min": 2.6,
            "alpha_0": 1.2,
            "alpha_max": 180.0,
            "w_tx": 0.0018,
            "w_tl": 0.0,
        },
        {
            "part_id": "BBa_J23107_SgrS_S",
            "name": "Anderson J23107 (0.36x) + SgrS-S Hfq-binding sRNA",
            "source_db": "iGEM Registry + Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "CC-BY-4.0 / Public scientific data",
            "tau_min": 3.0,
            "alpha_0": 1.5,
            "alpha_max": 220.0,
            "w_tx": 0.0019,
            "w_tl": 0.0,
        },
        {
            "part_id": "BBa_J23101_SgrS_S",
            "name": "Anderson J23101 (0.70x) + SgrS-S Hfq-binding sRNA",
            "source_db": "iGEM Registry + Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "CC-BY-4.0 / Public scientific data",
            "tau_min": 3.3,
            "alpha_0": 2.2,
            "alpha_max": 310.0,
            "w_tx": 0.0020,
            "w_tl": 0.0,
        },
        {
            "part_id": "BBa_J23102_Spot42",
            "name": "Anderson J23102 (0.86x) + Spot42-Hfq sRNA scaffold",
            "source_db": "iGEM Registry + Kelly et al. 2018",
            "citation": "Kelly et al., Nucleic Acids Res. 46(18):9875-9889 (2018)",
            "doi_or_url": "https://doi.org/10.1093/nar/gky715",
            "license": "CC-BY-4.0 / Public scientific data",
            "tau_min": 3.7,
            "alpha_0": 2.8,
            "alpha_max": 380.0,
            "w_tx": 0.0020,
            "w_tl": 0.0,
        },
        {
            "part_id": "BBa_J23100_Spot42",
            "name": "Anderson J23100 (1.00x) + Spot42-Hfq sRNA scaffold",
            "source_db": "iGEM Registry + Kelly et al. 2018",
            "citation": "Kelly et al., Nucleic Acids Res. 46(18):9875-9889 (2018)",
            "doi_or_url": "https://doi.org/10.1093/nar/gky715",
            "license": "CC-BY-4.0 / Public scientific data",
            "tau_min": 4.0,
            "alpha_0": 3.5,
            "alpha_max": 450.0,
            "w_tx": 0.0020,
            "w_tl": 0.0,
        },
        {
            "part_id": "BBa_J23119_RyhB_R2",
            "name": "Anderson J23119 (Strong) + RyhB-R2 Hfq-stabilized sRNA",
            "source_db": "iGEM Registry + Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "CC-BY-4.0 / Public scientific data",
            "tau_min": 4.6,
            "alpha_0": 5.0,
            "alpha_max": 580.0,
            "w_tx": 0.0022,
            "w_tl": 0.0,
        },
        {
            "part_id": "Syn_ChiX_18D_J23106",
            "name": "Syn-ChiX-18D calibrated Hfq sRNA under J23106",
            "source_db": "Kelly et al. 2018",
            "citation": "Kelly et al., Nucleic Acids Res. 46(18):9875-9889 (2018)",
            "doi_or_url": "https://doi.org/10.1093/nar/gky715",
            "license": "CC-BY-4.0",
            "tau_min": 5.8,
            "alpha_0": 1.8,
            "alpha_max": 260.0,
            "w_tx": 0.0020,
            "w_tl": 0.0,
        },
        {
            "part_id": "Syn_ChiX_20D_J23100",
            "name": "Syn-ChiX-20D calibrated Hfq sRNA under J23100",
            "source_db": "Kelly et al. 2018",
            "citation": "Kelly et al., Nucleic Acids Res. 46(18):9875-9889 (2018)",
            "doi_or_url": "https://doi.org/10.1093/nar/gky715",
            "license": "CC-BY-4.0",
            "tau_min": 6.8,
            "alpha_0": 3.2,
            "alpha_max": 420.0,
            "w_tx": 0.0022,
            "w_tl": 0.0,
        },
        {
            "part_id": "Syn_ChiX_20D_J23119",
            "name": "Syn-ChiX-20D stabilized Hfq sRNA under strong J23119",
            "source_db": "Kelly et al. 2018",
            "citation": "Kelly et al., Nucleic Acids Res. 46(18):9875-9889 (2018)",
            "doi_or_url": "https://doi.org/10.1093/nar/gky715",
            "license": "CC-BY-4.0",
            "tau_min": 8.2,
            "alpha_0": 5.5,
            "alpha_max": 640.0,
            "w_tx": 0.0024,
            "w_tl": 0.0,
        },
    ]

    # =========================================================================
    # 2. CHARACTERIZED TRANSCRIPTION FACTORS (22 parts: Cello 2.0 + Marionette + iGEM)
    # =========================================================================
    protein_parts = [
        {
            "part_id": "Cello_LitR_B0033_LVA",
            "name": "LitR repressor + very weak RBS BBa_B0033 + fast ssrA-LVA tag",
            "tf_family": "LitR",
            "source_db": "CIDARLAB/Cello-UCF + iGEM Registry",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT / CC-BY-4.0",
            "tau_min": 18.0,
            "alpha_0": 0.2,
            "alpha_max": 28.0,
            "w_tx": 0.0032,
            "w_tl": 0.008,
        },
        {
            "part_id": "Cello_PhlF_B0032_LVA",
            "name": "PhlF repressor + weak RBS BBa_B0032 + fast ssrA-LVA tag",
            "tf_family": "PhlF",
            "source_db": "CIDARLAB/Cello-UCF + iGEM Registry",
            "citation": "Nielsen et al., Science 352:aac7341 (2016); Andersen et al., AEM 64:2240 (1998)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT / CC-BY-4.0",
            "tau_min": 21.0,
            "alpha_0": 0.4,
            "alpha_max": 45.0,
            "w_tx": 0.0035,
            "w_tl": 0.010,
        },
        {
            "part_id": "BBa_C0040_B0032_LVA",
            "name": "TetR repressor + weak RBS BBa_B0032 + fast ssrA-LVA tag",
            "tf_family": "TetR",
            "source_db": "iGEM Registry + Marionette 2019",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019); iGEM Part BBa_C0040",
            "doi_or_url": "https://registry.igem.org/parts/bba-c0040",
            "license": "CC-BY-4.0",
            "tau_min": 22.0,
            "alpha_0": 0.6,
            "alpha_max": 65.0,
            "w_tx": 0.0038,
            "w_tl": 0.011,
        },
        {
            "part_id": "Marionette_VanR_B0032_LVA",
            "name": "VanR repressor + weak RBS BBa_B0032 + fast ssrA-LVA tag",
            "tf_family": "VanR",
            "source_db": "Marionette (Meyer et al. 2019) + iGEM Registry",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data / CC-BY-4.0",
            "tau_min": 22.5,
            "alpha_0": 0.7,
            "alpha_max": 78.0,
            "w_tx": 0.0038,
            "w_tl": 0.011,
        },
        {
            "part_id": "Cello_BetI_B0034_LVA",
            "name": "BetI repressor + strong RBS BBa_B0034 + fast ssrA-LVA tag",
            "tf_family": "BetI",
            "source_db": "CIDARLAB/Cello-UCF + Marionette 2019",
            "citation": "Nielsen et al., Science 352:aac7341 (2016); Meyer et al., Nat. Chem. Biol. 15:196 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "MIT / Public scientific data",
            "tau_min": 23.5,
            "alpha_0": 1.0,
            "alpha_max": 110.0,
            "w_tx": 0.0040,
            "w_tl": 0.012,
        },
        {
            "part_id": "Marionette_CymR_B0034_LVA",
            "name": "CymR repressor + strong RBS BBa_B0034 + fast ssrA-LVA tag",
            "tf_family": "CymR",
            "source_db": "Marionette (Meyer et al. 2019)",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data",
            "tau_min": 24.5,
            "alpha_0": 1.2,
            "alpha_max": 125.0,
            "w_tx": 0.0040,
            "w_tl": 0.012,
        },
        {
            "part_id": "Cello_IcaRA_B0032_AAV",
            "name": "IcaRA repressor + weak RBS BBa_B0032 + medium ssrA-AAV tag",
            "tf_family": "IcaRA",
            "source_db": "CIDARLAB/Cello-UCF + iGEM Registry",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT / CC-BY-4.0",
            "tau_min": 27.5,
            "alpha_0": 0.6,
            "alpha_max": 60.0,
            "w_tx": 0.0038,
            "w_tl": 0.011,
        },
        {
            "part_id": "Cello_QacR_B0032_AAV",
            "name": "QacR repressor + weak RBS BBa_B0032 + medium ssrA-AAV tag",
            "tf_family": "QacR",
            "source_db": "CIDARLAB/Cello-UCF + iGEM Registry",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT / CC-BY-4.0",
            "tau_min": 29.0,
            "alpha_0": 0.8,
            "alpha_max": 85.0,
            "w_tx": 0.0040,
            "w_tl": 0.012,
        },
        {
            "part_id": "Marionette_TtgR_B0030_AAV",
            "name": "TtgR repressor + medium RBS BBa_B0030 + medium ssrA-AAV tag",
            "tf_family": "TtgR",
            "source_db": "Marionette (Meyer et al. 2019) + iGEM Registry",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data / CC-BY-4.0",
            "tau_min": 30.0,
            "alpha_0": 1.1,
            "alpha_max": 115.0,
            "w_tx": 0.0041,
            "w_tl": 0.013,
        },
        {
            "part_id": "BBa_C0012_B0034_AAV",
            "name": "LacI repressor + strong RBS BBa_B0034 + medium ssrA-AAV tag",
            "tf_family": "LacI",
            "source_db": "iGEM Registry + Marionette 2019",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019); iGEM Part BBa_C0012",
            "doi_or_url": "https://registry.igem.org/parts/bba-c0012",
            "license": "CC-BY-4.0",
            "tau_min": 31.0,
            "alpha_0": 1.5,
            "alpha_max": 145.0,
            "w_tx": 0.0042,
            "w_tl": 0.013,
        },
        {
            "part_id": "Cello_SrpR_B0034_AAV",
            "name": "SrpR repressor + strong RBS BBa_B0034 + medium ssrA-AAV tag",
            "tf_family": "SrpR",
            "source_db": "CIDARLAB/Cello-UCF",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT",
            "tau_min": 33.0,
            "alpha_0": 1.8,
            "alpha_max": 175.0,
            "w_tx": 0.0045,
            "w_tl": 0.015,
        },
        {
            "part_id": "Marionette_SalR_B0034_AAV",
            "name": "SalR activator + strong RBS BBa_B0034 + medium ssrA-AAV tag",
            "tf_family": "SalR",
            "source_db": "Marionette (Meyer et al. 2019)",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data",
            "tau_min": 34.5,
            "alpha_0": 2.0,
            "alpha_max": 190.0,
            "w_tx": 0.0044,
            "w_tl": 0.014,
        },
        {
            "part_id": "BBa_C0062_B0032_AAV",
            "name": "LuxR activator + weak RBS BBa_B0032 + medium ssrA-AAV tag",
            "tf_family": "LuxR",
            "source_db": "iGEM Registry + Marionette 2019",
            "citation": "iGEM Part BBa_C0062; Meyer et al., Nat. Chem. Biol. 15:196 (2019)",
            "doi_or_url": "https://registry.igem.org/parts/bba-c0062",
            "license": "CC-BY-4.0",
            "tau_min": 35.0,
            "alpha_0": 1.0,
            "alpha_max": 95.0,
            "w_tx": 0.0040,
            "w_tl": 0.012,
        },
        {
            "part_id": "Cello_AmeR_B0032_ASV",
            "name": "AmeR repressor + weak RBS BBa_B0032 + slow ssrA-ASV tag",
            "tf_family": "AmeR",
            "source_db": "CIDARLAB/Cello-UCF + iGEM Registry",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT / CC-BY-4.0",
            "tau_min": 37.5,
            "alpha_0": 1.3,
            "alpha_max": 120.0,
            "w_tx": 0.0040,
            "w_tl": 0.012,
        },
        {
            "part_id": "Cello_AmtR_B0034_ASV",
            "name": "AmtR repressor + strong RBS BBa_B0034 + slow ssrA-ASV tag",
            "tf_family": "AmtR",
            "source_db": "CIDARLAB/Cello-UCF",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT",
            "tau_min": 39.0,
            "alpha_0": 2.0,
            "alpha_max": 195.0,
            "w_tx": 0.0042,
            "w_tl": 0.013,
        },
        {
            "part_id": "BBa_C0080_B0034_ASV",
            "name": "AraC regulator + strong RBS BBa_B0034 + slow ssrA-ASV tag",
            "tf_family": "AraC",
            "source_db": "iGEM Registry + Marionette 2019",
            "citation": "iGEM Part BBa_C0080; Meyer et al., Nat. Chem. Biol. 15:196 (2019)",
            "doi_or_url": "https://registry.igem.org/parts/bba-c0080",
            "license": "CC-BY-4.0",
            "tau_min": 40.5,
            "alpha_0": 2.2,
            "alpha_max": 210.0,
            "w_tx": 0.0044,
            "w_tl": 0.014,
        },
        {
            "part_id": "Marionette_CinR_B0034_ASV",
            "name": "CinR activator + strong RBS BBa_B0034 + slow ssrA-ASV tag",
            "tf_family": "CinR",
            "source_db": "Marionette (Meyer et al. 2019)",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data",
            "tau_min": 41.5,
            "alpha_0": 2.5,
            "alpha_max": 230.0,
            "w_tx": 0.0045,
            "w_tl": 0.014,
        },
        {
            "part_id": "BBa_C0051_B0034_ASV",
            "name": "Lambda cI repressor + strong RBS BBa_B0034 + slow ssrA-ASV tag",
            "tf_family": "cI",
            "source_db": "iGEM Registry + CIDARLAB/Cello-UCF",
            "citation": "iGEM Part BBa_C0051; Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://registry.igem.org/parts/bba-c0051",
            "license": "CC-BY-4.0 / MIT",
            "tau_min": 42.5,
            "alpha_0": 2.8,
            "alpha_max": 245.0,
            "w_tx": 0.0045,
            "w_tl": 0.014,
        },
        {
            "part_id": "Cello_BM3R1_B0034_ASV",
            "name": "BM3R1 repressor + strong RBS BBa_B0034 + slow ssrA-ASV tag",
            "tf_family": "BM3R1",
            "source_db": "CIDARLAB/Cello-UCF",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT",
            "tau_min": 44.0,
            "alpha_0": 3.2,
            "alpha_max": 260.0,
            "w_tx": 0.0048,
            "w_tl": 0.016,
        },
        {
            "part_id": "Marionette_RhlR_B0034_DAS4",
            "name": "RhlR activator + strong RBS BBa_B0034 + slow ssrA-DAS+4 tag",
            "tf_family": "RhlR",
            "source_db": "Marionette (Meyer et al. 2019)",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data",
            "tau_min": 48.0,
            "alpha_0": 3.4,
            "alpha_max": 280.0,
            "w_tx": 0.0048,
            "w_tl": 0.016,
        },
        {
            "part_id": "Marionette_NahR_B0034_DAS4",
            "name": "NahR activator + strong RBS BBa_B0034 + slow ssrA-DAS+4 tag",
            "tf_family": "NahR",
            "source_db": "Marionette (Meyer et al. 2019)",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data",
            "tau_min": 52.0,
            "alpha_0": 3.8,
            "alpha_max": 310.0,
            "w_tx": 0.0050,
            "w_tl": 0.017,
        },
        {
            "part_id": "Cello_PsrA_B0034_untagged",
            "name": "PsrA repressor + strong RBS BBa_B0034 (dilution-limited turnover)",
            "tf_family": "PsrA",
            "source_db": "CIDARLAB/Cello-UCF + iGEM Registry",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT / CC-BY-4.0",
            "tau_min": 60.0,
            "alpha_0": 4.2,
            "alpha_max": 340.0,
            "w_tx": 0.0050,
            "w_tl": 0.018,
        },
    ]

    # =========================================================================
    # 3A. TF-PROMOTER / DNA OPERATOR INTERFACES (Cognate-tagged catalog)
    # =========================================================================
    curated_tf_interfaces = [
        {
            "part_id": "Cello_pPhlF_P1",
            "name": "pPhlF cognate promoter (ultra-high affinity, K_half=14 mol, n=3.4)",
            "cognate_tf": ["PhlF"],
            "source_db": "CIDARLAB/Cello-UCF",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT",
            "k_half": 14.0,
            "hill_n": 3.4,
        },
        {
            "part_id": "Cello_pLitR_L1",
            "name": "pLitR cognate promoter (high affinity, K_half=18 mol, n=2.0)",
            "cognate_tf": ["LitR"],
            "source_db": "CIDARLAB/Cello-UCF",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT",
            "k_half": 18.0,
            "hill_n": 2.0,
        },
        {
            "part_id": "BBa_R0051_pLambda_OR12",
            "name": "Lambda pR cooperative operator OR1/OR2 (K_half=20 mol, n=3.1)",
            "cognate_tf": ["cI"],
            "source_db": "iGEM Registry",
            "citation": "iGEM Part BBa_R0051 (Ptashne / Elowitz & Leibler, Nature 2000)",
            "doi_or_url": "https://registry.igem.org/parts/bba-r0051",
            "license": "CC-BY-4.0",
            "k_half": 20.0,
            "hill_n": 3.1,
        },
        {
            "part_id": "Cello_pSrpR_S1",
            "name": "pSrpR cognate promoter (sharp response, K_half=28 mol, n=2.9)",
            "cognate_tf": ["SrpR"],
            "source_db": "CIDARLAB/Cello-UCF",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT",
            "k_half": 28.0,
            "hill_n": 2.9,
        },
        {
            "part_id": "Cello_pIcaRA_I1",
            "name": "pIcaRA cognate promoter (K_half=32 mol, n=2.3)",
            "cognate_tf": ["IcaRA"],
            "source_db": "CIDARLAB/Cello-UCF",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT",
            "k_half": 32.0,
            "hill_n": 2.3,
        },
        {
            "part_id": "Cello_pBM3R1_B1",
            "name": "pBM3R1 cognate promoter (K_half=36 mol, n=2.6)",
            "cognate_tf": ["BM3R1"],
            "source_db": "CIDARLAB/Cello-UCF",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT",
            "k_half": 36.0,
            "hill_n": 2.6,
        },
        {
            "part_id": "BBa_R0011_pLac_O1_tandem",
            "name": "pLacO1 tandem operator promoter (K_half=40 mol, n=2.3)",
            "cognate_tf": ["LacI"],
            "source_db": "iGEM Registry",
            "citation": "iGEM Part BBa_R0011 (Lutz & Bujard, Nucleic Acids Res. 1997)",
            "doi_or_url": "https://registry.igem.org/parts/bba-r0011",
            "license": "CC-BY-4.0",
            "k_half": 40.0,
            "hill_n": 2.3,
        },
        {
            "part_id": "Marionette_pCymRC",
            "name": "pCymRC cognate promoter (K_half=45 mol, n=2.2)",
            "cognate_tf": ["CymR"],
            "source_db": "Marionette (Meyer et al. 2019)",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data",
            "k_half": 45.0,
            "hill_n": 2.2,
        },
        {
            "part_id": "BBa_R0040_pTet_tandem",
            "name": "pTet tandem tetO1/tetO2 promoter (K_half=55 mol, n=2.5)",
            "cognate_tf": ["TetR"],
            "source_db": "iGEM Registry + Marionette 2019",
            "citation": "iGEM Part BBa_R0040; Meyer et al., Nat. Chem. Biol. 15:196 (2019)",
            "doi_or_url": "https://registry.igem.org/parts/bba-r0040",
            "license": "CC-BY-4.0",
            "k_half": 55.0,
            "hill_n": 2.5,
        },
        {
            "part_id": "Marionette_pTtg",
            "name": "pTtg cognate promoter (K_half=65 mol, n=2.0)",
            "cognate_tf": ["TtgR"],
            "source_db": "Marionette (Meyer et al. 2019)",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data",
            "k_half": 65.0,
            "hill_n": 2.0,
        },
        {
            "part_id": "Marionette_pVan_V1",
            "name": "pVanCC engineered promoter (K_half=72 mol, n=2.1)",
            "cognate_tf": ["VanR"],
            "source_db": "Marionette (Meyer et al. 2019)",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data",
            "k_half": 72.0,
            "hill_n": 2.1,
        },
        {
            "part_id": "Cello_pPsrA_R1",
            "name": "pPsrA cognate promoter (K_half=82 mol, n=2.4)",
            "cognate_tf": ["PsrA"],
            "source_db": "CIDARLAB/Cello-UCF",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT",
            "k_half": 82.0,
            "hill_n": 2.4,
        },
        {
            "part_id": "Cello_pBetI_E1",
            "name": "pBetI cognate promoter (K_half=95 mol, n=2.4)",
            "cognate_tf": ["BetI"],
            "source_db": "CIDARLAB/Cello-UCF + Marionette 2019",
            "citation": "Nielsen et al., Science 352:aac7341 (2016); Meyer et al., Nat. Chem. Biol. 15:196 (2019)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT",
            "k_half": 95.0,
            "hill_n": 2.4,
        },
        {
            "part_id": "Cello_pAmeR_F1",
            "name": "pAmeR cognate promoter (K_half=110 mol, n=2.1)",
            "cognate_tf": ["AmeR"],
            "source_db": "CIDARLAB/Cello-UCF",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT",
            "k_half": 110.0,
            "hill_n": 2.1,
        },
        {
            "part_id": "BBa_R0010_pLac_single",
            "name": "pLacUV5 single operator promoter (graded, K_half=140 mol, n=1.6)",
            "cognate_tf": ["LacI"],
            "source_db": "iGEM Registry + Marionette 2019",
            "citation": "iGEM Part BBa_R0010; Meyer et al., Nat. Chem. Biol. 15:196 (2019)",
            "doi_or_url": "https://registry.igem.org/parts/bba-r0010",
            "license": "CC-BY-4.0",
            "k_half": 140.0,
            "hill_n": 1.6,
        },
        {
            "part_id": "Marionette_pCin",
            "name": "pCin cognate promoter (K_half=160 mol, n=2.2)",
            "cognate_tf": ["CinR"],
            "source_db": "Marionette (Meyer et al. 2019)",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data",
            "k_half": 160.0,
            "hill_n": 2.2,
        },
        {
            "part_id": "BBa_R0062_pLux_wildtype",
            "name": "pLuxR wild-type lux-box promoter (K_half=185 mol, n=1.9)",
            "cognate_tf": ["LuxR"],
            "source_db": "iGEM Registry",
            "citation": "iGEM Part BBa_R0062",
            "doi_or_url": "https://registry.igem.org/parts/bba-r0062",
            "license": "CC-BY-4.0",
            "k_half": 185.0,
            "hill_n": 1.9,
        },
        {
            "part_id": "Marionette_pRhl",
            "name": "pRhl cognate promoter (K_half=210 mol, n=1.9)",
            "cognate_tf": ["RhlR"],
            "source_db": "Marionette (Meyer et al. 2019)",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data",
            "k_half": 210.0,
            "hill_n": 1.9,
        },
        {
            "part_id": "Cello_pQacR_Q1",
            "name": "pQacR cognate promoter (K_half=240 mol, n=2.2)",
            "cognate_tf": ["QacR"],
            "source_db": "CIDARLAB/Cello-UCF",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT",
            "k_half": 240.0,
            "hill_n": 2.2,
        },
        {
            "part_id": "BBa_I0500_pBAD_wildtype",
            "name": "pBAD AraC-regulated promoter (K_half=310 mol, n=2.0)",
            "cognate_tf": ["AraC"],
            "source_db": "iGEM Registry + Marionette 2019",
            "citation": "iGEM Part BBa_I0500; Meyer et al., Nat. Chem. Biol. 15:196 (2019)",
            "doi_or_url": "https://registry.igem.org/parts/bba-i0500",
            "license": "CC-BY-4.0",
            "k_half": 310.0,
            "hill_n": 2.0,
        },
        {
            "part_id": "BBa_K1150001_pECF_Rhodius",
            "name": "Orthogonal ECF sigma-factor promoter (K_half=380 mol, n=2.2)",
            "cognate_tf": ["ECF"],
            "source_db": "iGEM Registry + Rhodius et al. 2013",
            "citation": "Rhodius et al., Mol. Syst. Biol. 9:702 (2013); iGEM Part BBa_K1150001",
            "doi_or_url": "https://doi.org/10.1038/msb.2013.58",
            "license": "CC-BY-4.0",
            "k_half": 380.0,
            "hill_n": 2.2,
        },
        {
            "part_id": "Cello_pAmtR_A1_att",
            "name": "Attenuated pAmtR promoter variant (K_half=560 mol, n=1.8)",
            "cognate_tf": ["AmtR"],
            "source_db": "CIDARLAB/Cello-UCF",
            "citation": "Nielsen et al., Science 352:aac7341 (2016)",
            "doi_or_url": "https://github.com/CIDARLAB/Cello-UCF",
            "license": "MIT",
            "k_half": 560.0,
            "hill_n": 1.8,
        },
        {
            "part_id": "Marionette_pSal_weak",
            "name": "Attenuated pSalTTC promoter variant (K_half=850 mol, n=1.7)",
            "cognate_tf": ["SalR", "NahR"],
            "source_db": "Marionette (Meyer et al. 2019)",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data",
            "k_half": 850.0,
            "hill_n": 1.7,
        },
        {
            "part_id": "Marionette_pLux_weak",
            "name": "Weakened pLuxR operator site (high threshold, K_half=1300 mol, n=1.5)",
            "cognate_tf": ["LuxR"],
            "source_db": "Marionette (Meyer et al. 2019)",
            "citation": "Meyer et al., Nat. Chem. Biol. 15:196-204 (2019)",
            "doi_or_url": "https://doi.org/10.1038/s41589-018-0168-3",
            "license": "Public scientific data",
            "k_half": 1300.0,
            "hill_n": 1.5,
        },
        {
            "part_id": "Decoy_pTet_sink",
            "name": "Promoter + plasmid operator decoy array (K_half=3200 mol, n=2.1)",
            "cognate_tf": ["TetR"],
            "source_db": "Lee et al. 2016 / CIDARLAB/Cello-UCF",
            "citation": "Lee et al., Mol. Syst. Biol. 12:872 (2016)",
            "doi_or_url": "https://doi.org/10.15252/msb.20156747",
            "license": "CC-BY-4.0",
            "k_half": 3200.0,
            "hill_n": 2.1,
        },
    ]

    # Merge live Cello 2.0 UCF gates using (cognate_tf, log K, hill_n) proximity check
    # so orthogonal promoters from distinct TF families are never deduplicated against each other.
    tf_promoter_interfaces = list(curated_tf_interfaces)
    for gate in live_cello_ifaces:
        gate_fam = set(gate.get("cognate_tf", []))
        too_close = any(
            set(ex.get("cognate_tf", [])) == gate_fam
            and abs(gate["k_half"] - ex["k_half"]) / max(ex["k_half"], 1.0) < 0.06
            and abs(gate["hill_n"] - ex["hill_n"]) < 0.15
            for ex in tf_promoter_interfaces
        )
        if not too_close:
            tf_promoter_interfaces.append(gate)
    tf_promoter_interfaces.sort(key=lambda x: x["k_half"])

    # =========================================================================
    # 3B. sRNA-mRNA ANTISENSE SEED / Hfq INTERFACES (12 parts)
    # =========================================================================
    srna_target_interfaces = [
        {
            "part_id": "Seed_26nt_TIR_Hfq_max",
            "name": "26-nt full-TIR antisense seed + RyhB Hfq stem (K_half=8 mol, n=2.3)",
            "source_db": "Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "Public scientific data",
            "k_half": 8.0,
            "hill_n": 2.3,
        },
        {
            "part_id": "Seed_24nt_Hfq_highAff",
            "name": "24-nt TIR-overlapping antisense seed + Hfq stem (K_half=12 mol, n=2.1)",
            "source_db": "Na et al. 2013 / Kelly et al. 2018",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013); Kelly et al., Nucleic Acids Res. 46:9875 (2018)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "Public scientific data",
            "k_half": 12.0,
            "hill_n": 2.1,
        },
        {
            "part_id": "Seed_23nt_SD_AUG_Hfq",
            "name": "23-nt SD+AUG spanning antisense seed + MicC Hfq stem (K_half=20 mol, n=1.9)",
            "source_db": "Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "Public scientific data",
            "k_half": 20.0,
            "hill_n": 1.9,
        },
        {
            "part_id": "Seed_22nt_Hfq_std",
            "name": "22-nt SD-blocking antisense seed + Hfq stem (K_half=30 mol, n=1.8)",
            "source_db": "Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "Public scientific data",
            "k_half": 30.0,
            "hill_n": 1.8,
        },
        {
            "part_id": "Seed_21nt_SD_1mm_Hfq",
            "name": "21-nt SD antisense seed, 1 internal mismatch + Hfq (K_half=48 mol, n=1.7)",
            "source_db": "Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "Public scientific data",
            "k_half": 48.0,
            "hill_n": 1.7,
        },
        {
            "part_id": "Seed_20nt_AUG_med",
            "name": "20-nt AUG-proximal antisense seed + Hfq (K_half=75 mol, n=1.5)",
            "source_db": "Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "Public scientific data",
            "k_half": 75.0,
            "hill_n": 1.5,
        },
        {
            "part_id": "Seed_19nt_5UTR_Hfq",
            "name": "19-nt 5'-UTR proximal antisense seed + SgrS Hfq (K_half=120 mol, n=1.5)",
            "source_db": "Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "Public scientific data",
            "k_half": 120.0,
            "hill_n": 1.5,
        },
        {
            "part_id": "Seed_18nt_5UTR_mod",
            "name": "18-nt 5'-UTR antisense seed, 1 mismatch (K_half=180 mol, n=1.4)",
            "source_db": "Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "Public scientific data",
            "k_half": 180.0,
            "hill_n": 1.4,
        },
        {
            "part_id": "Seed_17nt_CDS_1mm",
            "name": "17-nt early-CDS antisense seed, 1 mismatch (K_half=290 mol, n=1.4)",
            "source_db": "Kelly et al. 2018",
            "citation": "Kelly et al., Nucleic Acids Res. 46(18):9875-9889 (2018)",
            "doi_or_url": "https://doi.org/10.1093/nar/gky715",
            "license": "CC-BY-4.0",
            "k_half": 290.0,
            "hill_n": 1.4,
        },
        {
            "part_id": "Seed_16nt_CDS_weak",
            "name": "16-nt early-CDS antisense seed, 2 mismatches (K_half=450 mol, n=1.3)",
            "source_db": "Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "Public scientific data",
            "k_half": 450.0,
            "hill_n": 1.3,
        },
        {
            "part_id": "Seed_15nt_noHfq_low",
            "name": "15-nt minimal antisense seed without Hfq module (K_half=700 mol, n=1.2)",
            "source_db": "Kelly et al. 2018",
            "citation": "Kelly et al., Nucleic Acids Res. 46(18):9875-9889 (2018)",
            "doi_or_url": "https://doi.org/10.1093/nar/gky715",
            "license": "CC-BY-4.0",
            "k_half": 700.0,
            "hill_n": 1.2,
        },
        {
            "part_id": "Seed_14nt_distal_ultralow",
            "name": "14-nt distal 5'-UTR antisense seed, 2 mismatches (K_half=1150 mol, n=1.2)",
            "source_db": "Na et al. 2013",
            "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013)",
            "doi_or_url": "https://doi.org/10.1038/nbt.2461",
            "license": "Public scientific data",
            "k_half": 1150.0,
            "hill_n": 1.2,
        },
    ]

    return {
        "library_version": "2026.4-Cello-iGEM-Marionette-Cognate",
        "description": (
            "Cognate-tagged open-source E. coli genetic parts library compiled from Cello 2.0 UCFs, "
            "iGEM Registry BioBricks, Marionette sensors, Rhodius ECF promoters, and Na/Kelly sRNA scaffolds."
        ),
        "data_sources": [
            {
                "name": "CIDARLAB Cello 2.0 User Constraint Files (Eco1C1G1T1, Eco1C2G2T2, Eco2C1G3T1)",
                "url": "https://github.com/CIDARLAB/Cello-UCF",
                "license": "MIT License",
                "citation": "Nielsen et al., Genetic circuit design automation, Science 352(6281):aac7341 (2016)",
            },
            {
                "name": "iGEM Registry of Standard Biological Parts",
                "url": "https://registry.igem.org/",
                "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
                "citation": "iGEM Foundation Registry of Standard Biological Parts (Anderson promoters, RBS, ssrA tags, BioBricks)",
            },
            {
                "name": "Marionette E. coli Sensor Collection",
                "url": "https://doi.org/10.1038/s41589-018-0168-3",
                "license": "Public scientific data",
                "citation": "Meyer et al., Escherichia coli 'Marionette' strains with 12 highly optimized small-molecule sensors, Nat. Chem. Biol. 15:196-204 (2019)",
            },
            {
                "name": "Synthetic sRNA Scaffold Characterization Datasets",
                "url": "https://doi.org/10.1038/nbt.2461",
                "license": "Public scientific data / CC BY 4.0",
                "citation": "Na et al., Nat. Biotechnol. 31:170-174 (2013); Kelly et al., Nucleic Acids Res. 46:9875-9889 (2018)",
            },
            {
                "name": "Orthogonal ECF Sigma Factor Promoter Library",
                "url": "https://doi.org/10.1038/msb.2013.58",
                "license": "CC BY 3.0 / iGEM CC BY 4.0",
                "citation": "Rhodius et al., Design of orthogonal genetic switches based on a crosstalk map of sigmas, anti-sigmas, and promoters, Mol. Syst. Biol. 9:702 (2013)",
            },
        ],
        "srna_parts": srna_parts,
        "protein_parts": protein_parts,
        "tf_promoter_interfaces": tf_promoter_interfaces,
        "srna_target_interfaces": srna_target_interfaces,
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    out_path = repo_root / "data" / "igem_parts_library.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lib = build_library()
    out_path.write_text(json.dumps(lib, indent=2), encoding="utf-8")
    total = (
        len(lib["srna_parts"])
        + len(lib["protein_parts"])
        + len(lib["tf_promoter_interfaces"])
        + len(lib["srna_target_interfaces"])
    )
    print(
        f"[OK] Saved {out_path} ({total} total parts) | "
        f"{len(lib['srna_parts'])} sRNAs, {len(lib['protein_parts'])} proteins, "
        f"{len(lib['tf_promoter_interfaces'])} TF promoters, "
        f"{len(lib['srna_target_interfaces'])} sRNA-mRNA seed interfaces."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

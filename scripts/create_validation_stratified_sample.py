"""Create a reproducible stratified validation sample from eval_dataset.jsonl.

The source eval set does not contain explicit type labels. This script derives
the stratification metadata from contract family and main clause/option, then
samples within family x broad type strata.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "eval_dataset.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "data_for_validation"
DEFAULT_SEED = 20260615
DEFAULT_FRACTION = 0.20


BROAD_TYPES = {
    "general": "General, Definitions and Contract Administration",
    "parties": "Parties, Roles, Personnel and Subcontracting",
    "payment": "Payment, Valuation and Final Account",
    "changes": "Changes, Claims and Compensation Events",
    "quality": "Quality, Testing, Defects and Materials",
    "risk": "Risk, Liability, Insurance and Exceptional Events",
    "termination": "Suspension, Termination and Post-Termination",
    "time": "Time, Programme, Progress and Taking Over",
    "dispute": "Dispute Avoidance and Resolution",
    "unknown": "Unknown / Manual Review",
}


FIDIC_ORIGINAL_TYPES = {
    1: ("General Provisions", "general"),
    2: ("Employer", "parties"),
    3: ("Engineer", "parties"),
    4: ("Contractor", "parties"),
    5: ("Nominated Subcontractors", "parties"),
    6: ("Staff and Labour", "parties"),
    7: ("Plant, Materials and Workmanship", "quality"),
    8: ("Commencement, Delays and Suspension", "time"),
    9: ("Tests on Completion", "quality"),
    10: ("Employer's Taking Over", "time"),
    11: ("Defects after Taking Over", "quality"),
    12: ("Measurement and Valuation", "payment"),
    13: ("Variations and Adjustments", "changes"),
    14: ("Contract Price and Payment", "payment"),
    15: ("Termination by Employer", "termination"),
    16: ("Suspension and Termination by Contractor", "termination"),
    17: ("Care of the Works and Indemnities", "risk"),
    18: ("Exceptional Events", "risk"),
    19: ("Insurance", "risk"),
    20: ("Employer's and Contractor's Claims", "changes"),
    21: ("Disputes and Arbitration", "dispute"),
}


NEC_ORIGINAL_TYPES = {
    1: ("Interpretation and the Law", "general"),
    2: ("The Contractor's Main Responsibilities", "parties"),
    3: ("The Programme", "time"),
    4: ("Quality Management", "quality"),
    5: ("Payment", "payment"),
    6: ("Compensation Events", "changes"),
    7: ("Title", "quality"),
    8: ("Liabilities and Insurance", "risk"),
    9: ("Termination", "termination"),
}


NEC_SECTION_OVERRIDES = {
    "21.2": ("Contractor's Design", "parties"),
    "36.2": ("Acceleration", "time"),
    "53.2": ("Final Assessment", "payment"),
    "60.1": ("Compensation Events", "changes"),
    "61.3": ("Notifying Compensation Events", "changes"),
    "62.5": ("Quotations for Compensation Events", "changes"),
    "63.12": ("Assessing Compensation Events", "changes"),
    "74.1": ("Use of Materials", "quality"),
    "84.1": ("Insurance Policies", "risk"),
    "85.1": ("Insurance by the Client", "risk"),
    "93.1": ("Payment on Termination", "termination"),
}


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main_section(section: str) -> int | None:
    section = (section or "").strip()
    digits = []
    for ch in section:
        if ch.isdigit():
            digits.append(ch)
        elif digits:
            break
    if not digits:
        return None
    return int("".join(digits))


def nec_main_section(section: str) -> int | None:
    section = (section or "").strip()
    for ch in section:
        if ch.isdigit():
            return int(ch)
    return None


def contract_family(contract: str) -> str:
    contract = contract or ""
    if contract.startswith("FIDIC"):
        return "FIDIC"
    if contract.startswith("NEC") or contract.startswith("Option W"):
        return "NEC"
    return "OTHER"


def classify_row(row: Dict[str, Any]) -> Tuple[str, str]:
    family = contract_family(str(row.get("contract", "")))
    section = str(row.get("section", "")).strip()

    if family == "FIDIC":
        original_type, broad_key = FIDIC_ORIGINAL_TYPES.get(
            main_section(section) or -1, ("Unknown FIDIC Clause", "unknown")
        )
    elif family == "NEC":
        if section.startswith("W1"):
            original_type, broad_key = ("Dispute Resolution Option W1", "dispute")
        elif section.startswith("W2"):
            original_type, broad_key = ("Dispute Resolution Option W2", "dispute")
        elif section in NEC_SECTION_OVERRIDES:
            original_type, broad_key = NEC_SECTION_OVERRIDES[section]
        else:
            original_type, broad_key = NEC_ORIGINAL_TYPES.get(
                nec_main_section(section) or -1, ("Unknown NEC Clause", "unknown")
            )
    else:
        original_type, broad_key = ("Unknown Contract Family", "unknown")

    return BROAD_TYPES[broad_key], original_type


def row_key(row: Dict[str, Any]) -> str:
    fields = [
        str(row.get("contract", "")),
        str(row.get("section", "")),
        str(row.get("question", "")),
        str(row.get("answer", "")),
    ]
    return hashlib.sha256("\n".join(fields).encode("utf-8")).hexdigest()[:16]


def allocate_targets(
    strata: Dict[str, List[Dict[str, Any]]], fraction: float, total_target: int
) -> Dict[str, int]:
    raw = {sid: len(rows) * fraction for sid, rows in strata.items()}
    targets = {sid: max(1, math.floor(q)) for sid, q in raw.items()}

    while sum(targets.values()) < total_target:
        candidates = sorted(
            strata,
            key=lambda sid: (raw[sid] - targets[sid], len(strata[sid]), sid),
            reverse=True,
        )
        for sid in candidates:
            if targets[sid] < len(strata[sid]):
                targets[sid] += 1
                break

    while sum(targets.values()) > total_target:
        candidates = sorted(
            strata,
            key=lambda sid: (
                targets[sid] <= 1,
                targets[sid] - raw[sid],
                len(strata[sid]),
                sid,
            ),
            reverse=True,
        )
        for sid in candidates:
            if targets[sid] > 1:
                targets[sid] -= 1
                break

    return targets


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fraction", type=float, default=DEFAULT_FRACTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    rows = load_jsonl(args.input)
    total_target = round(len(rows) * args.fraction)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    enriched: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        family = contract_family(str(row.get("contract", "")))
        broad_type, original_type = classify_row(row)
        source_row = dict(row)
        source_row.update(
            {
                "source_dataset": str(args.input.relative_to(PROJECT_ROOT)),
                "source_index": idx,
                "row_id": idx + 1,
                "source_row_key": row_key(row),
                "family": family,
                "type": broad_type,
                "original_type": original_type,
                "stratum_id": f"{family}__{broad_type}",
                "stratification_fields": ["family", "type"],
                "stratification_rule_version": "contract_section_taxonomy_v1",
                "sample_fraction": args.fraction,
                "sampling_seed": args.seed,
            }
        )
        enriched.append(source_row)

    strata: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in enriched:
        strata[row["stratum_id"]].append(row)

    targets = allocate_targets(strata, args.fraction, total_target)

    selected: List[Dict[str, Any]] = []
    stratum_rows: List[Dict[str, Any]] = []
    rng = random.Random(args.seed)
    for sid in sorted(strata):
        rows_in_stratum = list(strata[sid])
        rng.shuffle(rows_in_stratum)
        target = targets[sid]
        chosen_keys = {row["source_row_key"] for row in rows_in_stratum[:target]}
        family, broad_type = sid.split("__", 1)
        stratum_rows.append(
            {
                "stratum_id": sid,
                "family": family,
                "type": broad_type,
                "population_n": len(rows_in_stratum),
                "raw_quota": round(len(rows_in_stratum) * args.fraction, 4),
                "sample_n": target,
                "sample_fraction_realized": round(target / len(rows_in_stratum), 4),
            }
        )
        for rank, row in enumerate(rows_in_stratum, start=1):
            row["stratum_size"] = len(rows_in_stratum)
            row["stratum_sample_n"] = target
            row["stratum_random_rank"] = rank
            row["selected_for_validation"] = row["source_row_key"] in chosen_keys
            if row["selected_for_validation"]:
                selected.append(row)

    selected.sort(key=lambda r: (r["stratum_id"], r["stratum_random_rank"], r["row_id"]))
    for sample_id, row in enumerate(selected, start=1):
        row["sample_id"] = sample_id

    sample_jsonl = args.output_dir / "validation_sample_stratified_20pct.jsonl"
    sample_csv = args.output_dir / "validation_sample_stratified_20pct.csv"
    strata_csv = args.output_dir / "validation_sample_strata_allocation.csv"
    manifest_json = args.output_dir / "validation_sample_stratified_manifest.json"
    manifest_md = args.output_dir / "validation_sample_stratified_manifest.md"

    write_jsonl(sample_jsonl, selected)

    csv_fields = [
        "sample_id",
        "row_id",
        "source_index",
        "source_row_key",
        "family",
        "contract",
        "section",
        "type",
        "original_type",
        "stratum_id",
        "stratum_size",
        "stratum_sample_n",
        "stratum_random_rank",
        "question",
        "context",
        "answer",
    ]
    write_csv(sample_csv, selected, csv_fields)
    write_csv(
        strata_csv,
        sorted(stratum_rows, key=lambda r: r["stratum_id"]),
        [
            "stratum_id",
            "family",
            "type",
            "population_n",
            "raw_quota",
            "sample_n",
            "sample_fraction_realized",
        ],
    )

    manifest = {
        "created_on": date.today().isoformat(),
        "source_dataset": str(args.input.relative_to(PROJECT_ROOT)),
        "output_sample_jsonl": str(sample_jsonl.relative_to(PROJECT_ROOT)),
        "output_sample_csv": str(sample_csv.relative_to(PROJECT_ROOT)),
        "output_strata_csv": str(strata_csv.relative_to(PROJECT_ROOT)),
        "population_n": len(rows),
        "sample_n": len(selected),
        "requested_fraction": args.fraction,
        "realized_fraction": round(len(selected) / len(rows), 6),
        "random_seed": args.seed,
        "stratification_fields": ["family", "type"],
        "stratification_rule_version": "contract_section_taxonomy_v1",
        "allocation_method": (
            "Proportional allocation with at least one sample per non-empty "
            "stratum; remaining slots are assigned to strata with the largest "
            "positive quota deficit after the minimum allocation."
        ),
        "family_counts_population": dict(Counter(r["family"] for r in enriched)),
        "family_counts_sample": dict(Counter(r["family"] for r in selected)),
        "strata": sorted(stratum_rows, key=lambda r: r["stratum_id"]),
        "notes": [
            "family is derived from the contract field.",
            "type and original_type are deterministic labels derived from contract family and main section/option.",
            "The output JSONL preserves all original source fields and appends sampling metadata.",
        ],
    }
    manifest_json.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# Stratified Validation Sample Manifest",
        "",
        f"- Source dataset: `{manifest['source_dataset']}`",
        f"- Population size: {manifest['population_n']}",
        f"- Requested sampling fraction: {manifest['requested_fraction']}",
        f"- Sample size: {manifest['sample_n']}",
        f"- Realized fraction: {manifest['realized_fraction']}",
        f"- Random seed: {manifest['random_seed']}",
        f"- Stratification fields: `{', '.join(manifest['stratification_fields'])}`",
        f"- Rule version: `{manifest['stratification_rule_version']}`",
        f"- Allocation method: {manifest['allocation_method']}",
        "",
        "## Steps",
        "",
        "1. Read all rows from `data/processed/eval_dataset.jsonl`.",
        "2. Assign 1-based `row_id` and 0-based `source_index`.",
        "3. Derive `family` from `contract`: FIDIC contracts -> FIDIC; NEC/Option W contracts -> NEC.",
        "4. Derive `original_type` and broad `type` from contract family plus main section/option using the taxonomy embedded in `scripts/create_validation_stratified_sample.py`.",
        "5. Form strata by `family x type`.",
        "6. Allocate a 20% total sample proportionally across strata, with at least one row per non-empty stratum.",
        "7. Shuffle rows within each stratum using the fixed seed and select the first allocated rows.",
        "8. Write sampled JSONL, reviewer-friendly CSV, stratum allocation CSV, and this manifest.",
        "",
        "## Outputs",
        "",
        f"- Sample JSONL: `{manifest['output_sample_jsonl']}`",
        f"- Sample CSV: `{manifest['output_sample_csv']}`",
        f"- Stratum allocation CSV: `{manifest['output_strata_csv']}`",
        f"- Manifest JSON: `{manifest_json.relative_to(PROJECT_ROOT)}`",
        "",
        "## Strata",
        "",
        "| stratum_id | population_n | sample_n | realized_fraction |",
        "|---|---:|---:|---:|",
    ]
    for row in sorted(stratum_rows, key=lambda r: r["stratum_id"]):
        md_lines.append(
            f"| {row['stratum_id']} | {row['population_n']} | {row['sample_n']} | "
            f"{row['sample_fraction_realized']} |"
        )
    manifest_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

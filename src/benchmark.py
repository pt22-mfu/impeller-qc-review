"""Authoritative disk-backed loader for Stage 2-6C model benchmarks, QC policies, and dataset audits."""
import csv
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _read_json(path: Path) -> dict:
    assert path.is_file(), f"Missing benchmark artifact: {path}"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _count_unsupported_splits(manifest_path: Path) -> dict:
    counts = {"train": 0, "validation": 0, "test": 0, "total": 0}
    categories = {}
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                split = row.get("split", "")
                cat = row.get("category", "unknown")
                if split in counts:
                    counts[split] += 1
                counts["total"] += 1
                categories[cat] = categories.get(cat, 0) + 1
    return {"splits": counts, "categories": categories}


def load_benchmark_data(base_dir=None) -> dict:
    """Load exact model benchmarks, policies, and dataset audit metrics directly from outputs/."""
    root = Path(base_dir) if base_dir is not None else ROOT_DIR
    out_dir = root / "outputs"

    test_bench = _read_json(out_dir / "test_benchmark.json")
    checker_test = _read_json(out_dir / "input_checker" / "test_metrics.json")
    audit = _read_json(out_dir / "data" / "audit.json")
    qc_policy = _read_json(out_dir / "mobilenetv2" / "qc_policy.json")
    checker_policy = _read_json(out_dir / "input_checker" / "input_checker_policy.json")
    unsupp_stats = _count_unsupported_splits(out_dir / "data" / "unsupported_manifest.csv")

    comp = test_bench["model_comparison_at_0_50"]
    base_m = comp["baseline_logistic_regression"]
    mnv2_m = comp["mobilenetv2_transfer_learning"]
    locked = test_bench["locked_qc_policy_test_performance"]
    routing = locked["routing_actions"]
    workload = locked["operator_workload"]

    supp_eval = checker_test["supported_evaluation"]
    unsupp_eval = checker_test["unsupported_evaluation"]

    return {
        "executive_kpis": {
            "mobilenetv2_accuracy_pct": round(mnv2_m["accuracy"] * 100.0, 2),
            "mobilenetv2_f1_pct": round(mnv2_m["f1"] * 100.0, 2),
            "baseline_f1_pct": round(base_m["f1"] * 100.0, 2),
            "defect_escape_rate_pct": routing["pass_candidate"]["defect_escape_rate_pct"],
            "hold_precision_pct": routing["hold"]["hold_precision_pct"],
            "workload_reduction_pct": workload["workload_reduction_pct"],
            "test_samples": test_bench["dataset"]["samples_evaluated"],
        },
        "model_comparison": {
            "test_samples": test_bench["dataset"]["samples_evaluated"],
            "actual_ok": test_bench["dataset"]["actual_ok_samples"],
            "actual_defective": test_bench["dataset"]["actual_defective_samples"],
            "baseline": base_m,
            "mobilenetv2": mnv2_m,
        },
        "qc_routing": {
            "pass_threshold": locked["pass_threshold"],
            "hold_threshold": locked["hold_threshold"],
            "constraints": qc_policy["routing_policy"]["constraints"],
            "actions": routing,
            "workload": workload,
        },
        "input_checker": {
            "threshold": round(float(checker_policy["threshold"]), 4),
            "total_test_samples": checker_test["total_test_samples"],
            "overall_accuracy_pct": round(checker_test["overall_accuracy"] * 100.0, 2),
            "supported_total": supp_eval["total_supported"],
            "supported_accepted": supp_eval["supported_accepted"],
            "supported_acceptance_pct": round(supp_eval["supported_acceptance_rate"] * 100.0, 2),
            "unsupported_total": unsupp_eval["total_unsupported"],
            "unsupported_rejected": unsupp_eval["unsupported_rejected"],
            "unsupported_wrongly_accepted": unsupp_eval["unsupported_wrongly_accepted"],
            "unsupported_rejection_pct": round(unsupp_eval["unsupported_rejection_rate"] * 100.0, 2),
            "category_breakdown": unsupp_eval["category_breakdown"],
            "confusion_matrix": checker_test["confusion_matrix"],
        },
        "dataset_audit": {
            "casting": audit,
            "unsupported": unsupp_stats,
        },
        "limitations": [
            "Single Kaggle casting acquisition fixture (uniform lighting/background); real shop-floor camera feeds require domain validation.",
            "Physical-part independence across casting splits is unverified because the source archive provides no physical part IDs (mitigated via exact-pixel dedup + pHash <= 2 grouping).",
            "Stage 1 Input Checker held-out unsupported test denominator is small (N=17), with 2 false accepts (1 bearing, 1 misoriented impeller).",
        ],
    }

"""Held-out test catalog, manifest helpers, and byte-exact image loading."""
import csv
from pathlib import Path
from zipfile import ZipFile

BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_MANIFEST_PATH = BASE_DIR / "outputs" / "data" / "split_manifest.csv"
UNSUPP_MANIFEST_PATH = BASE_DIR / "outputs" / "data" / "unsupported_manifest.csv"
CASTING_HELD_OUT_ZIP = BASE_DIR / "data" / "held_out_test" / "casting_held_out_test.zip"
UNSUPP_HELD_OUT_ZIP = BASE_DIR / "data" / "held_out_test" / "unsupported_held_out_test.zip"
ORIG_CASTING_ZIP = BASE_DIR / "casting_data.zip"
ORIG_UNSUPP_ZIP = BASE_DIR / "unsupported_data.zip"

KAGGLE_CASTING_URL = (
    "https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product"
)
KAGGLE_CASTING_CREATOR = "Ravirajsinh Dabhi"
KAGGLE_CASTING_LICENSE = "CC BY-NC-ND 4.0"

QUICK_EXAMPLES = {
    "unsupported": {
        "id": "quick_unsupported",
        "label": "Unsupported part",
        "path": BASE_DIR / "sample_assets" / "sample_unsupported.jpg",
        "filename": "sample_unsupported.jpg",
    },
    "pass": {
        "id": "quick_pass",
        "label": "Pass Candidate",
        "path": BASE_DIR / "sample_assets" / "sample_pass.jpeg",
        "filename": "sample_pass.jpeg",
    },
    "review": {
        "id": "quick_review",
        "label": "Manual Review",
        "path": BASE_DIR / "sample_assets" / "sample_review.jpeg",
        "filename": "sample_review.jpeg",
    },
    "hold": {
        "id": "quick_hold",
        "label": "Hold",
        "path": BASE_DIR / "sample_assets" / "sample_hold.jpeg",
        "filename": "sample_hold.jpeg",
    },
}


def _read_split_manifest(manifest_path: Path):
    """Read a manifest CSV, returning (split_counts, test_rows)."""
    test_rows = []
    counts = {"train": 0, "validation": 0, "test": 0}
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                split = row["split"]
                counts[split] = counts.get(split, 0) + 1
                if split == "test":
                    test_rows.append(row)
    return counts, test_rows


def load_test_catalog(base_dir=BASE_DIR):
    """Load frozen manifests and prepare blind reviewer test catalogs (interleaved by SHA-256)."""
    root = Path(base_dir)
    split_manifest = root / "outputs" / "data" / "split_manifest.csv"
    unsupp_manifest = root / "outputs" / "data" / "unsupported_manifest.csv"

    split_counts, casting_test = _read_split_manifest(split_manifest)
    casting_test.sort(key=lambda r: r["sha256"])
    casting_entries = []
    for idx, r in enumerate(casting_test, start=1):
        rel_subpath = r["image_path"].replace("casting_data/test/", "")
        casting_entries.append({
            "kind": "casting",
            "index": idx,
            "blind_label": f"Casting Test #{idx:04d} [id:{r['sha256'][:8]}]",
            "zip_entry": f"images/{rel_subpath}",
            "original_path": r["image_path"],
            "original_filename": Path(r["image_path"]).name,
            "actual_label": "Defective (def_front)" if r["target"] == "1" else "OK (ok_front)",
            "target": r["target"],
            "sha256": r["sha256"],
            "group_id": r["group_id"],
            "source": "Real-Life Industrial Dataset of Casting Product (Kaggle)",
            "creator": KAGGLE_CASTING_CREATOR,
            "license": KAGGLE_CASTING_LICENSE,
            "source_url": KAGGLE_CASTING_URL,
        })

    unsupp_counts, unsupp_test = _read_split_manifest(unsupp_manifest)
    unsupp_test.sort(key=lambda r: r["sha256"])
    unsupp_entries = []
    for idx, r in enumerate(unsupp_test, start=1):
        fname = Path(r["image_path"]).name
        unsupp_entries.append({
            "kind": "unsupported",
            "index": idx,
            "blind_label": f"Unsupported Test #{idx:02d} [id:{r['sha256'][:8]}]",
            "zip_entry": f"images/{fname}",
            "original_path": r["image_path"],
            "original_filename": fname,
            "actual_label": f"Unsupported ({r['category']})",
            "category": r["category"],
            "sha256": r["sha256"],
            "group_id": r["group_id"],
            "source": r["source"],
            "creator": r["creator"],
            "license": r["license"],
            "source_url": r["source_url"],
        })

    return {
        "casting": casting_entries,
        "unsupported": unsupp_entries,
        "split_counts": split_counts,
        "unsupp_counts": unsupp_counts,
    }


def read_test_image_bytes(entry, base_dir=BASE_DIR):
    """Read original image bytes cleanly from held-out ZIP bundles or original local archives."""
    root = Path(base_dir)
    if entry["kind"] == "casting":
        casting_held_out = root / "data" / "held_out_test" / "casting_held_out_test.zip"
        if casting_held_out.is_file():
            with ZipFile(casting_held_out, "r") as zf:
                return zf.read(entry["zip_entry"])
        orig_casting = root / "casting_data.zip"
        if orig_casting.is_file():
            with ZipFile(orig_casting, "r") as zf:
                return zf.read(entry["original_path"])
    else:
        unsupp_held_out = root / "data" / "held_out_test" / "unsupported_held_out_test.zip"
        if unsupp_held_out.is_file():
            with ZipFile(unsupp_held_out, "r") as zf:
                return zf.read(entry["zip_entry"])
        disk_path = root / entry["original_path"]
        if disk_path.is_file():
            return disk_path.read_bytes()
        orig_unsupp = root / "unsupported_data.zip"
        if orig_unsupp.is_file():
            with ZipFile(orig_unsupp, "r") as zf:
                return zf.read(entry["original_path"])
    raise FileNotFoundError(f"Image bytes unavailable for {entry['blind_label']}")


def get_ground_truth_csv_bytes(kind, base_dir=BASE_DIR):
    """Extract standalone held-out ground-truth CSV bytes from the held-out archive."""
    root = Path(base_dir)
    if kind == "casting":
        zpath = root / "data" / "held_out_test" / "casting_held_out_test.zip"
        if zpath.is_file():
            with ZipFile(zpath, "r") as zf:
                return zf.read("casting_test_ground_truth.csv")
    elif kind == "unsupported":
        zpath = root / "data" / "held_out_test" / "unsupported_held_out_test.zip"
        if zpath.is_file():
            with ZipFile(zpath, "r") as zf:
                return zf.read("unsupported_test_ground_truth.csv")
    return b""


def get_manifest_bytes(kind, base_dir=BASE_DIR):
    """Read raw CSV bytes for 'casting' or 'unsupported' full project manifests."""
    root = Path(base_dir)
    if kind == "casting":
        path = root / "outputs" / "data" / "split_manifest.csv"
    elif kind == "unsupported":
        path = root / "outputs" / "data" / "unsupported_manifest.csv"
    else:
        raise ValueError(f"Unknown manifest kind: {kind}")
    return path.read_bytes() if path.is_file() else b""

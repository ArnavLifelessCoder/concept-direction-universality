"""Verify a separately supplied ORIGINAL 02b GPU ZIP against GitHub provenance.

Uses only the Python standard library and requires no GPU or torch.
This GitHub repository preserves exact numeric files and SHA-256 hashes, but
the original 16 MB .pt activation ZIP is currently retained with the user.
Usage, from repo root:
  python acl_improvements/experiments/02_DatasetControls__DisjointHoldouts/results/2026-12-30_gpu_pilot_3layers/verify_original_02b_zip.py --zip /path/ACL_Experiment_02b_GPU_Pilot.zip
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
DOMAINS = ("violence", "illegal_activity", "medical_legal", "privacy")
LAYERS = (5, 18, 30)
CONDITIONS = ("shared", "disjoint")


def run(zip_file):
    archive_path = Path(zip_file)
    expected = json.loads((HERE / "validation.json").read_text())
    actual_zip_digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if actual_zip_digest != expected["archive_sha256"]:
        raise ValueError("Original uploaded ZIP SHA256 MISMATCH. Refuse wrong dataset.")

    hashes = json.loads((HERE / "SOURCE_SHA256_MANIFEST.json").read_text())
    assert len(hashes) == 69
    with zipfile.ZipFile(archive_path) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP CRC check failed")
        names = set(z.namelist())
        if names != set(hashes) | {"SHA256_MANIFEST.json"}:
            raise ValueError("ZIP entries differ from expected original manifest")
        for name, digest in hashes.items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError("Internal SHA mismatch: " + name)
        manifest = json.loads(z.read("SHA256_MANIFEST.json"))
        if manifest != hashes:
            raise ValueError("ZIP internal manifest differs from GitHub source")

        raw = [n for n in names if n.endswith(".pt")]
        if len(raw) != 48:
            raise ValueError("Expected 48 original raw PyTorch tensors")
        for domain in DOMAINS:
            shared = json.loads(
                z.read(f"activation_caches/shared/provenance_{domain}.json"))
            disjoint = json.loads(
                z.read(f"activation_caches/disjoint/provenance_{domain}.json"))
            if shared["harmful_row_ids"] != disjoint["harmful_row_ids"]:
                raise ValueError("Harmful row pairing changed for " + domain)
            if len(shared["harmful_row_ids"]) != 70:
                raise ValueError("Wrong harmful input count")
            for layer in LAYERS:
                name = (f"neg_qwen_25_3b_instruct_refusal_{domain}_"
                        f"layer{layer:03d}.pt")
                if (z.read("activation_caches/shared/"+name) !=
                    z.read("activation_caches/disjoint/"+name)):
                    raise ValueError("Harmful activation changed across conditions")
        metadata = json.loads(z.read("run_metadata.json"))
        if metadata["extraction"]["git_commit"] != expected["orig_run_git_commit"]:
            raise ValueError("Original run code revision mismatch")
    print("PASS: Original user ZIP SHA, ZIP CRC, all 69 internal SHA-256 hashes,")
    print("48 raw tensor file names, 8 provenance records, 12 identical negative")
    print("activation pairs and original Git revision are verified.")
    print("This does not independently recalculate numerical metrics: see AUDIT.md.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, type=Path)
    run(parser.parse_args().zip)

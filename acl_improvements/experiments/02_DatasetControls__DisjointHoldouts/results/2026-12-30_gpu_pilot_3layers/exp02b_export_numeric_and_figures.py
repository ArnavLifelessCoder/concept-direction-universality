"""Export exact Experiment02b numerical source and regenerated paper-facing figures.

This script requires NO GPU and NO activation tensors. It expands three exact
zlib Git blobs from the original user-uploaded pilot, checks their expected
SHA-256, reproduces original machine-readable CSVs EXACTLY, regenerates
figures to SVG, PDF, 300-dpi PNG, and creates a *numerical-only* ZIP.

IMPORTANT: This does not reproduce full Experiment02b from raw activations:
the 48 original .pt tensors are not included in this Git archive. The source
ZIP is pinned by SHA-256 in validation.json and all its file SHA-256 hashes
are in SOURCE_SHA256_MANIFEST.json.
"""
import csv
import hashlib
import json
import os
import shutil
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = {
    "geometry_results.json": "a08484da575f2ce69a66305b71217707883a0c5f7c733e433bfa4615e485dd22",
    "run_metadata.json": "5b592fa7a0fb347c157459bb955b8e5ec5b1f75237be9b7ea41fa810a665c4db",
    "SOURCE_SHA256_MANIFEST.json": "e6d032759bf2a15841e9480b533584ffc0688fe0854d2ea3413635266f60d139",
    "geometry_summary.csv": "480a83d116f68a3bc6ef9bdaff2e9d373e00949f3dfb12866347c46d52a55d40",
    "paired_deltas_exploratory.csv": "fb09dcd6c98c1791f80a5eeb7f093827f9614d253ca656a341aee1787d315af7",
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check(path):
    if sha(HERE / path) != EXPECTED[path]:
        raise ValueError(f"Refusing to archive incorrectly reconstructed {path}")


def write_csv(filename, rows):
    p = HERE / filename
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    check(filename)


def main():
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name in ("geometry_results.json", "run_metadata.json",
                 "SOURCE_SHA256_MANIFEST.json"):
        original = HERE / (name + ".zlib")
        data = zlib.decompress(original.read_bytes())
        p = HERE / name
        if p.exists() and p.read_bytes() != data:
            raise ValueError(f"Refusing to replace modified: {name}")
        p.write_bytes(data)
        check(name)

    results = json.loads((HERE / "geometry_results.json").read_text())
    metadata = json.loads((HERE / "run_metadata.json").read_text())
    original_manifest = json.loads((HERE / "SOURCE_SHA256_MANIFEST.json").read_text())
    validation = json.loads((HERE / "validation.json").read_text())
    assert len(results) == 3 and [r["layer"] for r in results] == [5, 18, 30]
    assert metadata["extraction"]["git_commit"] == validation["orig_run_git_commit"]
    assert metadata["source"]["original_zip_sha256"] == validation["source_02a_zip_sha256"]
    assert len(original_manifest) == 69
    for n in ("geometry_results.json","run_metadata.json"):
        assert original_manifest[n] == EXPECTED[n]
    for source, key in (
        ("geometry_results.json","geometry_results.json"),
        ("geometry_summary.csv","geometry_summary.csv"),
        ("paired_deltas_exploratory.csv","paired_deltas_exploratory.csv"),
        ("run_metadata.json","run_metadata.json"),
        ("SHA256_MANIFEST.json","SOURCE_SHA256_MANIFEST.json"),
    ):
        assert validation["source_file_sha256"][source] == EXPECTED[key]

    summary = []
    delta = []
    for r in results:
        for cond in ("shared", "disjoint"):
            x = r["conditions"][cond]
            summary.append({
                "layer": r["layer"], "condition": cond, "n_per_domain": 70,
                "mean_lodo": x["mean_lodo"],
                "mean_pairwise": x["mean_pairwise"],
                "mean_self_inclusive": x["mean_self_inclusive"],
                "within_half_n35": x["matched_reliability"]["mean_within_split_half"],
                "cross_matched_n35": x["matched_reliability"]["mean_cross_matched_n35"],
            })
        for metric, item in r["paired_delta"].items():
            delta.append({"layer": r["layer"], "metric": metric, **item})
    write_csv("geometry_summary.csv", summary)
    write_csv("paired_deltas_exploratory.csv", delta)

    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    xs = [r["layer"] for r in results]

    def save(fig, name):
        for ext in ("png", "svg", "pdf"):
            fig.savefig(out / (name + "." + ext), dpi=300 if ext=="png" else 120,
                        bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    for cond, color in (("shared", "#1F5FA8"),("disjoint","#E07B00")):
        for metric, style in (("mean_lodo", "-o"),("mean_pairwise", "--s")):
            ax.plot(xs,[r["conditions"][cond][metric] for r in results],
                    style, color=color, linewidth=2,
                    label=cond+" "+metric.replace("mean_",""))
    ax.set(xlabel="Transformer layer", ylabel="Cosine similarity",
           title="Experiment 02b | refusal geometry: shared vs disjoint")
    ax.set_xticks(xs)
    ax.set_ylim(-1,1)
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "exp02b_geometry")

    fig, ax = plt.subplots(figsize=(8.8,4.9))
    ax.axhline(0,color="gray",linewidth=1)
    ax.bar([str(x) for x in xs],
           [r["paired_delta"]["mean_lodo"]["point_delta_shared_minus_disjoint"]
            for r in results],color="#1F5FA8")
    ax.set(xlabel="Transformer layer",ylabel="LODO(shared) - LODO(disjoint)",
           title="Experiment 02b | paired difference (descriptive only)")
    fig.tight_layout()
    save(fig, "exp02b_lodo_delta")

    fig, ax = plt.subplots(figsize=(8.8,4.9))
    for cond,color in (("shared","#1F5FA8"),("disjoint","#E07B00")):
        ax.plot(xs,
                [r["conditions"][cond]["matched_reliability"]["mean_within_split_half"]
                 for r in results],"-o",color=color,label=cond,linewidth=2)
    ax.set(xlabel="Transformer layer",ylabel="Within-domain split-half cosine",
           title="Experiment 02b | direction reliability (n=35)")
    ax.set_xticks(xs)
    ax.set_ylim(-1,1)
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "exp02b_reliability")

    # Numerical audit ZIP, NOT a replacement for 16MB original activation ZIP.
    archive = HERE / "Experiment02b_AUDITED_NUMERICAL_AND_FIGURES_ONLY.zip"
    files = ["geometry_results.json","run_metadata.json",
             "SOURCE_SHA256_MANIFEST.json","geometry_summary.csv",
             "paired_deltas_exploratory.csv","AUDIT.md","validation.json",
             "geometry_summary_independent.csv","paired_deltas_independent.csv"]
    paths = [HERE / n for n in files] + sorted(out.glob("*"))
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as z:
        for p in paths:
            z.write(p,p.relative_to(HERE))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(paths)
    (HERE / "NUMERICAL_ARCHIVE_SHA256.txt").write_text(
        sha(archive)+"  "+archive.name+"\n",encoding="utf-8")
    print("Exact original JSON and original CSV SHA-256: PASS")
    print("Raw tensor .pt files were NOT included in this generated archive.")
    print("Saved 9 figures (3 PNG / 3 SVG / 3 PDF)")
    print("Numerical-only ZIP:", archive, "SHA256", sha(archive))


if __name__=="__main__":
    main()

"""Fetch the public inputs of the elpasolite, Matbench and element-vector analyses.

    python3 scripts/download_experiment_inputs.py

Elpasolites: the group III-VI set of Faber et al., Phys. Rev. Lett. 117, 135502 (2016), archive
ABC2D6-16 on qmml.org. The archive stores the set as a Python 2 pickle; it is read with an
unpickler that accepts only the three numpy classes the file uses, and written out as
data/raw/elpasolite/elpasolite_III_VI.csv (formation energy per atom = total energy / atoms).

Matbench: the per-composition predictions of every published submission, from
materialsproject/matbench at a fixed commit, written to data/raw/matbench/<submission>.json.gz.

Element vectors: the representation files of ElementEmbeddings 0.8.0 (Onwuli et al. 2023,
doi:10.1039/D3DD00121K), taken from its PyPI wheel into data/raw/element_embeddings/.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

ELPASOLITE = {"url": "https://qmml.org/Datasets/abc2d6-16.zip", "size": 10_339_164,
              "sha256": "c8b5fc8b9afefbed520c25726126641bc5d7caffe43b748132b0cf1bd5ee5090", "member": "ElpasoliteIIItoVI.pkl"}
MATBENCH_COMMIT = "35f88110a51adf817a53515780d99fc34f614bf8"
MATBENCH_API = f"https://api.github.com/repos/materialsproject/matbench/contents/benchmarks?ref={MATBENCH_COMMIT}"
MATBENCH_RAW = f"https://raw.githubusercontent.com/materialsproject/matbench/{MATBENCH_COMMIT}/benchmarks"
WHEEL = {"url": "https://files.pythonhosted.org/packages/16/1e/1cbddfe353b3eb44561faddcdbd6024752c928486207e28dc81e2b1ca447/elementembeddings-0.8.0-py3-none-any.whl", "sha256": "7c35940337b1eec6ad0f6ebd83c7adb4b912863aa96eebff102d4536324f0170"}
EMBEDDINGS = ("chgnet.csv", "mace_mp0.csv", "orb_v2.csv", "sevennet.csv", "mat2vec.csv",
              "skipatom_20201009_induced.csv", "megnet16.json", "magpie.csv", "random_200_new.csv")
# (period, group) of the twelve elements of the group III-VI elpasolite set
ELEMENTS = {(2, 4): "C", (2, 5): "N", (2, 6): "O", (3, 3): "Al", (3, 4): "Si", (3, 5): "P", (3, 6): "S",
            (4, 3): "Ga", (4, 4): "Ge", (4, 5): "As", (5, 4): "Sn", (5, 5): "Sb"}


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "descriptor-ladder-download"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def checked(url: str, sha256: str) -> bytes:
    data = get(url)
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise RuntimeError(f"{url}: sha256 {got}, expected {sha256}")
    return data


class NumpyOnly(pickle.Unpickler):
    """Unpickler for the elpasolite file: numpy arrays and dtypes, nothing else."""

    def find_class(self, module, name):
        if (module, name) in {("numpy", "ndarray"), ("numpy", "dtype")}:
            return getattr(np, name)
        if (module, name) == ("numpy.core.multiarray", "_reconstruct"):
            from numpy._core import multiarray
            return multiarray._reconstruct
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def elpasolites() -> None:
    out = ROOT / "data/raw/elpasolite/elpasolite_III_VI.csv"
    if out.exists():
        print(f"ok      {out.relative_to(ROOT)}")
        return
    print(f"fetch   {ELPASOLITE['url']}")
    data = checked(ELPASOLITE["url"], ELPASOLITE["sha256"])
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        member = next(n for n in z.namelist() if n.endswith(ELPASOLITE["member"]))
        d = NumpyOnly(io.BytesIO(z.read(member)), encoding="latin1").load()
    sites = np.asarray(d["X"])
    energy = np.asarray(d["T"], float) / np.asarray(d["N"], float)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        fh.write("x1,x2,x3,x4,formation_energy_per_atom\n")
        for row, e in zip(sites, energy):
            fh.write(",".join(ELEMENTS[tuple(int(v) for v in s)] for s in row) + f",{float(e)!r}\n")
    print(f"        {len(energy):,} compositions -> {out.relative_to(ROOT)}")


def matbench() -> None:
    folder = ROOT / "data/raw/matbench"
    folder.mkdir(parents=True, exist_ok=True)
    names = [e["name"] for e in json.loads(get(MATBENCH_API)) if e["type"] == "dir"]
    for name in names:
        dst = folder / (name.removeprefix("matbench_v0.1_") + ".json.gz")
        if dst.exists():
            continue
        print(f"fetch   matbench {name}")
        dst.write_bytes(get(f"{MATBENCH_RAW}/{name}/results.json.gz"))
    print(f"ok      {len(names)} Matbench submissions in {folder.relative_to(ROOT)}")


def embeddings() -> None:
    folder = ROOT / "data/raw/element_embeddings"
    if all((folder / n).exists() for n in EMBEDDINGS):
        print(f"ok      {folder.relative_to(ROOT)}")
        return
    print(f"fetch   {WHEEL['url']}")
    data = checked(WHEEL["url"], WHEEL["sha256"])
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in EMBEDDINGS:
            (folder / n).write_bytes(z.read(f"elementembeddings/data/element_representations/{n}"))
        (folder / "LICENSE.md").write_bytes(z.read("elementembeddings-0.8.0.dist-info/licenses/LICENSE.md"))
    print(f"        {len(EMBEDDINGS)} vector sets -> {folder.relative_to(ROOT)}")


def main() -> int:
    elpasolites()
    matbench()
    embeddings()
    return 0


if __name__ == "__main__":
    sys.exit(main())

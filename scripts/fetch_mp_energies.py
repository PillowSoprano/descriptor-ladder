"""Fetch formation energies for the Materials Project perovskite entries used in the manuscript.

Needs network access and a Materials Project API key:

    pip install mp-api
    export MP_API_KEY=your_key
    python scripts/fetch_mp_energies.py

Reads reports/mp_perovskite_compositions.csv and writes
data/raw/mp_perovskites/mp_formation_energies.csv: one row per material id with the formation
energy per atom, energy above hull, volume, number of sites and the database version. The release
ships this file; rerunning against a later database version can change the values.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
from mp_api.client import MPRester

FIELDS = ["material_id", "formula_pretty", "formation_energy_per_atom", "energy_above_hull",
          "volume", "nsites", "theoretical", "is_stable"]


def search(mpr, ids):
    try:
        return mpr.materials.summary.search(material_ids=ids, fields=FIELDS)
    except AttributeError:  # older mp-api
        return mpr.summary.search(material_ids=ids, fields=FIELDS)


def main():
    root = Path(__file__).resolve().parents[1]
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "reports/mp_perovskite_compositions.csv"
    ids = pd.read_csv(src).material_id.drop_duplicates().tolist()
    rows = []
    with MPRester(os.environ["MP_API_KEY"]) as mpr:
        try:
            version = mpr.get_database_version()
        except Exception:
            version = "unknown"
        for i in range(0, len(ids), 200):
            for d in search(mpr, ids[i:i + 200]):
                rec = {f: getattr(d, f, None) for f in FIELDS}
                rec["material_id"] = str(rec["material_id"])
                rows.append(rec)
            print(f"{min(i + 200, len(ids))}/{len(ids)}")
    out = pd.DataFrame(rows)
    out["database_version"] = version
    dst = root / "data/raw/mp_perovskites/mp_formation_energies.csv"
    out.to_csv(dst, index=False)
    print(f"{len(out)} of {len(ids)} entries written to {dst} (database {version})")


if __name__ == "__main__":
    main()

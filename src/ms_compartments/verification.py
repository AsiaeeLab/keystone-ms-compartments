"""Verify independently estimated primary rows and the joint BH adjustment."""
import os
import sys
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

STAGES = ["step02_bcell_contrasts.tsv", "step03_csf_niche_contrasts.tsv", "step04_tcr_contrasts.tsv"]
FIELDS = ("n", "effect", "low", "high", "p")
COMPONENTS = tuple(f"{s}_{c}" for c in ("ucsf", "munster") for s in ("effect", "low", "high"))


def pooled_bh(ledger, p=None):
    """Pool finite donor and allele tests, excluding library-level diagnostics."""
    values = ledger.p.copy() if p is None else p.copy()
    mask = values.notna() & ledger.inference_unit.str.lower().ne("libraries")
    if not np.array_equal(mask, ledger.pool_eligible):
        raise ValueError("BH eligibility disagrees with the ledger")
    if ((values[mask] < 0) | (values[mask] > 1)).any():
        raise ValueError("P-values must be in [0, 1]")
    q = pd.Series(np.nan, index=ledger.index)
    q.loc[mask] = false_discovery_control(values.loc[mask].to_numpy())
    return q


def check_primary(ledger, computed):
    observed = computed.set_index("test_id", verify_integrity=True)
    primary = ledger[ledger.primary].set_index("test_id", verify_integrity=True)
    assert len(primary) == 25
    # Fingerprint of the sorted ID/label pairs displayed by the frozen Phase 3 report.
    selected = json.dumps(sorted(zip(primary.index, primary.primary_label)), ensure_ascii=False)
    assert hashlib.sha256(selected.encode()).hexdigest() == "7aff336b93b8e4e841127d29dbe173c9efe4ffa23c597a03afb7bf9755c34a41"
    receipt = []
    for test_id, ref in primary.iterrows():
        if test_id not in observed.index:
            raise AssertionError(f"Missing independent test: {test_id}")
        actual = observed.loc[test_id]
        fields = FIELDS + (COMPONENTS if ref.row_type == "replication" else ())
        result = {}
        for col in fields:
            value = actual[col]
            np.testing.assert_allclose(value, ref[col], rtol=0, atol=1e-4, equal_nan=True,
                                       err_msg=f"{test_id}: {col}")
            if pd.notna(value):
                result[col] = float(value)
        receipt.append(dict(test_id=test_id, label=ref.primary_label, values=result))
    return receipt


def input_fingerprints(data_dir, derived_dir):
    data = Path(data_dir)
    paths = [*sorted(data.glob("*.tsv")), data / "data_manifest_sha256.json",
             *(Path(derived_dir) / name for name in ["step01_qc_summary.tsv", *STAGES])]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def load_current_receipt(data_dir, derived_dir):
    path = Path(derived_dir) / "step05_verification_receipt.json"
    receipt = json.loads(path.read_text())
    if not receipt["passed"] or receipt["input_sha256"] != input_fingerprints(data_dir, derived_dir):
        raise ValueError("Verification receipt does not match the current data and stage outputs")
    return receipt


def verify(data_dir, derived_dir, hla_rows):
    derived_dir = Path(derived_dir)
    dest = derived_dir / "step05_verification_receipt.json"
    dest.unlink(missing_ok=True)
    ledger = pd.read_table(Path(data_dir) / "reference_headline_ledger.tsv", low_memory=False,
                           float_precision="round_trip")
    assert ledger.test_id.is_unique and len(ledger) == 853
    qc = pd.read_table(derived_dir / "step01_qc_summary.tsv")
    manifest = json.loads((Path(data_dir) / "data_manifest_sha256.json").read_text())["tables"]
    audit = qc.set_index("table", verify_integrity=True)
    assert len(audit) == 7 and set(audit.index) == set(manifest)
    for name, entry in manifest.items():
        table = Path(data_dir) / name
        token = hashlib.sha256(table.read_bytes()).hexdigest()
        assert token == entry["sha256"] == audit.at[name, "sha256"], f"Stale QC input: {name}"
        measurements = pd.read_table(table, low_memory=False)
        np.testing.assert_array_equal([audit.at[name, "rows"], audit.at[name, "columns"]], measurements.shape)
        assert audit.at[name, "missing_cells"] == measurements.isna().sum().sum()
        assert audit.at[name, "duplicate_rows"] == measurements.duplicated().sum()
        bound = r"^\s*[<>≤≥]=?\s*[+−-]?(?:\d|\.\d)"
        censored = sum(col.astype("string").str.match(bound, na=False).sum()
                       for _, col in measurements.select_dtypes("object").items())
        assert audit.at[name, "censored_cells"] == censored
    inputs = [pd.read_table(derived_dir / name, float_precision="round_trip") for name in STAGES]
    # Independently rebuild stage outputs so the join cannot hide a changed unit,
    # eligibility floor, case/control split or off-ledger sensitivity estimate.
    from . import csf, king, tcr, tcr_extended
    rerun = [king.compute(data_dir), csf.compute(data_dir),
             pd.concat([tcr.compute(data_dir), tcr_extended.compute(data_dir)], ignore_index=True)]
    for saved, frame in zip(inputs, rerun):
        # Use the same TSV serialization of empty fields and booleans as the notebooks.
        rebuilt = pd.read_table(io.StringIO(frame.to_csv(sep="\t", index=False)),
                                float_precision="round_trip", low_memory=False)
        pd.testing.assert_frame_equal(saved.set_index("test_id").sort_index(),
                                      rebuilt.set_index("test_id").sort_index(),
                                      check_dtype=False, check_like=True, rtol=1e-10, atol=0)
    actual = pd.concat([*inputs, hla_rows], ignore_index=True)
    primary = check_primary(ledger, actual)
    # Match by stable IDs before replacing any historical p-value in the joint family.
    computed = actual.set_index("test_id", verify_integrity=True)
    reference = ledger.set_index("test_id", verify_integrity=True)
    aligned = computed.loc[reference.index]
    for field in FIELDS:
        np.testing.assert_allclose(aligned[field], reference[field], rtol=0, atol=1e-4,
                                   equal_nan=True, err_msg=f"Ledger-wide mismatch in {field}")
    # Tiny p-values remain distinguishable from zero under a relative-only comparison.
    np.testing.assert_allclose(aligned.p, reference.p, rtol=1e-8, atol=0, equal_nan=True)
    np.testing.assert_array_equal(aligned.n, reference.n)
    adjusted = reference.adjusted_effect.notna()
    for field in ["adjusted_effect", "adjusted_low", "adjusted_high", "adjusted_p"]:
        np.testing.assert_allclose(aligned.loc[adjusted, field], reference.loc[adjusted, field],
                                   rtol=0, atol=1e-4, err_msg=f"Niche mismatch in {field}")
    np.testing.assert_allclose(aligned.loc[adjusted, "adjusted_p"], reference.loc[adjusted, "adjusted_p"],
                               rtol=1e-8, atol=0)
    q = pooled_bh(ledger, pd.Series(aligned.p.to_numpy(), index=ledger.index))
    np.testing.assert_allclose(q, ledger.q_cross_stage, rtol=0, atol=1e-4, equal_nan=True)
    np.testing.assert_allclose(q, ledger.q_cross_stage, rtol=1e-8, atol=0, equal_nan=True)
    np.testing.assert_allclose(pooled_bh(ledger), ledger.q_cross_stage, rtol=0, atol=1e-12, equal_nan=True)
    assert q.notna().sum() == 833 and (q < .05).sum() == 136
    for row in primary:
        matches = ledger.test_id.eq(row["test_id"])
        row["values"]["q_cross_stage"] = q[matches].item()
        historical_q = ledger.loc[matches, "q_original"].item()
        row["original_family_q"] = float(historical_q) if pd.notna(historical_q) else None
    receipt = dict(passed=True, atol=0.0001, rtol=0, primary_count=len(primary), ledger_rows=len(ledger),
                   recomputed_rows=len(aligned), niche_adjusted_rows=int(adjusted.sum()), eligible_tests=int(q.count()), pooled_hits=int((q < .05).sum()), checks=primary)
    # These printed numbers correspond to different or untraceable intervals in Table 2.
    # Preserve the independently reconstructed rows even though they lie outside its 25 highlights.
    discrepancies = []
    for lineage, printed in [("CD8", [.557, .763]), ("CD4", [.253, .394])]:
        row = actual[(actual.design == "GEO_independent_QC_all22") & (actual.lineage == lineage)
                     & (actual.feature == "Border_minus_Vascular") & (actual.population == "within_all_donors")]
        assert len(row) == 1 and row.n.item() == 10
        discrepancies.append(dict(location="Results and Table 2a" if lineage == "CD8" else "Results",
                                  test_id=row.test_id.item(), printed_ci=printed,
                                  recomputed_ci=[row.low.item(), row.high.item()]))
    for outcome, printed in [("Gini", [.0080, .0566]), ("cell_fraction_ge2", [1.56, 9.33])]:
        key = "CSF|GEX_linked|CD4|" + outcome + "|MS_minus_control"
        row = computed.loc[key]
        assert row.n == 15 and row.low < 0 < row.high
        discrepancies.append(dict(location="Table 2b, 11 cases versus 4 controls",
                                  test_id=key, printed_ci=printed, recomputed_effect=row.effect,
                                  recomputed_ci=[row.low, row.high]))
    receipt["manuscript_discrepancies"] = discrepancies
    receipt["table2a_case_only_q"] = {"printed": .00560, "corresponding_pooled_test": None}
    receipt["input_sha256"] = input_fingerprints(data_dir, derived_dir)
    serialized = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=derived_dir, delete=False) as output:
        output.write(serialized)
        os.fchmod(output.fileno(), 0o644)
    Path(output.name).replace(dest)
    return receipt


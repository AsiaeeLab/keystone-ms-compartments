"""Inference from reciprocal split counts and published two-field HLA calls."""
import os
import sys
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb, lcm
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ARMS = {"three": ("Any_EBV", "Flu"), "lysate_flu": ("EBV", "Flu"),
        "lcl_flu": ("LCL", "Flu"), "lcl_lysate": ("LCL", "EBV")}
SIDES = {"heldout": ("CSF", "PB_eval"), "bias": ("PB_eval", "PB_call"),
         "reuse": ("CSF", "PB_full")}


def load(data_dir):
    return pd.read_table(Path(data_dir) / "tcr_crossfit_and_public_hla.tsv",
                         dtype={"numerator_by_orientation": str, "denominator_by_orientation": str})


def mean_percent(row):
    """The average of local fractions gives the two orientations equal weight."""
    hits = list(map(int, row.numerator_by_orientation.split("|")))
    sizes = list(map(int, row.denominator_by_orientation.split("|")))
    expected = 2 * int(row.n_splits) if row.scheme == "split" else 1
    if len(hits) != len(sizes) or len(hits) != expected or expected != row.orientations:
        raise ValueError("Incomplete split pair")
    grouped = Counter()
    for hit, size in zip(hits, sizes):
        if not 0 <= hit <= size or size <= 0:
            raise ValueError("Invalid local top-tail count")
        grouped[size] += hit
    return 100 * sum(Fraction(hit, size) for size, hit in grouped.items()) / expected


def donor_contrasts(raw):
    levels = raw.loc[raw.row_type.eq("donor_level")].copy()
    levels["percent"] = [mean_percent(row) for row in levels.itertuples()]
    result = []
    for (donor, group, panel, rule, scheme), part in levels.groupby(
            ["donor", "stratum", "panel", "call_rule", "scheme"]):
        wide = part.pivot(index="stimulus", columns="compartment", values="percent")
        arm1, arm2 = ARMS[panel]
        for comparison, (left, right) in SIDES.items():
            if right not in wide:
                continue
            a = wide.at[arm1, left] - wide.at[arm2, left]
            b = wide.at[arm1, right] - wide.at[arm2, right]
            result.append(dict(donor=donor, stratum=group, panel=panel, rule=rule,
                               comparison=comparison, left_pp=a, right_pp=b, value=a-b))
    return pd.DataFrame(result)


def exact_contrast(ms, other=None):
    """Inclusive exact tails. Use integer arithmetic even for ties under relabeling."""
    paired = other is None
    groups = [list(ms)] if paired else [list(ms), list(other)]
    values = sum(groups, [])
    scale = lcm(*(x.denominator for x in values))
    ints = [int(v * scale) for v in values]
    m = len(ms)
    if paired:
        totals = [0]
        for v in ints:
            totals = [s + v for s in totals] + [s - v for s in totals]
        tail = sum(abs(s) >= abs(sum(ints)) for s in totals)
        n_perm = len(totals)
        effect = sum(ms) / m
    else:
        n, total = len(ints), sum(ints)
        bound = abs(n * sum(ints[:m]) - m * total)
        tail = sum(abs(n * sum(perm) - m * total) >= bound for perm in combinations(ints, m))
        n_perm = comb(n, m)
        effect = sum(ms) / m - sum(other) / len(other)
    variances = [np.var(list(map(float, g)), ddof=1) / len(g) for g in groups]
    se2 = sum(variances)
    df = se2**2 / sum(v**2 / (len(g)-1) for g, v in zip(groups, variances)) if se2 else np.nan
    margin = t.ppf(.975, df) * np.sqrt(se2)
    return dict(n=len(values), effect=float(effect), low=float(effect)-margin,
                high=float(effect)+margin, p=tail/n_perm, tail=tail, permutations=n_perm)


def hla_screen(raw):
    cells = raw.loc[raw.row_type.eq("published_cell")].copy()
    calls = raw.loc[raw.row_type.eq("genotype")]
    alleles = {donor: set("|".join(g.distinct_two_field_alleles.dropna()).split("|"))
               for donor, g in calls.groupby("donor")}
    if cells.published_cell_barcode.duplicated().any():
        raise ValueError("Repeated published cell")
    cells["compatible"] = [bool(set(r.documented_HLA_restrictions.split("|")) & alleles[r.donor])
                           for r in cells.itertuples()]
    counts = raw.loc[raw.row_type.eq("cd8_counts")]
    return cells, counts.groupby("compartment").cells.sum()


def compute(data_dir):
    raw = load(data_dir)
    differences = donor_contrasts(raw)
    rows = []
    for (panel, rule, comparison), d in differences.groupby(["panel", "rule", "comparison"]):
        stimulus = "_minus_".join(ARMS[panel])
        ms = list(d.loc[d.stratum.eq("MS"), "value"])
        ond = list(d.loc[d.stratum.eq("OND"), "value"])
        for group, first, second in [("MS", ms, None), ("OND", ond, None), ("MS_minus_OND", ms, ond)]:
            key = f"R4.UT.{panel}.available.{comparison}.top1pct_clone_fraction.{stimulus}.{group}"
            if rule == "threshold":
                key += ".threshold_only"
            rows.append(dict(test_id=key, panel=panel, rule=rule, comparison=comparison, group=group,
                             **exact_contrast(first, second)))
    cells, totals = hla_screen(raw)
    for compartment, size in totals.items():
        rows.append(dict(test_id=f"R4.UCSF.screen.{compartment}", n=int(size),
                         effect=int(cells.compartment.eq(compartment).sum())))
    rows.append(dict(test_id="R4.UCSF.screen.compatible", n=len(cells), effect=int(cells.compatible.sum())))
    rows.append(dict(test_id="R4.UCSF.screen.donors", n=raw.loc[raw.row_type.eq("genotype"), "donor"].nunique(),
                     effect=cells.donor.nunique()))
    rows.append(dict(test_id="R4.UCSF.screen.all", n=int(totals.sum()), effect=len(cells)))
    return pd.DataFrame(rows)


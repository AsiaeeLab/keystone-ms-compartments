"""Additional TCR contrasts from integer read-split counts and UCSF reference coverage.

In the bundled TCR table, each 'metric_level' record specifies one donor, arm, rule,
metric, and compartment. The 'num_vector' and 'den_vector' keys point to two
'orientation_vector' rows. Each 'vector_id' identifies a pipe-delimited integer
'counts_by_orientation' series in the same 128 reciprocal orientations (A/B, B/A
for each of 64 splits). Identical series are stored once. For all-clone and
0.1%-tail fractions the denominator counts eligible clone keys. For total read
share it counts all retained reads. For mean called-key frequency it counts
retained reads times the total number of called keys, including local absences.

Each 'reference_beta_group' is a disjoint set of compiled Tier 1 beta sequences.
'distinct_beta' counts the sequences in that set. Binary 'external', 'exact_v',
and 'ebv_exact_v' fields indicate passage of study exclusion, availability of an
exact V-gene call among external records, and EBV annotation among those calls.
"""
import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from collections import defaultdict
from fractions import Fraction

import pandas as pd

from . import tcr


TOP = "top1pct_clone_fraction"
METRICS = (TOP, "all_clone_fraction", "ge0p1pct_clone_fraction",
           "total_read_share", "mean_called_key_frequency")


def measured_levels(raw):
    """Resolve the per-orientation counts retained once for identical integer vectors."""
    vectors = raw[raw.row_type.eq("orientation_vector")].set_index("vector_id", verify_integrity=True)
    extra = raw[raw.row_type.eq("metric_level")].copy()
    for column, key in [("numerator_by_orientation", "num_vector"), ("denominator_by_orientation", "den_vector")]:
        extra[column] = extra[key].map(vectors.counts_by_orientation)
        if extra[column].isna().any():
            raise ValueError("A read-count vector is missing")
    levels = pd.concat([raw[raw.row_type.eq("donor_level")].assign(metric=TOP), extra], ignore_index=True)
    key = ["call_rule", "panel", "metric", "stimulus", "scheme", "compartment", "donor"]
    if levels.duplicated(key).any():
        raise ValueError("Duplicate donor/arm level")
    levels["percent"] = [tcr.mean_percent(row) for row in levels.itertuples()]
    return levels.set_index(key).percent.to_dict()


def group_effects(raw):
    """Construct single-arm, between-arm, and within-donor panel-change contrasts."""
    levels = measured_levels(raw)
    group = defaultdict(lambda: defaultdict(dict))
    for (rule, panel, metric, arm, scheme, side, donor), value in levels.items():
        for comparison, (left, right) in tcr.SIDES.items():
            required_scheme = "full" if comparison == "reuse" else "split"
            if scheme == required_scheme and side == left:
                key = (rule, panel, metric, arm, scheme, right, donor)
                if key in levels:
                    group[rule, panel, metric, comparison][arm][donor] = value - levels[key]
    for (_, panel, _, _), arms in group.items():
        a, b = tcr.ARMS[panel]
        if arms[a].keys() != arms[b].keys():
            raise ValueError("Different donors in paired stimulus arms")
        arms[a+"_minus_"+b] = {d: v-arms[b][d] for d, v in arms[a].items()}
    for rule in ("competitive", "threshold"):
        for comparison in tcr.SIDES:
            original = group[rule, "three", TOP, comparison]
            reduced = group[rule, "lysate_flu", TOP, comparison]
            out = group[rule, "panel_change", TOP, comparison]
            for full_arm, paired_arm in [("Any_EBV", "EBV"), ("Flu", "Flu"), ("Any_EBV_minus_Flu", "EBV_minus_Flu")]:
                out[full_arm] = {d: v-reduced[paired_arm][d] for d, v in original[full_arm].items()}
    return group


def donor_tests(raw):
    effects = group_effects(raw)
    donors = raw[raw.row_type.eq("eligibility")]
    strata = donors[["donor", "stratum"]].drop_duplicates().set_index("donor", verify_integrity=True).stratum
    complete = set(donors.loc[donors.panel.eq("three") & donors.eligible.eq(1), "donor"])
    rows = []
    for rule in ("competitive", "threshold"):
        seen = set()
        for panel in (*tcr.ARMS, "panel_change"):
            for comparison in ("reuse", "heldout", "bias"):
                metrics = METRICS if comparison == "heldout" and panel != "panel_change" else [TOP]
                for metric in metrics:
                    for stimulus, values in effects[rule, panel, metric, comparison].items():
                        if rule == "threshold" and panel == "panel_change" and stimulus == "Flu":
                            continue  # Its calls are invariant to the other panel arms.
                        populations = {"available": set(values)}
                        if panel == "lysate_flu" and complete != set(values):
                            populations["complete_subset"] = complete
                        for population, included in populations.items():
                            for group in ("MS", "OND", "MS_minus_OND"):
                                ids = sorted(d for d in included if group == "MS_minus_OND" or strata[d] == group)
                                if population == "complete_subset" and set(ids) == {d for d in values if strata[d] == group}:
                                    continue
                                key = f"R4.UT.{panel}.{population}.{comparison}.{metric}.{stimulus}.{group}"
                                if rule == "threshold":
                                    # The independent threshold for a single arm can yield an identical donor test
                                    # across panels. Count it once, in the prespecified panel order.
                                    panel_tag = panel if panel == "panel_change" else ""
                                    target = "Any_EBV" if panel_tag and stimulus == "Any_EBV_minus_Flu" else stimulus
                                    signature = (panel_tag, tuple(ids), group, target, metric, comparison)
                                    if signature in seen:
                                        continue
                                    seen.add(signature)
                                    key += ".threshold_only"
                                existing = (population == "available" and panel in tcr.ARMS and metric == TOP
                                            and stimulus == "_minus_".join(tcr.ARMS[panel]))
                                if existing:
                                    continue  # Already computed by tcr.compute.
                                if group == "MS_minus_OND":
                                    ms = [values[d] for d in ids if strata[d] == "MS"]
                                    ond = [values[d] for d in ids if strata[d] == "OND"]
                                    result = tcr.exact_contrast(ms, ond)
                                else:
                                    result = tcr.exact_contrast([values[d] for d in ids])
                                rows.append(dict(test_id=key, **result))
    return rows


def reference_screen(raw):
    bins = raw[raw.row_type.eq("reference_beta_group")]
    count = int(bins.distinct_beta.sum())
    rows = [dict(test_id="R4.UCSF.reference.compiled", n=count, effect=count)]
    for name, column in [("external","external"), ("exact_v","exact_v"), ("exact_v_ebv","ebv_exact_v")]:
        selected = int(bins.loc[bins[column].eq(1), "distinct_beta"].sum())
        rows.append(dict(test_id="R4.UCSF.reference."+name, n=count, effect=selected))
        count = selected

    cells = raw[raw.row_type.eq("cd8_counts")].copy()
    cells["latent"] = cells.cells.where(cells.category.eq("EBV_latent"), 0)
    counts = cells.groupby(["donor", "diagnosis", "compartment"])[["cells","latent"]].sum().unstack()
    ms, controls = [], []
    for (_, diagnosis), row in counts.iterrows():
        csf = Fraction(int(row["latent","CSF"]), int(row["cells","CSF"]))
        blood = Fraction(int(row["latent","PB"]), int(row["cells","PB"]))
        sample = ms if diagnosis in ("RRMS", "CIS") else controls
        sample.append(100 * (csf - blood))
    rows.append(dict(test_id="R4.UCSF.latent_CD8.diagnosis_interaction", **tcr.exact_contrast(ms, controls)))
    return rows


def compute(data_dir):
    raw = tcr.load(data_dir)
    return pd.DataFrame(donor_tests(raw) + reference_screen(raw))

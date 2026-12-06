"""Donor-level paired T-cell and cohort-stratified CSF contrasts."""
import os
import sys
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import hashlib
from bisect import bisect_left, bisect_right
from fractions import Fraction
from itertools import combinations
from math import lcm
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
import statsmodels.api as sm

BORDER = "GZMK GZMH GZMA CXCR6 CXCR3 ITGA4 CD27 PDCD1 TIGIT LAG3 TOX EOMES IFNG CCL4 CCL5 HLA-DRA CD74 NKG7".split()
VASCULAR = "GZMB PRF1 GNLY FGFBP2 CX3CR1 S1PR1 S1PR5 KLF2 SELL CCR7".split()
HELPER = "ICOS PDCD1 CXCL13 TIGIT MAF SH2D1A IL21 CD40LG CTLA4 TOX".split()
MHC_II = "CIITA HLA-DRA HLA-DRB1 HLA-DQA1 HLA-DQB1 HLA-DPA1 HLA-DPB1 CD74".split()
SUBTYPES = {"cdc": ["CLEC9A", "CD1C"], "border_macrophage": ["TREM2", "APOE", "C1QA"],
            "monocyte": ["FCN1", "S100A8"]}
DONOR = ["cohort", "donor", "group"]
BORDER_SCORE = "Border_minus_Vascular"


def read_inputs(data_dir):
    root = Path(data_dir)
    return tuple(pd.read_table(root / f"csf_blood_{name}_donors.tsv", float_precision="round_trip")
                 for name in ["tcell", "niche"])


def _interval(effect, components):
    if any(df < 1 for var, df in components):
        return np.nan, np.nan
    variance = sum(var for var, df in components)
    if variance == 0:
        return np.nan, np.nan
    degrees = variance**2 / sum(var**2 / df for var, df in components)
    width = t.ppf(.975, degrees) * np.sqrt(variance)
    return effect - width, effect + width


def paired_sign_flip(values):
    """Mean paired difference, paired t interval and exhaustive sign-flip P."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 0 or not np.isfinite(v).all():
        raise ValueError("A paired test requires finite donor differences")
    if n == 1:
        return dict(n=n, effect=v[0], low=np.nan, high=np.nan, p=np.nan)
    null = np.array([0.])
    for value in v:
        null = np.concatenate((null + value, null - value))
    observed = abs(v.sum())
    eps = 64 * np.finfo(float).eps * max(np.abs(null).max(), 1e-300)
    effect = v.mean()
    low, high = _interval(effect, [(v.var(ddof=1) / n, n - 1)])
    return dict(n=n, effect=effect, low=low, high=high, p=(np.abs(null) >= observed - eps).mean())


def _integer_contrasts(cases, controls):
    # A common rational scale retains exact ties, including large sets of zero shares.
    n1, n0 = len(cases), len(controls)
    fractions = [Fraction(str(value)) for value in np.r_[cases, controls]]
    scale = lcm(*(v.denominator for v in fractions))
    values = [v.numerator * (scale // v.denominator) for v in fractions]
    total = sum(values)
    numerator = lambda case_sum: (n1 + n0) * case_sum - n1 * total
    # Enumerating the smaller arm reduces work and produces the same null.
    if n1 <= n0:
        null = [numerator(sum(group)) for group in combinations(values, n1)]
    else:
        null = [numerator(total - sum(group)) for group in combinations(values, n0)]
    return numerator(sum(values[:n1])), null, scale


def stratified_permutation(donors):
    """MS minus control with labels permuted within one or two independent cohorts.

    A stratum weight is n_case*n_control/(n_case+n_control). The confidence
    interval uses group-specific variance components and Satterthwaite degrees
    of freedom. A sorted integer null for the second stratum gives an exact
    two-sided P without materializing every cross-cohort allocation.
    """
    if donors.duplicated(["cohort", "donor"]).any() or not np.isfinite(donors.value).all():
        raise ValueError("Each donor must contribute one finite measurement")
    if set(donors.group) != {"MS", "Control"} or donors.cohort.nunique() not in [1, 2]:
        raise ValueError("Supply one or two cohorts with MS and control arms")
    pieces = []
    weights = []
    for cohort, frame in donors.groupby("cohort"):
        cases, controls = [frame.loc[frame.group.eq(g), "value"].to_numpy() for g in ["MS", "Control"]]
        n1, n0 = len(cases), len(controls)
        if min(n1, n0) < 2:
            raise ValueError(f"Two donors per arm are required in {cohort}")
        obs, null, scale = _integer_contrasts(cases, controls)
        w = Fraction(n1 * n0, n1 + n0)
        # Multiplying the stratum effect by w cancels n1*n0 in its denominator.
        denom = (n1 + n0) * scale
        components = [(cases.var(ddof=1) / n1, n1 - 1), (controls.var(ddof=1) / n0, n0 - 1)]
        pieces.append((obs, null, denom, components))
        weights.append(w)
    scale = lcm(*(denom for _, _, denom, _ in pieces))
    nulls = [[value * (scale // den) for value in null] for _, null, den, _ in pieces]
    observed = sum(obs * (scale // den) for obs, _, den, _ in pieces)
    bound = abs(observed)
    reference = sorted(nulls[-1]) if len(nulls) == 2 else [0]
    count = len(nulls[0]) * len(reference)
    hits = count if bound == 0 else sum(
        bisect_right(reference, -bound - v) + len(reference) - bisect_left(reference, bound - v)
        for v in nulls[0])
    sw = sum(weights)
    effect = float(Fraction(observed, scale) / sw)
    variances = [(float(w / sw)**2 * var, df)
                 for w, (_, _, _, parts) in zip(weights, pieces) for var, df in parts]
    low, high = _interval(effect, variances)
    return dict(n=len(donors), n_ms=int(donors.group.eq("MS").sum()),
                n_control=int(donors.group.eq("Control").sum()), effect=effect, low=low, high=high,
                p=hits / count, allocations=count, extreme_allocations=hits)


def rarefy_pair(frame):
    """Reconstruct published 256 draws from anonymous aligned clone-size vectors."""
    # Cell resampling uses the deposited donor-local clone order and original RNG key.
    frame = frame.set_index("compartment", verify_integrity=True)
    cs, pb = [np.fromstring(frame.at[comp, "clone_counts"], dtype=int, sep=" ") for comp in ["CSF", "PB"]]
    depth = min(cs.sum(), pb.sum())
    key = tuple(frame.loc["CSF", ["donor", "diagnosis", "group", "lineage"]])
    seed = int.from_bytes(hashlib.sha256(repr((key, "clonotypeID_imm", "equal_depth")).encode()).digest()[:8], "little")
    if len(cs) != len(pb) or min(cs.min(), pb.min()) < 0 or depth <= 0:
        raise ValueError("Invalid paired clonotype counts")
    rng = np.random.default_rng(seed)
    draws = 256
    gini = np.zeros(2)
    events = np.zeros(2, dtype=np.int64)
    for _ in range(draws):
        for j, counts in enumerate([cs, pb]):
            sample = rng.multivariate_hypergeometric(counts, depth)
            ordered = np.sort(sample[sample > 0])
            k = len(ordered)
            gini[j] += np.dot(2 * np.arange(1, k + 1) - k - 1, ordered / depth) / k
            events[j] += ordered[ordered >= 2].sum()
    return pd.DataFrame({"compartment": ["CSF", "PB"], "sampled_cells": depth, "replicates": draws,
                         "Gini": gini / draws, "cell_fraction_ge2": events / (depth * draws)})


def _differences(frame, feature, axis="compartment", first="CSF", second="PB"):
    wide = frame.pivot(index=DONOR, columns=axis, values=feature)
    return (wide[first] - wide[second]).dropna().rename("value").reset_index()


def _test(donors, group):
    if group == "MS_minus_control":
        return stratified_permutation(donors)
    if group == "within_MS":
        donors = donors[donors.group.eq("MS")]
    elif group == "within_control":
        donors = donors[donors.group.eq("Control")]
    return dict(**paired_sign_flip(donors.value), n_ms=int(donors.group.eq("MS").sum()),
                n_control=int(donors.group.eq("Control").sum()))


def tcell_contrasts(data):
    data = data.copy()
    has_expression = data.assay.isin(["expression", "clone_state", "shared_clone"])
    # Each summarized gene is on the log(1 + 10000 * count / library) scale.
    means = data[BORDER].mean(axis=1, skipna=False) - data[VASCULAR].mean(axis=1, skipna=False)
    # The Münster author matrix stores fractional values as single precision.
    author = data.assay.eq("expression") & data.cohort.eq("Munster") & data.sensitivity.eq("primary")
    for index, row in data.loc[author].iterrows():
        means.at[index] = row[BORDER].to_numpy(dtype="float32").mean() - row[VASCULAR].to_numpy(dtype="float32").mean()
    np.testing.assert_allclose(means[has_expression], data.loc[has_expression, BORDER_SCORE], atol=1e-10)
    data[BORDER_SCORE] = means
    rows = []
    for lineage, d in data.groupby("lineage"):
        components = {}
        for (cohort, policy), s in d[d.assay.eq("expression")].groupby(["cohort", "sensitivity"]):
            paired = _differences(s, BORDER_SCORE)
            groups = ["within_all_donors"]
            if cohort != "Baier":
                groups += ["within_MS", "within_control", "MS_minus_control"]
            for group in groups:
                stats = _test(paired, group)
                rows.append(dict(test_id="|".join(["R2", cohort, policy, BORDER_SCORE, group,
                                                   "expr_contrasts", lineage, "CSF_minus_PB", "T_program"]),
                                 cohort=cohort, lineage=lineage, feature=BORDER_SCORE, population=group,
                                 design=policy, units="score", **stats))
                if policy == "primary" and group == "within_all_donors":
                    components[cohort] = stats
        u, m = components["UCSF"], components["Munster"]
        concordant = u["effect"] * m["effect"] > 0
        rows.append(dict(test_id=f"R2|conjunction|{lineage}", cohort="UCSF + Munster", lineage=lineage,
                         design="conjunction", feature=BORDER_SCORE, population="within_all_donors", units="score",
                         n=u["n"] + m["n"], n_ms=u["n_ms"] + m["n_ms"], n_control=u["n_control"] + m["n_control"],
                         effect=np.nan, low=np.nan, high=np.nan, p=max(u["p"], m["p"]) if concordant else 1.,
                         **{f"{k}_{cohort}": stats[k] for cohort, stats in [("ucsf", u), ("munster", m)]
                            for k in ("effect", "low", "high")}))
        for policy, s in d[d.assay.eq("clonality")].groupby("sensitivity"):
            for feature in ["Gini", "cell_fraction_ge2"]:
                paired = _differences(s, feature)
                for group in ["within_MS", "within_control", "MS_minus_control"]:
                    stats = _test(paired, group)
                    if feature == "cell_fraction_ge2":
                        for stat in ["effect", "low", "high"]:
                            stats[stat] *= 100
                    rows.append(dict(test_id="|".join(["R2", "UCSF", policy, feature, group,
                                                       "clonal_arch_contrasts", lineage, "CSF_minus_PB", "architecture"]),
                                     cohort="UCSF", design=policy, lineage=lineage, feature=feature, population=group,
                                     units="pp" if feature == "cell_fraction_ge2" else "Gini", **stats))
        linked_ids = d.loc[d.assay.eq("clone_state"), "donor"].unique()
        if lineage == "CD4":
            linked = d[d.assay.eq("clonality") & d.sensitivity.eq("equal_depth") & d.donor.isin(linked_ids)]
            for feature, scale in [("Gini", 1), ("cell_fraction_ge2", 100)]:
                delta = _differences(linked, feature)
                delta["value"] *= scale
                for group in ["within_MS", "MS_minus_control"]:
                    rows.append(dict(test_id=f"CSF|GEX_linked|{lineage}|{feature}|{group}", cohort="UCSF",
                                     lineage=lineage, design="GEX_linked_equal_depth", feature=feature, population=group,
                                     units="pp" if scale == 100 else "Gini", **_test(delta, group)))
        for assay, analysis, contrast in [("clone_state", "clonal_state", "expanded_minus_singleton_CSF"),
                                          ("shared_clone", "shared_clonal_state", "within_clonotype_CSF_minus_PB")]:
            s = d[d.assay.eq(assay)]
            paired = (_differences(s, BORDER_SCORE, "clone_state", "expanded", "singleton")
                      if assay == "clone_state" else _differences(s, BORDER_SCORE))
            stats = _test(paired, "within_MS")
            rows.append(dict(test_id="|".join(["R2", "UCSF", "single_candidate", BORDER_SCORE, "within_MS",
                                               "clonal_expr_contrasts", lineage, contrast, analysis]),
                             cohort="UCSF", lineage=lineage, feature=BORDER_SCORE, design=contrast,
                             population="within_MS", units="score", **stats))
    for feature in ["GZMK", "cytotoxic_score", "helper_score"]:
        expanded = data[data.assay.eq("clone_state") & data.lineage.eq("CD4")]
        delta = _differences(expanded, feature, "clone_state", "expanded", "singleton")
        rows.append(dict(test_id=f"CSF|clone_state|CD4|{feature}", cohort="UCSF", lineage="CD4",
                         feature=feature, design="expanded_minus_singleton_CSF", units="score",
                         population="within_MS", **_test(delta, "within_MS")))
    shared = data[data.assay.eq("shared_clone") & data.lineage.eq("CD8") & data.group.eq("MS")]
    for feature in ["cell_matched_shift", "umi_matched_shift"]:
        delta = shared.loc[shared.compartment.eq("CSF"), DONOR + [feature]].rename(columns={feature: "value"})
        rows.append(dict(test_id=f"CSF|shared_clone|CD8|{feature}", cohort="UCSF", lineage="CD8",
                         feature=feature, design="matched_within_clone", units="score",
                         population="within_MS", **_test(delta, "within_MS")))
    good = shared[shared.n_clones.ge(3)]
    delta = _differences(good, BORDER_SCORE)
    rows.append(dict(test_id="CSF|shared_clone|CD8|three_shared_clones", cohort="UCSF", lineage="CD8",
                     feature=BORDER_SCORE, design="three_shared_clones", units="score",
                     population="within_MS", **_test(delta, "within_MS")))
    return pd.DataFrame(rows)


def niche_contrasts(s):
    s = s.copy()
    for panel, population, genes in [("cd4_helper", "cd4", HELPER), ("myeloid_mhcii", "myeloid", MHC_II)]:
        umi = s[[population + "_umi_" + gene for gene in genes]]
        score = np.log1p(1e4 * umi.div(s[population + "_depth"], axis=0)).mean(axis=1)
        np.testing.assert_allclose(score, s[panel], atol=1e-10)
        s[panel] = score
    np.testing.assert_array_equal(s[list(SUBTYPES) + ["ambiguous"]].sum(axis=1), s.myeloid_n)
    np.testing.assert_array_equal(s.B + s.ASC, s.B_ASC)
    s["cd4_icos_pdcd1_fraction"] = s.cd4_icos_pdcd1_n / s.cd4_n
    rows = []
    for endpoint in ["cd4_helper", "myeloid_mhcii", "cd4_icos_pdcd1_fraction", *SUBTYPES, "B_ASC"]:
        if endpoint in ["cd4_helper", "myeloid_mhcii"]:
            denom_values = {"score": s[endpoint]}
        elif endpoint == "cd4_icos_pdcd1_fraction":
            denom_values = {"CD4": s[endpoint]}
        else:
            myeloid_label = "B_ASC_to_myeloid_ratio" if endpoint == "B_ASC" else "myeloid"
            denom_values = {"all_QC": s[endpoint] / s.all_n, myeloid_label: s[endpoint] / s.myeloid_n}
        for floor in [10, 1]:
            population_n = s.cd4_n if endpoint.startswith("cd4_") else s.myeloid_n
            for denom, values in denom_values.items():
                subset = s.assign(value=values).loc[population_n.ge(floor)]
                count = "cd4" if endpoint.startswith("cd4_") else "all" if denom == "all_QC" else "myeloid"
                subset = subset.assign(log_cells=np.log(subset[count + "_n"]),
                                       log_mean_umi=np.log(subset[count + "_depth"] / subset[count + "_n"]))
                levels = subset.set_index(DONOR + ["compartment"])[["value", "log_cells", "log_mean_umi"]]
                csf = levels.xs("CSF", level="compartment")
                paired = csf.subtract(levels.xs("PB", level="compartment")).dropna()
                for design, measurements in [("direct_CSF", csf), ("paired_CSF_minus_blood", paired)]:
                    donors = measurements.reset_index()
                    stats = stratified_permutation(donors)
                    covariates = pd.DataFrame({"intercept": 1., "MS": donors.group.eq("MS").astype(float),
                                               "UCSF": donors.cohort.eq("UCSF").astype(float),
                                               "log_cells": donors.log_cells, "log_mean_umi": donors.log_mean_umi})
                    fit = sm.OLS(donors.value, covariates).fit(cov_type="HC3", use_t=True)
                    low, high = fit.conf_int().loc["MS"]
                    stats.update(adjusted_effect=fit.params.MS, adjusted_low=low, adjusted_high=high,
                                 adjusted_p=fit.pvalues.MS)
                    if denom != "score":
                        for stat in ["effect", "low", "high", "adjusted_effect", "adjusted_low", "adjusted_high"]:
                            stats[stat] *= 100
                    units = "B+ASC per 100 myeloid" if denom == "B_ASC_to_myeloid_ratio" else "score" if denom == "score" else "pp"
                    rows.append(dict(test_id=f"R3|{endpoint}|{denom}|{floor}|{design}", cohort="UCSF + Munster",
                                     feature=endpoint, denominator=denom, floor=floor, design=design, units=units,
                                     population="MS_minus_control", cis22_included="CIS22" in set(donors.donor), **stats))
    helper = next(row for row in rows if row["test_id"] == "R3|cd4_helper|score|10|direct_CSF")
    rows.append({**helper, "test_id": "CSF|cd4_helper|adjusted_depth", "design": "adjusted_direct_CSF",
                 **{field: helper["adjusted_" + field] for field in ("effect", "low", "high", "p")}})
    return pd.DataFrame(rows)


def compute(data_dir):
    """Return donor-based anatomical, clonal and composition effects and intervals."""
    tcell, niche = read_inputs(data_dir)
    result = pd.concat([tcell_contrasts(tcell), niche_contrasts(niche)], ignore_index=True)
    if not result.test_id.is_unique:
        raise ValueError("Duplicate test IDs")
    return result

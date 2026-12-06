"""Population HLA associations from two-field allele measurements and their SEs."""
import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

LOCI = ("HLA-A", "HLA-B", "HLA-C", "HLA-DRB1", "HLA-DQA1", "HLA-DQB1", "HLA-DPA1", "HLA-DPB1")
DRDQ = {"HLA-DRB1", "HLA-DQA1", "HLA-DQB1"}


def load_alleles(data_dir):
    data = pd.read_table(Path(data_dir) / "hla_biobank_serology_alleles.tsv", float_precision="round_trip")
    if data.allele.duplicated().any():
        raise ValueError("Each two-field allele must occur exactly once")
    data["family"] = data.allele.str.split(":").str[0]
    return data


def t_interval(effect, se, df):
    if df <= 0 or not np.isfinite(se) or se <= 0:
        return dict(effect=effect, low=np.nan, high=np.nan, p=np.nan)
    margin = stats.t.ppf(.975, df) * se
    return dict(effect=effect, low=effect-margin, high=effect+margin,
                p=2 * stats.t.sf(abs(effect / se), df))


@dataclass
class Fit:
    coefficients: np.ndarray
    covariance: np.ndarray
    sse: float
    r2: float
    n_families: int
    df_resid: int

    def last_term(self):
        variance = self.covariance[-1, -1]
        se = np.sqrt(variance) if self.n_families >= 3 and variance > 0 else np.nan
        return t_interval(self.coefficients[-1], se, self.n_families - 1)


def family_ivw(panel, predictors, family="family"):
    """Weight by inverse outcome variance and aggregate score residuals by one-field family."""
    y = panel.y.to_numpy(float)
    sy = panel.sy.to_numpy(float)
    x = np.column_stack([np.ones(len(panel)), panel[predictors].to_numpy(float)])
    n, k = x.shape
    if n <= k:
        return None
    if not (np.isfinite(y).all() and np.isfinite(sy).all() and np.isfinite(x).all() and (sy > 0).all()):
        raise ValueError("Invalid observation in allele regression")
    z = x / sy[:, None]
    coef, _, rank, _ = np.linalg.lstsq(z, y / sy, rcond=None)
    if rank < k:
        return None
    residuals = (y - x @ coef) / sy
    sse = float(residuals @ residuals)
    tss = np.sum(((y - np.average(y, weights=1 / sy**2)) / sy)**2)
    families, code = np.unique(panel[family], return_inverse=True)
    g = len(families)
    cov = np.full((k, k), np.nan)
    if g > 1:
        scores = np.zeros((g, k))
        np.add.at(scores, code, z * residuals[:, None])
        influence = scores @ np.linalg.inv(z.T @ z)
        cov = (influence.T @ influence) * (g / (g-1)) * ((n-1) / (n-k))
    return Fit(coef, cov, sse, 1-sse/tss if tss > 0 else np.nan, g, n-k)


def exposure_panels(data, study):
    """Compute meta-exposures on the intersection before matching either disease outcome."""
    parts = {}
    for cohort in ("AoU", "UKB"):
        prefix = f"{study}_{cohort}"
        parts[cohort] = data[[prefix+"_beta", prefix+"_se"]].set_axis(["x", "sx"], axis=1)
    ukb, aou = parts["UKB"], parts["AoU"]
    w_ukb, w_aou = 1/ukb.sx**2, 1/aou.sx**2
    parts["UKB+AoU"] = pd.DataFrame({
        "x": (w_ukb*ukb.x + w_aou*aou.x) / (w_ukb + w_aou),
        "sx": 1 / np.sqrt(w_ukb + w_aou),
        "both_precise": ukb.sx.le(1) & aou.sx.le(1),
    })
    return parts


def two_class_slopes(data, rows):
    for study in ("Schmidt", "Nyeo"):
        for cohort, exposure in exposure_panels(data, study).items():
            matched = data.join(exposure).dropna(subset=["x", "sx"])
            meta = cohort == "UKB+AoU"
            if meta:
                for allele in matched.itertuples():
                    margin = stats.norm.ppf(.975) * allele.sx
                    p = np.exp(np.log(2) + stats.norm.logsf(abs(allele.x / allele.sx)))
                    rows.append(dict(test_id=f"r5.exp.{study}.{allele.allele}", n=2,
                                     effect=allele.x, low=allele.x-margin, high=allele.x+margin,
                                     p=p if p > 0 else np.nan))
            for outcome in ("FinnGen", "Butler"):
                d = matched.rename(columns={outcome+"_beta": "y", outcome+"_se": "sy"})
                d = d[d.sx.le(1) & d.sy.le(1)].copy()
                d["class_II"] = d.hla_class.eq("II").astype(float)
                d["interaction"] = d.x * d.class_II
                for scope in ("I", "II", "II_minus_I", *LOCI):
                    if scope in ("I", "II"):
                        panel = d[d.hla_class.eq(scope)]
                    elif scope == "II_minus_I":
                        panel = d
                    else:
                        panel = d[d.locus.eq(scope)]
                    predictors = ["x", "class_II", "interaction"] if scope == "II_minus_I" else ["x"]
                    screens = [("meta_SE1" if meta else "SE1", panel)]
                    if meta and scope in ("I", "II", "II_minus_I", "HLA-A") and not panel.both_precise.all():
                        screens.append(("component_SE1", panel[panel.both_precise]))
                    for screen, use in screens:
                        deletions = [("complete", use)]
                        if scope in ("I", "II_minus_I", "HLA-A"):
                            deletions.append(("drop_A0201", use[use.allele.ne("HLA-A*02:01")]))
                        for deletion, subset in deletions:
                            fit = family_ivw(subset, predictors)
                            summary = fit.last_term() if fit else t_interval(np.nan, np.nan, 0)
                            rows.append(dict(test_id=f"r5.slope.{outcome}.{study}.{cohort}.{scope}.{deletion}.{screen}",
                                             n=len(subset), **summary))


def jackknife_se(values):
    values = np.asarray(values)
    return np.sqrt((len(values)-1)/len(values) * np.sum((values-values.mean())**2))


def paired_spearman(panel, left, right=None):
    """Re-rank both endpoints after each joint family deletion. For one rho, use Fisher z."""
    def estimate(sample):
        first = stats.spearmanr(sample.dna, sample["S12_"+left+"_beta"]).statistic
        if right is None:
            return first
        return first - stats.spearmanr(sample.dna, sample["S12_"+right+"_beta"]).statistic

    effect = estimate(panel)
    deleted = np.array([estimate(panel[panel.family.ne(g)]) for g in panel.family.unique()])
    if right is None:
        if np.max(np.abs(np.r_[effect, deleted])) >= 1:
            return t_interval(effect, np.nan, 0)
        interval = t_interval(np.arctanh(effect), jackknife_se(np.arctanh(deleted)), len(deleted)-1)
        interval["low"], interval["high"] = np.tanh([interval["low"], interval["high"]])
        interval["effect"] = effect
    else:
        interval = t_interval(effect, jackknife_se(deleted), len(deleted)-1)
        interval["low"], interval["high"] = np.clip([interval["low"], interval["high"]], -2, 2)
    return interval


def serology_ranks(data, rows):
    for cls, alleles in data.groupby("hla_class", sort=False):
        full = alleles.dropna(subset=["S12_HHV7_beta", "dna"])
        matched = full.dropna(subset=["S12_EBNA1_beta", "S12_VCA_p18_beta"])
        panels = [("full_HHV7", full), ("matched", matched)]
        if cls == "II":
            panels.append(("matched_drop_DRDQ", matched[~matched.locus.isin(DRDQ)]))
        for name, panel in panels:
            tests = [("HHV7", None)]
            if name != "full_HHV7":
                tests.extend([("VCA_p18", None), ("EBNA1", None), ("VCA_p18", "HHV7"),
                              ("EBNA1", "HHV7"), ("EBNA1", "VCA_p18")])
            for left, right in tests:
                rows.append(dict(test_id=f"r5.rank.{cls}.{name}.{left}.{right or 'rho'}",
                                 n=len(panel), **paired_spearman(panel, left, right)))


def gain_in_r2(panel):
    dna = family_ivw(panel, ["dna"])
    both = family_ivw(panel, ["dna", "skew"])
    if dna is None or both is None:
        return np.nan, dna, both
    return both.r2-dna.r2, dna, both


def serology_models(data, rows):
    for outcome in ("FinnGen", "Butler"):
        d = data.rename(columns={outcome+"_beta": "y", outcome+"_se": "sy"})
        for antigen in ("ZEBRA", "VCA_p18"):
            compar = "S12_"+antigen+"_beta"
            complete = d.dropna(subset=["S12_EBNA1_beta", compar, "dna", "y", "sy"]).copy()
            complete["skew"] = complete.S12_EBNA1_beta - complete[compar]
            keep = {"complete": complete.allele.notna(),
                    "drop_DQB1*06:02": complete.allele.ne("HLA-DQB1*06:02"),
                    "drop_DRB1*04:04": complete.allele.ne("HLA-DRB1*04:04"),
                    "drop_all_DR/DQ": ~complete.locus.isin(DRDQ)}
            for name, mask in keep.items():
                panel = complete[mask].copy()
                prefix = f"r5.model.{outcome}.EBNA1_minus_{antigen}.{name}."
                gain, dna_fit, both = gain_in_r2(panel)
                if dna_fit is None or both is None:
                    raise ValueError(f"Insufficient data for nested model {prefix}")
                deleted = [gain_in_r2(panel[panel.family.ne(g)])[0] for g in panel.family.unique()]
                # The CI uses a delete-family jackknife, the tail uses the working allele-wise F reference.
                interval = t_interval(gain, jackknife_se(deleted), len(deleted)-1)
                f_stat = max(dna_fit.sse-both.sse, 0) / (both.sse/both.df_resid)
                interval["p"] = stats.f.sf(f_stat, 1, both.df_resid)
                rows.append(dict(test_id=prefix+"nested_F", n=len(panel), f_stat=f_stat,
                                 df_num=1, df_den=both.df_resid, **interval))
                rows.append(dict(test_id=prefix+"one_field", n=len(panel), **both.last_term()))
                panel["merged_family"] = panel.family.mask(panel.locus.isin(DRDQ), "merged DR/DQ")
                merged = family_ivw(panel, ["dna", "skew"], family="merged_family")
                rows.append(dict(test_id=prefix+"merged_DRDQ", n=len(panel), **merged.last_term()))


def compute(data_dir):
    """Recompute regression, S12, and combined exposure rows from public allele coefficients."""
    data = load_alleles(data_dir)
    data["dna"] = data.Schmidt_UKB_beta
    rows = []
    two_class_slopes(data, rows)
    serology_ranks(data, rows)
    serology_models(data, rows)
    result = pd.DataFrame(rows)
    if result.test_id.duplicated().any():
        raise ValueError("Duplicate HLA inference identifier")
    return result

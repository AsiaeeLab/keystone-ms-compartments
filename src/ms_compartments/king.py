"""Donor-level RNA expression, localization and prediction in the King cohorts."""
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd
from scipy import linalg, optimize, special, stats

PRE, REM, ACUTE = "PreRelapse", "Remission", "Relapse"
XPLUS, NS6000 = "Illumina NovaSeq X Plus", "Illumina NovaSeq 6000"
NORMALIZATIONS = ("TPM", "TPM_nonVDJ", "TMM_logCPM")
COMPONENTS = {
    "classical_triad": ["HLA-A", "HLA-B", "HLA-C"],
    "loading_trimming": ["TAP1", "TAP2", "TAPBP", "ERAP1", "ERAP2"],
    "immunoproteasome": ["PSMB8", "PSMB9", "PSMB10"],
}
BULK_FEATURES = ["COSTIM", *COMPONENTS, "MHC_II", "MHC_II_minus_I",
                 "ICOSLG", "CD83", "BCL2A1", "HLA-A", "HLA-B", "HLA-C"]
SC_FEATURES = ["COSTIM", "CD70", "CD80", "CD86", "EBI3", "HLA-E", "scDRS", "TBX21", "CXCR3"]
MODULES = ["MHC_I", "MHC_II", "COSTIM", "ABC_HOMING", "IFNA", "IFNG", "TNFA_NFKB", "LMP1", "MHC_II_minus_I"]
GENES = (
    "CIITA HLA-DRA HLA-DRB1 HLA-DRB5 HLA-DQA1 HLA-DQB1 HLA-DPA1 HLA-DPB1 CD74 HLA-DMA HLA-DMB HLA-DOA HLA-DOB "
    "NLRC5 HLA-A HLA-B HLA-C HLA-E HLA-F B2M TAP1 TAP2 TAPBP ERAP1 ERAP2 PSMB8 PSMB9 PSMB10 "
    "CD40 CD80 CD86 CD70 TNFSF9 TNFSF4 ICOSLG CD83 EBI3 IL15 IL27 LTA LTB TNF FAS CD274 PDCD1LG2 TRAF1 CFLAR BCL2A1 BATF IRF4 "
    "TBX21 ITGAX FCRL5 FCRL3 ZEB2 SOX5 MPP6 CXCR3 ITGA4 ITGB1 CXCR4 CXCR5 CCR7 SELL"
).split()


def inputs(data_dir):
    data = Path(data_dir)
    return tuple(pd.read_table(data / name, float_precision="round_trip") for name in
                 ("king2026_bulk_samples.tsv", "king2026_sc_bcell_subsets.tsv"))


def exact_sign_flip(differences):
    """Enumerate all 2^n donor sign assignments for a two-sided mean test.

    A vector returns one p-value; a donor-by-endpoint matrix returns one per column.
    The exact binary input values share an integer scale within each endpoint.
    This makes the inclusive tail count invariant to scale and to summation order.
    """
    from fractions import Fraction

    values = np.asarray(differences, dtype=float)
    matrix = values[:, None] if values.ndim == 1 else values
    if matrix.ndim != 2 or not (1 <= len(matrix) <= 22) or not np.isfinite(matrix).all():
        raise ValueError("Expected 1 to 22 donors with finite differences in each column.")
    n = len(matrix)
    limit = 2**n
    tail = []
    for column in matrix.T:
        fractions = [Fraction.from_float(float(v)) for v in column]
        denom = math.lcm(*(v.denominator for v in fractions))
        weights = [int(v * denom) for v in fractions]
        common = math.gcd(*weights) or 1
        weights = [v // common for v in weights]
        # Native integers are safe when even the largest absolute sum fits.
        dtype = np.int64 if sum(map(abs, weights)) <= np.iinfo(np.int64).max else object
        signed = np.zeros(1, dtype=dtype)
        for weight in weights:
            signed = np.concatenate((signed + weight, signed - weight))
        tail.append(np.count_nonzero(np.abs(signed) >= abs(sum(weights))))
    p = np.asarray(tail) / limit
    return float(p[0]) if values.ndim == 1 else p


def _state_matrix(frame, positive):
    design = pd.DataFrame({
        "intercept": 1., "state": frame.Condition.eq(positive).astype(float),
        "age_centered": frame.age - frame.age.mean(),
    }, index=frame.index)
    return design.join(pd.get_dummies(frame[["Sex", "treatment_class"]], drop_first=True, dtype=float))


def donor_wls(x, y, donors, contrast, weights=None):
    """Fit weighted least squares and test a specified coefficient contrast.

    By default each donor's libraries have total weight one. A joint design may
    supply within-design weights. Donor-summed scores use the CR1 correction
    G/(G-1) times (N-1)/(N-K), with Student t inference on G-1 degrees of freedom.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    group = pd.Series(np.asarray(donors))
    w = (1. / group.map(group.value_counts())).to_numpy() if weights is None else np.asarray(weights)
    contrast = np.asarray(contrast, dtype=float)
    n, k = x.shape
    g = group.nunique()
    if n <= k or g < 2 or np.linalg.matrix_rank(x) != k or group.isna().any() or not np.all(w > 0):
        raise ValueError("WLS requires a full-rank design, complete groups and positive weights.")
    beta = np.linalg.lstsq(x * np.sqrt(w[:, None]), y * np.sqrt(w[:, None]), rcond=None)[0]
    bread_contrast = np.linalg.solve(x.T @ (x * w[:, None]), contrast)
    influence = ((x @ bread_contrast) * w)[:, None] * (y - x @ beta)
    scores = pd.DataFrame(influence).groupby(group.to_numpy()).sum().to_numpy()
    se = np.sqrt((scores**2).sum(axis=0) * (g / (g - 1)) * ((n - 1) / (n - k)))
    effect = contrast @ beta
    width = stats.t.ppf(.975, g - 1) * se
    return pd.DataFrame({"effect": effect, "low": effect - width, "high": effect + width,
                         "p": 2 * stats.t.sf(np.abs(effect / se), g - 1), "n": g})


def design_flags(bulk):
    """Apply the time window and platform, diagnosis and pairing restrictions."""
    strict = bulk.Condition.eq(REM) | (bulk.Condition.eq(PRE) & bulk.day.between(-90, -1))
    b = strict & bulk.platform.eq(XPLUS) & bulk.Diagnosis.eq("Relapsing-Remitting MS") & bulk.Donor_ID.ne("MS008")
    paired = bulk.loc[b].groupby("Donor_ID").Condition.nunique()
    c = bulk.Condition.isin([REM, ACUTE]) & bulk.platform.eq(NS6000)
    return pd.DataFrame({"strict_eligible": strict, "design_A": b & bulk.Donor_ID.isin(paired[paired.eq(2)].index),
                         "design_B": b, "design_C": c}, index=bulk.index)


def _expression(bulk, norm):
    scores = bulk.filter(regex=f"^{norm}__").copy()
    scores.columns = scores.columns.str.removeprefix(norm + "__")
    for name, genes in COMPONENTS.items():
        scores[name] = scores[genes].mean(axis=1, skipna=False)
    return scores


def bulk_contrasts(bulk):
    flags = design_flags(bulk)
    if not flags.equals(bulk[flags.columns].astype(bool)):
        raise ValueError("Bundled eligibility flags disagree with the sample metadata.")
    results = []
    for norm in NORMALIZATIONS:
        scores = _expression(bulk, norm)
        for design in "ABC" if norm == "TPM" else "AB":
            m = bulk.loc[flags["design_" + design]]
            features = BULK_FEATURES if design != "C" else ["classical_triad"]
            y = scores.loc[m.index, features]
            pos = ACUTE if design == "C" else PRE
            if design == "A":
                donor_states = y.groupby([m.Donor_ID, m.Condition]).mean()
                delta = donor_states.xs(PRE, level=1) - donor_states.xs(REM, level=1)
                n = len(delta)
                effect = delta.mean()
                width = stats.t.ppf(.975, n - 1) * delta.sem()
                fit = pd.DataFrame({"effect": effect, "low": effect - width, "high": effect + width,
                                    "p": exact_sign_flip(delta), "n": n}).reset_index(drop=True)
            else:
                x = _state_matrix(m, pos)
                fit = donor_wls(x, y, m.Donor_ID, x.columns == "state")
            suffix = "" if norm == "TPM" else "." + norm
            fit["feature"] = features
            fit["design"], fit["normalization"] = design, norm
            fit["test_id"] = "king.bulk." + design + "." + fit.feature + suffix
            results.append(fit)

    # Some donors contribute to both adjusted designs. Sum both sets of scores
    # under their common identifier when estimating uncertainty for the difference.
    parts = [bulk.loc[flags["design_" + k]] for k in "BC"]
    matrices = [_state_matrix(m, pos) for m, pos in zip(parts, (PRE, ACUTE))]
    joint = linalg.block_diag(*matrices)
    contrast = np.concatenate([sign * (mat.columns == "state") for mat, sign in zip(matrices, [1, -1])])
    y = _expression(bulk, "TPM").classical_triad
    fit = donor_wls(joint, np.concatenate([y[m.index] for m in parts]),
                    pd.concat([m.Donor_ID for m in parts]), contrast,
                    np.concatenate([1 / m.Donor_ID.map(m.Donor_ID.value_counts()) for m in parts]))
    results.append(fit.assign(test_id="king.bulk.BminusC.classical_triad", design="BminusC",
                              feature="classical_triad", normalization="TPM"))
    return pd.concat(results, ignore_index=True)


def platform_contrasts(bulk):
    first = bulk.sort_values("Sample_ID", key=lambda s: s.str[1:].astype(int)).drop_duplicates("Donor_ID")
    strict = bulk.loc[design_flags(bulk).strict_eligible]
    rows = []
    for key, frame in (("all_library_descriptive", bulk), ("strict_library_descriptive", strict), ("one_lowest_S7_ID_per_donor", first)):
        table = pd.crosstab(frame.Condition, frame.platform).loc[[PRE, REM], [XPLUS, NS6000]].to_numpy()
        odds = stats.contingency.odds_ratio(table)
        interval = odds.confidence_interval()
        rows.append(dict(test_id=f"king.platform.{key}.{PRE}.{REM}", effect=odds.statistic, low=interval.low,
                         high=interval.high, p=stats.fisher_exact(table).pvalue, n=table.sum()))
    return pd.DataFrame(rows)


def _fisher_table(table):
    """Enumerate fixed margins with integer multinomial weights (small design tables)."""
    counts = np.asarray(table, dtype=int)
    # Enumerate the smallest rows first, leaving the largest to fill the margins.
    counts = counts[np.argsort(counts.sum(axis=1))]
    counts = counts[:, np.argsort(counts.sum(axis=0))]
    row_sums = counts.sum(axis=1)
    column_sums = tuple(map(int, counts.sum(axis=0)))

    def multinomial(parts):
        ways = 1
        remaining = sum(parts)
        for count in parts:
            ways *= math.comb(remaining, count)
            remaining -= count
        return ways

    def partitions(total, capacities):
        if len(capacities) == 1:
            if total <= capacities[0]:
                yield (total,)
            return
        lower = max(0, total - sum(capacities[1:]))
        for value in range(lower, min(total, capacities[0]) + 1):
            for rest in partitions(total - value, capacities[1:]):
                yield (value, *rest)

    observed = math.prod(multinomial(list(map(int, row))) for row in counts)
    def extreme_weight(i, remaining, weight):
        if weight > observed:
            return 0
        if i == len(row_sums) - 1:
            final = weight * multinomial(remaining)
            return final if final <= observed else 0
        tail = 0
        for row in partitions(int(row_sums[i]), remaining):
            rest = tuple(a - b for a, b in zip(remaining, row))
            tail += extreme_weight(i + 1, rest, weight * multinomial(row))
        return tail
    return extreme_weight(0, column_sums, 1) / multinomial(column_sums)


def _platform_omnibus(key, state, instrument, donor_level):
    counts = pd.crosstab(state, instrument).to_numpy()
    n = counts.sum()
    effect = stats.contingency.association(counts, method="cramer")
    low = high = np.nan
    if donor_level:
        df = (counts.shape[0] - 1) * (counts.shape[1] - 1)
        scale = n * (min(counts.shape) - 1)
        chi = effect**2 * scale
        def bound(prob):
            if stats.chi2.cdf(chi, df) <= prob:
                return 0.
            upper = max(8., 2 * chi)
            while stats.ncx2.cdf(chi, df, upper) > prob:
                upper *= 2
            root = optimize.brentq(lambda t: stats.ncx2.cdf(chi, df, t) - prob, 0, upper)
            return min(1., np.sqrt(root / scale))
        low, high = bound(.975), bound(.025)
    return dict(test_id="king.platform." + key, effect=effect, low=low, high=high,
                p=_fisher_table(counts), n=n)


def design_diagnostics(bulk, sc):
    flags = design_flags(bulk)
    groups = {design: set(bulk.loc[flags["design_" + design], "Donor_ID"]) for design in "ABC"}
    rows = []
    for k in ("AB", "AC", "BC", "ABC"):
        sets = [groups[d] for d in k]
        rows.append(dict(test_id="king.overlap." + ".".join(k),
                         effect=len(set.intersection(*sets)), n=len(set.union(*sets))))
    valid = bulk[bulk.Condition.ne(PRE) | bulk.day.between(-90, -1)]
    triplets = valid.groupby(["Donor_ID", "platform"]).Condition.nunique()
    n_donors = bulk.Donor_ID.nunique()
    rows.append(dict(test_id="king.overlap.strict_triplet",
                     effect=triplets[triplets.eq(3)].index.get_level_values("Donor_ID").nunique(), n=n_donors))

    by_donor = bulk.groupby("Donor_ID")
    instrument = by_donor.platform.agg(lambda s: s.iloc[0] if s.nunique() == 1 else "mixed")
    rows.append(dict(test_id="king.platform.switchers", effect=instrument.eq("mixed").sum(), n=n_donors))
    states = by_donor.Condition.agg(lambda s: "+".join(i for i in (PRE, REM, ACUTE) if i in set(s)))
    pre = states.str.contains(PRE, regex=False)
    acute = states.str.split("+", regex=False).map(lambda s: ACUTE in s)
    joint = pre.astype(int) + 2 * acute.astype(int)
    first = bulk.sort_values("Sample_ID", key=lambda s: s.str[1:].astype(int)).drop_duplicates("Donor_ID")
    rows.extend([_platform_omnibus("all_library_descriptive", bulk.Condition, bulk.platform, False),
                 _platform_omnibus("one_lowest_S7_ID_per_donor", first.Condition, first.platform, True)])
    for key, pattern in (("joint", joint), ("exact", states), ("any_pre", pre),
                         ("any_relapse", acute), ("remission_only", states.eq(REM))):
        rows.append(_platform_omnibus("donor." + key, pattern, instrument, True))
    visits = sc.loc[sc.state.eq(PRE)].drop_duplicates("Sample_ID")
    rows.append(dict(test_id="king.sc.batch.pre_A1_A2", effect=visits.loc[visits.batch.isin(["A1","A2"]),
                                                                          "n_libraries"].sum(),
                     n=visits.n_libraries.sum()))
    return pd.DataFrame(rows)


def moderated_gene_contrasts(bulk):
    """Use the frozen genome-wide intensity-trend prior and the observed donor variance."""
    paired = bulk.loc[design_flags(bulk).design_A]
    prior_df = paired.limma_prior_df.unique().item()
    rows = []
    for gene in ("CD83", "ICOSLG"):
        states = paired.pivot_table(values="TPM__" + gene, index="Donor_ID", columns="Condition", aggfunc="mean")
        d = states[PRE] - states[REM]
        n = len(d)
        effect = d.mean()
        prior_var = paired["limma_prior_var_" + gene].unique().item()
        df = prior_df + n - 1
        variance = (prior_df * prior_var + (n - 1) * d.var()) / df
        se = np.sqrt(variance / n)
        width = stats.t.ppf(.975, df) * se
        rows.append(dict(test_id="king.bulk.A.limma." + gene, feature=gene, n=n, effect=effect,
                         low=effect - width, high=effect + width, p=2 * stats.t.sf(abs(effect / se), df)))
    return pd.DataFrame(rows)


def localization(sc):
    """Match donor and clinical state before averaging subset-minus-naive RNA."""
    records = []
    for floor in (1, 10, 20):
        eligible = sc.loc[sc.n_cells.ge(floor)]
        means = eligible.groupby(["subset", "donor"])[SC_FEATURES].mean().groupby("subset")
        peaks = means.mean().where(means.count().ge(3)).idxmax()
        naive = eligible.loc[eligible.subset.eq("Naive B")].set_index(["donor", "state"])
        for subset in sorted(set(sc.subset) - {"Naive B"}):
            target = eligible.loc[eligible.subset.eq(subset)].set_index(["donor", "state"])
            common = target.index.intersection(naive.index)
            delta = (target.loc[common, SC_FEATURES] - naive.loc[common, SC_FEATURES]).groupby(level="donor").mean()
            for feature in SC_FEATURES:
                d = delta[feature].dropna()
                n = len(d)
                effect = d.mean()
                width = p = np.nan
                if n >= 2 and np.ptp(d) > 0:
                    se = d.sem()
                    width = stats.t.ppf(.975, n - 1) * se
                    p = 2 * stats.t.sf(abs(effect / se), n - 1)
                peak = peaks[feature] == subset
                key = f"king.sc.localization.{feature}"
                if not peak:
                    key += "." + subset
                if floor != 10:
                    key += f".floor{floor}"
                records.append(dict(test_id=key, feature=feature, subset=subset, floor=floor,
                                    peak=peak, n=n, effect=effect, low=effect-width, high=effect+width, p=p))
    return pd.DataFrame(records)


def _state_p(a, b):
    a, b = a.dropna(), b.dropna()
    na, nb = len(a), len(b)
    if min(na, nb) < 3:
        return np.nan
    common = a.index.intersection(b.index)
    if len(common) == na == nb:
        se, df = (a - b).sem(), na - 1
    elif len(common):
        donors = a.index.union(b.index)
        ax, bx = a.reindex(donors), b.reindex(donors)
        leave = ((a.sum() - ax.fillna(0)) / (na - ax.notna().astype(int))
                 - (b.sum() - bx.fillna(0)) / (nb - bx.notna().astype(int)))
        se = np.sqrt((len(donors) - 1) * ((leave - leave.mean())**2).mean())
        df = min(na, nb) - 1
    else:
        va, vb = a.var() / na, b.var() / nb
        se = np.sqrt(va + vb)
        df = (va + vb)**2 / (va**2 / (na - 1) + vb**2 / (nb - 1)) if se else np.nan
    return 2 * stats.t.sf(abs((a.mean() - b.mean()) / se), df) if se > 0 else np.nan


def state_screen(sc):
    """Recompute all scheduled pre-relapse-versus-remission tests, including sparse arms."""
    families = {"modules": MODULES, "genes": GENES, "scDRS": ["scDRS"], "abundance": ["abundance_pct"]}
    rows = []
    for floor in (1, 10, 20):
        for family, features in families.items():
            count = "total_b_cells" if family == "abundance" else "n_cells"
            eligible = sc[sc[count].ge(floor)]
            for subset in sorted(sc.subset.unique()):
                g = eligible[eligible.subset.eq(subset)].set_index("donor")
                pre, rem = g[g.state.eq(PRE)], g[g.state.eq(REM)]
                for feature in features:
                    p = _state_p(pre[feature], rem[feature])
                    rows.append(dict(floor=floor, family=family, feature=feature, subset=subset, p=p))
    tests = pd.DataFrame(rows)
    tests["q"] = np.nan
    for _, group in tests.dropna(subset=["p"]).groupby(["floor", "family"]):
        tests.loc[group.index, "q"] = stats.false_discovery_control(group.p)
    return tests


def prediction(bulk):
    """Evaluate released out-of-fold scores with donor reweighting and bootstrapping."""
    frame = bulk.loc[design_flags(bulk).design_B]
    if frame.groupby("Donor_ID").oof_outer_fold.nunique().ne(1).any() or frame.oof_outer_fold.isna().any():
        raise ValueError("A donor crosses outer folds or lacks a held-out score.")
    y = frame.Condition.eq(PRE).to_numpy()
    donor, inverse = np.unique(frame.Donor_ID, return_inverse=True)
    w = 1 / np.bincount(inverse)[inverse]
    np.testing.assert_allclose(w, frame.oof_weight)
    boot = np.random.default_rng(43).multinomial(len(donor), np.repeat(1 / len(donor), len(donor)), size=3999)
    weights = np.vstack([w, boot[:, inverse] * w])
    w1, w0 = weights[:, y], weights[:, ~y]
    products = w1.sum(axis=1) * w0.sum(axis=1)
    auc = {}
    for model in ("activation", "activation_LMP1"):
        score = frame["oof_" + model].to_numpy()
        if not np.isfinite(score).all():
            raise ValueError("Missing or nonfinite predicted probabilities.")
        comparison = np.sign(score[y, None] - score[None, ~y]) / 2 + .5
        auc[model] = np.divide(((w1 @ comparison) * w0).sum(axis=1), products,
                               out=np.full(len(products), np.nan), where=products > 0)
    return auc, frame


def _nested_null(frame):
    """Refit the baseline and LMP1 models under 499 donor-constrained label permutations."""
    donor = frame.Donor_ID.to_numpy()
    y = frame.Condition.eq(PRE).to_numpy(dtype=int)
    w = frame.oof_weight.to_numpy()
    rng = np.random.default_rng(49015)
    outcomes = np.tile(y, (500, 1))
    singles = []
    for d in sorted(set(donor)):
        indices = np.flatnonzero(donor == d)
        if len(indices) == 1:
            singles.append(indices[0])
        else:
            if len(indices) != 2 or y[indices].sum() != 1:
                raise ValueError("Expected matched pairs or singleton donors in the CV design.")
            flipped = np.flatnonzero(rng.integers(0, 2, 499)) + 1
            outcomes[np.ix_(flipped, indices)] = outcomes[np.ix_(flipped, indices[::-1])]
    for trial in range(1, len(outcomes)):
        outcomes[trial, singles] = rng.permutation(y[singles])
    folds = frame.oof_outer_fold.to_numpy()
    model_aucs = {}
    for model, genes in [("activation", ["IFNA", "IFNG", "TNFA_NFKB"]),
                         ("activation_LMP1", ["IFNA", "IFNG", "TNFA_NFKB", "LMP1"])]:
        x = frame[["TPM__" + g for g in genes]].to_numpy()
        preds = np.zeros_like(outcomes, dtype=float)
        penalties = [.1, 1., 10.]
        for fold in sorted(set(folds)):
            train = np.flatnonzero(folds != fold)
            test = np.flatnonzero(folds == fold)
            train_donors = pd.Series(donor[train])
            counts = train_donors.value_counts()
            inner_rng = np.random.default_rng(927 + int(fold))
            inner_map = {}
            for count in sorted(counts.unique(), reverse=True):
                names = np.sort(counts.index[counts == count])
                inner_map.update({d: i % 4 for i, d in enumerate(inner_rng.permutation(names))})
            inner = train_donors.map(inner_map).to_numpy()
            losses = np.zeros((len(penalties), len(outcomes)))
            for inner_id in range(4):
                fit, val = train[inner != inner_id], train[inner == inner_id]
                z = _standardize(x, w, fit)
                for pi, penalty in enumerate(penalties):
                    beta = _ridge_logistic(z[fit], outcomes[:, fit], w[fit], penalty)
                    logits = beta @ z[val].T
                    losses[pi] += ((np.logaddexp(0., logits) - outcomes[:, val] * logits) * w[val]).sum(axis=1)
            choice = losses.argmin(axis=0)
            z = _standardize(x, w, train)
            for pi, penalty in enumerate(penalties):
                trials = np.flatnonzero(choice == pi)
                if len(trials):
                    beta = _ridge_logistic(z[train], outcomes[np.ix_(trials, train)], w[train], penalty)
                    preds[np.ix_(trials, test)] = special.expit(beta @ z[test].T)
        np.testing.assert_allclose(preds[0], frame["oof_" + model], rtol=1e-7, atol=1e-8)
        rank = np.sign(preds[:, :, None] - preds[:, None, :]) / 2 + .5
        positive, negative = outcomes * w, (1 - outcomes) * w
        model_aucs[model] = np.einsum("bi,bij,bj->b", positive, rank, negative) / (positive.sum(1) * negative.sum(1))
    return model_aucs


def _standardize(x, w, train):
    mean = np.average(x[train], axis=0, weights=w[train])
    sd = np.sqrt(np.average((x[train] - mean)**2, axis=0, weights=w[train]))
    return np.column_stack([np.ones(len(x)), (x - mean) / np.where(sd > 0, sd, 1.)])


def _ridge_logistic(x, y, w, penalty):
    reg = np.diag([0., *([1 / penalty] * (x.shape[1] - 1))])
    beta = np.zeros((len(y), x.shape[1]))
    for _ in range(24):
        probability = special.expit(beta @ x.T)
        score = ((y - probability) * w) @ x - beta @ reg
        hessian = np.einsum("bi,ij,ik->bjk", probability * (1 - probability) * w, x, x, optimize=True) + reg
        increment = np.linalg.solve(hessian, score[:, :, None])[:, :, 0]
        beta += increment
        if np.max(np.abs(increment)) < 1e-8:
            break
    return beta


def cv_contrasts(bulk):
    auc, frame = prediction(bulk)
    perm = _nested_null(frame)
    rows = []
    for model, endpoint in [("activation", "AUROC"), ("activation_LMP1", "AUROC"),
                            ("activation_LMP1", "delta_vs_activation")]:
        scores, null = auc[model], perm[model]
        if endpoint == "delta_vs_activation":
            scores, null = scores - auc["activation"], null - perm["activation"]
        effect = scores[0]
        np.testing.assert_allclose(effect, null[0], atol=1e-12)
        low, high = np.nanquantile(scores[1:], [.025, .975])
        tails = min((null[1:] <= effect + 1e-12).sum(), (null[1:] >= effect - 1e-12).sum())
        p = min(1., 2 * (1 + tails) / len(null))
        rows.append(dict(test_id=f"king.bulk.cv.{model}.{endpoint}", feature=model, effect=effect,
                         low=low, high=high, p=p, n=frame.Donor_ID.nunique()))
    return pd.DataFrame(rows)


def compute(data_dir):
    """Build King stage estimates from the compact expression and sample tables."""
    bulk, sc = inputs(data_dir)
    screen = state_screen(sc)
    summaries = []
    for floor, g in screen.groupby("floor"):
        n, hits = g.p.count(), g.q.lt(.05).sum()
        if not ((sc[f"reference_state_tests_{floor}"] == n) & (sc[f"reference_state_hits_{floor}"] == hits)).all():
            raise ValueError(f"State screen count disagrees with the released summary at floor {floor}.")
        key = "king.sc.state_screen" + ("" if floor == 10 else f".floor{floor}")
        summaries.append(dict(test_id=key, floor=floor, effect=hits, n=n, n_scheduled=len(g)))
    return pd.concat([bulk_contrasts(bulk), platform_contrasts(bulk), design_diagnostics(bulk, sc),
                      moderated_gene_contrasts(bulk), localization(sc),
                      pd.DataFrame(summaries), cv_contrasts(bulk)], ignore_index=True)

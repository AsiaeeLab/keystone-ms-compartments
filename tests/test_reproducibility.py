"""Release checks and independent exercises of the donor- and allele-level estimators."""
import os
import sys
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ms_compartments import csf, hla, king, tcr, tcr_extended, verification

DATA = Path(os.environ.get("MSC_DATA_DIR") or os.environ.get("DATA_DIR") or ROOT / "data")
RESULTS = Path(os.environ.get("MSC_RESULTS_DIR") or os.environ.get("RESULTS_DIR") or ROOT / "results")
FIG = Path(os.environ.get("MSC_FIG_DIR") or os.environ.get("FIG_DIR") or ROOT / "figures")
TITLE = "Compartmentalized immune checkpoints separating Epstein-Barr virus from multiple sclerosis"
AUTHORS = "Amir Asiaee, Elizabeth J. Phillips, and Simon A. Mallal"
LOAD = ROOT / "scripts/00_download_public_data.py"


@pytest.fixture(scope="module")
def ledger():
    return pd.read_table(DATA / "reference_headline_ledger.tsv", float_precision="round_trip", low_memory=False)


@pytest.fixture(scope="module")
def estimates():
    return pd.concat([module.compute(DATA) for module in (king, csf, tcr, tcr_extended, hla)], ignore_index=True)


def test_manifest():
    subprocess.run([sys.executable, "-B", str(LOAD), "--check-only", "--data-dir", str(DATA)], check=True)


def test_source_provenance():
    tables = json.loads((DATA / "data_manifest_sha256.json").read_text())["tables"]
    for entry in tables.values():
        assert entry["source_studies"] and entry["source_artifacts"]
        for source in entry["source_artifacts"]:
            assert re.fullmatch(r"[0-9a-f]{64}", source["sha256"])
            assert not Path(source["name"]).is_absolute() and ".." not in Path(source["name"]).parts


def test_loader_detects_one_changed_byte(tmp_path):
    folder = tmp_path / "data"
    shutil.copytree(DATA, folder)
    table = folder / "csf_blood_niche_donors.tsv"
    with table.open("r+b") as stream:
        stream.write(b"X")
    result = subprocess.run([sys.executable, "-B", str(LOAD), "--data-dir", str(folder), "--check-only"],
                            capture_output=True, text=True)
    assert result.returncode != 0 and table.name in result.stderr


def test_public_listing_is_offline_by_default(tmp_path):
    env = dict(os.environ, AUTO_DOWNLOAD_PUBLIC_DATA="0")
    raw = tmp_path / "raw"
    res = subprocess.run([sys.executable, "-B", str(LOAD), "--download-raw", "--raw-dir", str(raw)],
                         env=env, capture_output=True, text=True, check=True)
    assert "zenodo.org" in res.stdout and "finngen-public" in res.stdout and "ncbi.nlm.nih.gov" in res.stdout
    assert not raw.exists()


def test_no_workstation_paths():
    forbidden = re.compile(b"/home/" + b"amir|/dat" + b"a[1-4]")
    assert not [p for p in ROOT.rglob("*") if p.is_file() and forbidden.search(p.read_bytes())]


def test_no_interpreter_artifacts():
    assert not [p for p in ROOT.rglob("*") if p.name in {"__pycache__", ".pytest_cache"} or p.suffix == ".pyc"]


def test_release_size():
    paths = [ROOT, *ROOT.rglob("*")]
    assert sum(i.stat().st_size for i in paths if i.is_file()) < 28_000_000
    assert sum(i.stat().st_blocks * 512 for i in paths) < 28_000_000
    assert sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file()) < 5_000_000


def test_title_and_authors():
    nbs = sorted((ROOT / "notebooks").glob("*.Rmd"))
    assert len(nbs) == 6 and TITLE in (ROOT / "README.md").read_text() and AUTHORS in (ROOT / "LICENSE").read_text()
    for nb in nbs:
        header = nb.read_text().split("---", 2)[1]
        assert f'title: "{TITLE}"' in header and f'author: "{AUTHORS}"' in header


class AssetInventory(HTMLParser):
    def __init__(self):
        super().__init__()
        self.assets = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in {"img", "script", "iframe", "source"} and a.get("src"):
            self.assets.append(a["src"])
        if tag == "link" and a.get("rel") == "stylesheet":
            self.assets.append(a["href"])
        if tag == "a" and a.get("href"):
            self.links.append(a["href"])


def test_six_self_contained_reports():
    reports = list((ROOT / "notebooks").glob("*.html"))
    assert len(reports) == 6
    for page in reports:
        s = page.read_text()
        assert 10_000 < page.stat().st_size < 2_500_000
        assert not re.search(r"Traceback \(most recent call last\)|Quitting from lines|Execution halted|Error in [^<\n]+:", s)
        prose = " ".join(s.split())
        assert "What do we see?" in prose and "Decision point" in prose and "<!-- INTERPRET" not in s
        h = AssetInventory()
        h.feed(s)
        assert h.assets and all(src.startswith("data:") for src in h.assets)
        for href in h.links:
            target = href.split("#", 1)[0]
            if target.endswith((".html", ".pdf")) and "://" not in target:
                assert (page.parent / target).is_file(), (page.name, href)


def test_figure_hashes():
    hashes = json.loads((FIG / "sha256.json").read_text())
    assert len(hashes) == 8 and set(hashes) == {p.name for p in FIG.glob("*.pdf")}
    for name, token in hashes.items():
        assert hashlib.sha256((FIG / name).read_bytes()).hexdigest() == token


@pytest.mark.parametrize("pillar", range(1, 6))
def test_independent_ledger_recomputation(ledger, estimates, pillar):
    target = ledger[ledger.claim_number.eq(pillar)].set_index("test_id", verify_integrity=True)
    actual = estimates.set_index("test_id", verify_integrity=True).loc[target.index]
    np.testing.assert_array_equal(actual.n, target.n)
    for col in ("effect", "low", "high", "p"):
        np.testing.assert_allclose(actual[col], target[col], rtol=0, atol=1e-4, equal_nan=True)


def test_primary_components(ledger, estimates):
    rows = verification.check_primary(ledger, estimates)
    assert len(rows) == 25
    assert sum("effect_munster" in r["values"] and "effect_ucsf" in r["values"] for r in rows) == 2


def test_bh_from_live_tests(ledger, estimates):
    stats = estimates.set_index("test_id").loc[ledger.test_id]
    q = verification.pooled_bh(ledger, pd.Series(stats.p.to_numpy(), index=ledger.index))
    assert q.count() == 833 and (q < .05).sum() == 136 and len(q) == 853
    np.testing.assert_allclose(q, ledger.q_cross_stage, rtol=0, atol=1e-10, equal_nan=True)


def test_primary_failure_is_detected(ledger, estimates):
    tampered = estimates.copy()
    key = ledger.loc[ledger.primary, "test_id"].iloc[0]
    tampered.loc[tampered.test_id.eq(key), "effect"] += .001
    with pytest.raises(AssertionError, match=re.escape(key)):
        verification.check_primary(ledger, tampered)


def test_sign_flip_exact_tail_and_ties():
    tied = np.array([-1, -2, 3, 2, 3, 3, 4, 4], dtype=float)
    assert king.exact_sign_flip(tied) == king.exact_sign_flip(tied * 2**-26) == 18/256
    assert king.exact_sign_flip(np.ones(18)) == 2 / 2**18
    assert king.exact_sign_flip([0, 0, 0]) == 1
    assert king.exact_sign_flip([1e-20, 2e-20, 3e-20]) == .25
    np.testing.assert_allclose(king.exact_sign_flip([1., 2., 3.]), .25)


def test_clusters_receive_equal_total_weight():
    ids = ["a", "a", "b", "c", "d", "d"]
    y = [1., 3., 4., 1., 6., 8.]
    result = king.donor_wls(np.ones((6, 1)), y, ids, [1]).iloc[0]
    means = np.array([2., 4., 1., 7.])
    assert result.n == 4 and result.effect == pytest.approx(means.mean())
    from scipy.stats import t as student
    half = student.ppf(.975, 3) * means.std(ddof=1) / 2
    assert result.high - result.effect == pytest.approx(half)


def test_stratification_preserves_cohort_membership():
    d = pd.DataFrame(dict(cohort=["A"]*4+["B"]*4, donor=list("abcdefgh"), value=[0.]*4+[50.]*4,
                          group=["MS", "MS", "Control", "Control"]*2))
    row = csf.stratified_permutation(d)
    assert row["effect"] == 0 and row["p"] == 1 and row["allocations"] == 36


def test_marker_panels():
    assert csf.BORDER == "GZMK GZMH GZMA CXCR6 CXCR3 ITGA4 CD27 PDCD1 TIGIT LAG3 TOX EOMES IFNG CCL4 CCL5 HLA-DRA CD74 NKG7".split()
    assert csf.VASCULAR == "GZMB PRF1 GNLY FGFBP2 CX3CR1 S1PR1 S1PR5 KLF2 SELL CCR7".split()
    for key, panel in [("cdc", ["CLEC9A","CD1C"]), ("border_macrophage", ["TREM2","APOE","C1QA"]), ("monocyte", ["FCN1","S100A8"])]:
        assert csf.SUBTYPES[key] == panel


def test_reference_cell_compatibility():
    cells, counts = tcr.hla_screen(tcr.load(DATA))
    assert counts.to_dict() == {"CSF": 3198, "PB": 11921}
    assert cells.compatible.all() and cells.donor.value_counts().to_dict() == {"CIS22": 2, "MS10": 2, "HC3": 1}


def test_hla_difference_and_deletion():
    rows = hla.compute(DATA).set_index("test_id")
    r = rows.loc["r5.rank.II.matched.EBNA1.VCA_p18"]
    np.testing.assert_allclose([r.effect,r.low,r.high], [-.995,-1.480,-.510], atol=.0005, rtol=0)
    assert -2 <= r.low < -1 < r.high <= 2
    assert rows.at["r5.model.FinnGen.EBNA1_minus_ZEBRA.drop_DQB1*06:02.nested_F", "effect"] == pytest.approx(.013154, abs=.00001)


def test_saved_receipt_and_fresh_verification(tmp_path):
    derived = RESULTS / "derived"
    for name in ["step01_qc_summary.tsv", *verification.STAGES]:
        shutil.copyfile(derived / name, tmp_path / name)
    fresh = verification.verify(DATA, tmp_path, hla.compute(DATA))
    assert fresh == json.loads((derived / "step05_verification_receipt.json").read_text())
    assert fresh["recomputed_rows"] == 853 and fresh["primary_count"] == 25 and fresh["passed"]


def test_public_retrieval_verifies_and_retries_atomically(tmp_path):
    spec = importlib.util.spec_from_file_location("public_loader", LOAD)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    public = tmp_path / "source"
    public.write_bytes(b"small public data test")
    metadata = dict(file="cohort/example", source=public.as_uri(),
                    bytes=public.stat().st_size, sha256=loader.sha256(public))
    bad = dict(metadata, sha256="0" * 64)
    dest = tmp_path / "downloads"
    with pytest.raises(ValueError, match="checksum"):
        loader.fetch(bad, dest)
    target = dest / metadata["file"]
    assert not target.exists() and not list(dest.rglob(".download-*"))
    loader.fetch(metadata, dest)
    assert target.read_bytes() == b"small public data test"
    public.unlink()
    loader.fetch(metadata, dest)  # cached valid source needs no network


def test_cd4_expansion_comparators(ledger, estimates):
    cd4 = estimates[estimates.lineage.eq("CD4") & estimates.design.eq("equal_depth")]
    for feature, within, difference in [("Gini", .03231, .0371), ("cell_fraction_ge2", 5.44234, 4.87)]:
        subset = cd4[cd4.feature.eq(feature)].set_index("population")
        assert subset.at["within_MS", "n"] == 13
        assert subset.at["within_MS", "effect"] == pytest.approx(within, abs=.0001)
        assert subset.at["MS_minus_control", "n"] == 18
        assert subset.at["MS_minus_control", "effect"] == pytest.approx(difference, abs=.005)
        assert subset.at["MS_minus_control", "low"] < 0 < subset.at["MS_minus_control", "high"]


def test_primary_selection_is_pinned(ledger, estimates):
    altered = ledger.copy()
    old = altered.test_id.eq("king.bulk.A.COSTIM")
    new = altered.test_id.eq("king.bulk.A.ICOSLG")
    altered.loc[new, "primary_label"] = altered.loc[old, "primary_label"].item()
    altered.loc[new, "primary"] = True
    altered.loc[old, "primary"] = False
    with pytest.raises(AssertionError):
        verification.check_primary(altered, estimates)


def test_changed_linked_subset_cannot_receive_a_receipt(tmp_path):
    derived = RESULTS / "derived"
    for name in ["step01_qc_summary.tsv", *verification.STAGES]:
        shutil.copyfile(derived / name, tmp_path / name)
    shutil.copyfile(derived / "step05_verification_receipt.json", tmp_path / "step05_verification_receipt.json")
    path = tmp_path / "step03_csf_niche_contrasts.tsv"
    d = pd.read_table(path, float_precision="round_trip")
    mask = d.test_id.eq("CSF|GEX_linked|CD4|Gini|MS_minus_control")
    assert mask.sum() == 1
    d.loc[mask, "effect"] = .50
    d.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="does not match"):
        verification.load_current_receipt(DATA, tmp_path)
    with pytest.raises(AssertionError):
        verification.verify(DATA, tmp_path, hla.compute(DATA))
    assert not (tmp_path / "step05_verification_receipt.json").exists()

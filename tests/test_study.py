import numpy as np
import pandas as pd

from duet.study.analyze import CSI_FACTORS, add_csi, analyze


def _questionnaire(path, n=5, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        p = f"P{i + 1:02d}"
        codes = dict(zip(["personal", "base", "other"], rng.permutation(["A", "B", "C"])))
        guess = codes["personal"] if i < 4 else codes["base"]  # 4 of 5 recognise themselves
        for order, cond in enumerate(["base", "personal", "other"]):
            row = {"participant": p, "jam_order": order + 1, "partner_code": codes[cond], "condition": cond, "mode": "callresponse",
                   "enjoyment": int(rng.integers(3, 8)), "felt_like_me": 6 if cond == "personal" else 2,
                   "amusement": int(rng.integers(1, 8)), "discomfort": int(rng.integers(1, 8)),
                   "guessed_self": guess, "guess_confidence": 5}
            for f in CSI_FACTORS:
                row[f"csi_{f}_1"] = int(rng.integers(0, 11))
                row[f"csi_{f}_2"] = int(rng.integers(0, 11))
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_csi_formula():
    df = pd.DataFrame([{f"csi_{f}_{i}": 10 for f in CSI_FACTORS for i in (1, 2)}])
    assert add_csi(df)["csi"].iloc[0] == 100.0
    w = {f"csi_w_{f}": wv for f, wv in zip(CSI_FACTORS, [5, 4, 3, 2, 1, 0])}
    df2 = pd.DataFrame([{**{f"csi_{f}_{i}": 5 for f in CSI_FACTORS for i in (1, 2)}, **w}])
    assert add_csi(df2)["csi"].iloc[0] == 50.0


def test_analyze_outputs(tmp_path):
    csv = tmp_path / "q.csv"
    _questionnaire(csv)
    res = analyze(csv, tmp_path / "study")
    rs = res["recognition_summary"]
    assert rs["n"] == 5 and rs["correct"] == 4 and abs(rs["chance"] - 1 / 3) < 1e-9
    assert 0 < rs["p_binomial_greater"] < 0.1
    d = res["descriptives"]
    felt = d[(d.item == "felt_like_me")].set_index("condition")["mean"]
    assert felt["personal"] == 6 and felt["base"] == 2
    t = res["tests"]
    assert ((t.item == "felt_like_me") & (t.test == "wilcoxon personal vs base")).any()
    assert (t.test == "friedman").any()
    for f in ("descriptives.csv", "recognition.csv", "tests.csv", "items.png", "csi.png"):
        assert (tmp_path / "study" / f).exists()

from pathlib import Path

from fcverif.report import run

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "verif_08002_ifs.csv"


def test_report_runs_end_to_end(tmp_path):
    res = run(SAMPLE, tmp_path, units="mm")
    assert (tmp_path / "report.md").exists()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 5
    cont = res["continuous"]
    assert set(cont.index) == {"model", "persistence", "climatology"}

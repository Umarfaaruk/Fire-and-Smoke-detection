import pytest

from fire_smoke.errors import FireSmokeError
from fire_smoke.plots import plot_history, read_history

HEADER = "epoch, metrics/precision(B), metrics/recall(B), metrics/mAP50-95(B)\n"


def test_history_and_plot(tmp_path):
    (tmp_path / "results.csv").write_text(HEADER + "1,0.5,0.5,0.2\n2,0,0,0.3\n")
    history = read_history(tmp_path / "results.csv")
    assert history["F1 score"] == [0.5, 0.0]
    assert history["mAP50-95"] == [0.2, 0.3]
    assert plot_history(tmp_path).stat().st_size > 0


@pytest.mark.parametrize("content", [HEADER, "a,b\n1,2\n", None])
def test_bad_results_file(tmp_path, content):
    if content is not None:
        (tmp_path / "results.csv").write_text(content)
    with pytest.raises(FireSmokeError):
        read_history(tmp_path / "results.csv")

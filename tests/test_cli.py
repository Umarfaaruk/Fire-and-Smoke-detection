import pytest

from fire_smoke.cli import main


def test_sms_without_settings_fails_before_loading_the_model(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    for name in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "a.jpg").touch()
    assert main(["detect", "--weights", "best.pt", "--source", "a.jpg", "--sms"]) == 1
    assert "TWILIO_ACCOUNT_SID" in capsys.readouterr().err


def test_missing_dataset(tmp_path, capsys):
    assert main(["train", "--data", str(tmp_path / "data.yaml")]) == 1
    assert "Dataset file not found" in capsys.readouterr().err


def test_rejects_bad_confidence():
    with pytest.raises(SystemExit):
        main(["detect", "--weights", "best.pt", "--source", "a.jpg", "--conf", "40"])

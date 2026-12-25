import pytest
from pydantic import ValidationError

from thaman.env import Env


def read(monkeypatch: pytest.MonkeyPatch, **values: str) -> Env:
    for name in ("ENV", "DATABASE_URL", "SECRET_KEY", "SCIENCE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return Env(_env_file=None)


REMOTE = "postgresql://u:p@db.example.com/thaman"
SECRET = "k" * 40


def test_production_needs_a_real_secret_and_a_database(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError, match="SECRET_KEY"):
        read(monkeypatch, ENV="production", DATABASE_URL=REMOTE)
    with pytest.raises(ValidationError, match="DATABASE_URL"):
        read(monkeypatch, ENV="production", SECRET_KEY=SECRET)
    assert read(monkeypatch, ENV="production", SECRET_KEY=SECRET, DATABASE_URL=REMOTE).is_production


def test_an_unreadable_setting_never_means_development(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        read(monkeypatch, ENV="prod")
    with pytest.raises(ValidationError):
        read(monkeypatch, SCIENCE="perhaps")
    with pytest.raises(ValidationError, match="set ENV"):
        read(monkeypatch, DATABASE_URL=REMOTE)

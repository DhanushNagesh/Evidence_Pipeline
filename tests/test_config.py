import re

import pytest
from pydantic import ValidationError

from evidence.config import PROJECT_ROOT, Settings

ENV_KEYS = ["DATABASE_URL", "GEMINI_API_KEY", "NCBI_API_KEY", "NCBI_EMAIL", "PHASE_BUDGET_USD"]


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_reads_env_file_and_ignores_unrelated_keys(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "POSTGRES_USER=evidence\n"
        "DATABASE_URL=postgresql://u:p@127.0.0.1:5433/db\n"
        "GEMINI_API_KEY=abc123\n"
        "PHASE_BUDGET_USD=10\n"
    )
    s = Settings(_env_file=env)
    assert s.database_url == "postgresql://u:p@127.0.0.1:5433/db"
    assert s.gemini_api_key.get_secret_value() == "abc123"
    assert s.phase_budget_usd == 10.0
    assert s.ncbi_api_key is None


def test_api_keys_do_not_leak_into_repr(tmp_path):
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=abc123\nNCBI_API_KEY=xyz789\n")
    s = Settings(_env_file=env)
    assert "abc123" not in repr(s)
    assert "xyz789" not in repr(s)


def test_budget_defaults_to_25_and_must_be_positive():
    assert Settings(_env_file=None).phase_budget_usd == 25.0
    with pytest.raises(ValidationError):
        Settings(_env_file=None, phase_budget_usd=0)


def test_env_example_lists_every_setting():
    text = (PROJECT_ROOT / ".env.example").read_text()
    keys = set(re.findall(r"^([A-Z_]+)=", text, flags=re.MULTILINE))
    expected = {name.upper() for name in Settings.model_fields}
    assert expected <= keys, f".env.example is missing {sorted(expected - keys)}"

import pytest

from app.config import Settings
from app.errors import ConfigError
from app.openrouter import OpenRouterClient
from scripts.check_models import main as check_models_main


@pytest.mark.parametrize("raw", ["", "   ", '""', "''", ' " " '])
def test_config_missing_key_raises_before_any_call(raw, fake_sdk, tmp_path):
    s = Settings(_env_file=None, openrouter_api_key=raw, data_dir=tmp_path)
    with pytest.raises(ConfigError) as exc:
        OpenRouterClient(s, sdk_client=fake_sdk)
    assert "OPENROUTER_API_KEY" in exc.value.message
    assert "rag" in exc.value.fix and ".env" in exc.value.fix
    assert fake_sdk.calls == []


def test_key_whitespace_and_quotes_are_stripped(tmp_path):
    s = Settings(_env_file=None, openrouter_api_key='  "sk-or-abc"  \n', data_dir=tmp_path)
    assert s.openrouter_api_key == "sk-or-abc"


def test_blank_optional_settings_become_none(tmp_path):
    s = Settings(_env_file=None, embed_dimensions="", min_score="  ", data_dir=tmp_path)
    assert s.embed_dimensions is None and s.min_score is None


def test_relative_data_dir_resolves_under_rag(tmp_path):
    s = Settings(_env_file=None, data_dir="./data")
    assert s.data_dir.is_absolute() and s.data_dir.parent.name == "rag"


def test_fallback_models_parsed(tmp_path):
    s = Settings(_env_file=None, vision_fallback_models=" a/b:free, ,c/d:free ", data_dir=tmp_path)
    assert s.fallback_models == ["a/b:free", "c/d:free"]


def test_check_models_missing_key_exits_cleanly(tmp_path, capsys):
    s = Settings(_env_file=None, openrouter_api_key="", data_dir=tmp_path)
    code = check_models_main(["--skip-db"], settings=s)
    err = capsys.readouterr().err
    assert code == 2
    assert "OPENROUTER_API_KEY" in err and "Traceback" not in err

from settings import setting


def test_file_value_used():
    assert setting("risk", "dd_kill", env="DD_KILL_UNSET_FOR_TEST") == 0.15


def test_env_overrides_file_with_type(monkeypatch):
    monkeypatch.setenv("DD_KILL", "0.2")
    assert setting("risk", "dd_kill", env="DD_KILL", default=0.15) == 0.2


def test_default_when_missing():
    assert setting("nope", "nothing", default=7) == 7

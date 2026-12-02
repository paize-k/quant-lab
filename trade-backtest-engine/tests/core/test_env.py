from quant_lab.core.env import find_env_file, load_env, parse_env


def test_parse_env_handles_comments_quotes_and_export():
    text = "# comment\n\nexport A=1\nB = 'two words'\nC=\"x#y\"\nD=val # note\nE=\nnot a line\n"
    assert parse_env(text) == {"A": "1", "B": "two words", "C": "x#y", "D": "val", "E": ""}


def test_load_env_fills_missing_but_never_overrides(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("﻿QL_T_NEW=abc\nQL_T_SET=from_file\nQL_T_EMPTY=\n", encoding="utf-8")
    monkeypatch.setenv("QL_T_NEW", "")  # empty counts as unset; monkeypatch restores it after
    monkeypatch.delenv("QL_T_EMPTY", raising=False)
    monkeypatch.setenv("QL_T_SET", "from_terminal")
    assert load_env(env) == env
    import os
    assert os.environ["QL_T_NEW"] == "abc"
    assert os.environ["QL_T_SET"] == "from_terminal"
    assert "QL_T_EMPTY" not in os.environ


def test_find_env_file_walks_up_from_cwd(tmp_path):
    (tmp_path / ".env").write_text("X=1\n")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert find_env_file(nested) == tmp_path / ".env"

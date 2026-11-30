import pytest


@pytest.fixture(autouse=True)
def _data_in_tmp(tmp_path, monkeypatch):
    """Point store.data_dir() at the test's tmp_path in every test. The repo's data/ holds the frozen
    real pools, and no test may write there."""
    monkeypatch.setenv("CHATCLS_DATA", str(tmp_path))

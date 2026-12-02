import pytest

from helpers import use_batching


@pytest.fixture(autouse=True)
def _data_in_tmp(tmp_path, monkeypatch):
    """Point store.data_dir() at the test's tmp_path in every test. The repo's data/ holds the frozen
    real pools, and no test may write there."""
    monkeypatch.setenv("CHATCLS_DATA", str(tmp_path))


@pytest.fixture(autouse=True)
def _reports_in_tmp(tmp_path_factory, monkeypatch):
    """Point store.reports_dir() at a folder of its own in every test. The repo's reports/ holds the committed
    reports, each version's record, and no test may write there or read a record from it."""
    monkeypatch.setenv("CHATCLS_REPORTS", str(tmp_path_factory.mktemp("reports")))


@pytest.fixture(autouse=True)
def _batching_as_tested(tmp_path_factory, monkeypatch):
    """Point $CHATCLS_BATCHING at helpers.BATCHING in every test, in a folder of its own so that the data
    dir holds only what the code wrote. A test that needs other sizes writes its own file."""
    use_batching(tmp_path_factory.mktemp("config") / "batching.json", monkeypatch)

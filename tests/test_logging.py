import pytest
from loguru import logger

from nexusai.config import Settings
from nexusai.main import configure_logging


def crash(question):
    raise RuntimeError("crash")


@pytest.mark.parametrize(
    ("environment", "visible"), [("production", False), ("local", True)]
)
def test_variable_values_in_error_logs(capsys, environment, visible):
    older_output = []
    logger.add(older_output.append)
    configure_logging(Settings(_env_file=None, environment=environment))
    question = "hello this confidential"

    try:
        crash(question)
    except RuntimeError:
        logger.exception("Something failed")

    output = capsys.readouterr().err
    assert "RuntimeError: crash" in output
    assert ("hello this confidential" in output) is visible
    assert older_output == []

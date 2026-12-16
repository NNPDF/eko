from click.testing import CliRunner

from eko.io.runcards import OperatorCard
from ekobox import cards
from ekobox.cli import command


def test_run():
    runner = CliRunner()
    result = runner.invoke(command, ["runcards", "-h"])
    assert "Manage EKO runcards." in result.output


def test_runcards_example(tmp_path):
    runner = CliRunner()
    result = runner.invoke(command, ["runcards", "example", "-d", str(tmp_path)])
    assert result.exit_code == 0
    operator = OperatorCard.from_dict(cards.load(tmp_path / "operator.yaml"))
    assert len(operator.mugrid) == 1

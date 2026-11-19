import subprocess
import sys

# runs in a fresh interpreter, since other tests have already imported torch
NO_TORCH = """
import sys
from typer.testing import CliRunner
from lyrics_aligner import cli


class Server:
    server_port = 0

    def serve_forever(self):
        raise KeyboardInterrupt


cli.Dataset = lambda: None
cli.make_server = lambda ds, port: Server()
runner = CliRunner()
for args in [["--help"], ["align", "--help"], ["inspect", "--no-open"]]:
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, (args, result.output)
heavy = {"torch", "torchaudio", "transformers"} & set(sys.modules)
assert not heavy, heavy
"""


def test_help_and_inspect_skip_torch() -> None:
    subprocess.run([sys.executable, "-c", NO_TORCH], check=True)

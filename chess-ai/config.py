import os
from pathlib import Path


# On your laptop it uses the Windows path.
# On the server, Docker sets the STOCKFISH_PATH environment variable instead.
STOCKFISH_PATH = os.getenv(
    "STOCKFISH_PATH",
    str(
        Path(__file__).resolve().parent
        / "engine"
        / "stockfish"
        / "stockfish-windows-x86-64-universal.exe"
    ),
)
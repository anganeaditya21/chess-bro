import os

# On your laptop it uses the Windows path.
# On the server, Docker sets the STOCKFISH_PATH environment variable instead.
STOCKFISH_PATH = os.getenv(
    "STOCKFISH_PATH",
    r"C:\chess-bro\chess-ai\engines\stockfish\stockfish\stockfish-windows-x86-64-universal.exe",
)
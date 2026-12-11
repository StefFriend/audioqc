"""PyInstaller entry point for the AudioQC command line tool."""
import sys

from audioqc.cli import main

if __name__ == "__main__":
    sys.exit(main())

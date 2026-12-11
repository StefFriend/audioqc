"""PyInstaller entry point for the AudioQC desktop app."""
import sys

from audioqc.gui import main

if __name__ == "__main__":
    sys.exit(main())

"""
Start the Photo Studio Streamlit application.

Visual Studio / Visual Studio Code can run or debug this file like any normal
Python script (press F5).  It is equivalent to running:

    python -m streamlit run streamlit_app.py

from the project folder and lets Streamlit open the app in your browser.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def main() -> int:
    # Run from the project folder so .streamlit/config.toml and the input/
    # sample image are always found, even when the IDE starts elsewhere.
    # Any extra arguments (for example --server.port 8502) are passed through
    # to "streamlit run".
    os.chdir(BASE_DIR)
    sys.argv = ["streamlit", "run", "streamlit_app.py", *sys.argv[1:]]

    try:
        from streamlit.web import cli as streamlit_cli
    except ImportError:
        print(
            "Streamlit is not installed.\n"
            "Open a terminal in the project folder and run:\n"
            "    python -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    return streamlit_cli.main()


if __name__ == "__main__":
    raise SystemExit(main())

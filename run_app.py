"""Entry script for running the Streamlit dashboard from the project root."""

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["STREAMLIT_SERVER_HEADLESS"] = "true"

if __name__ == "__main__":
    from streamlit.web import cli as stcli
    sys.argv = [sys.argv[0], "run", "streamlit_app/app.py"]
    sys.exit(stcli.main())

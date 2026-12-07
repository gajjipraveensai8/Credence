from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os
from streamlit.web import cli as stcli

if __name__ == "__main__":
    os.chdir(ROOT)
    sys.argv = ["streamlit", "run", str(ROOT / "dashboard" / "Home.py")]
    raise SystemExit(stcli.main())

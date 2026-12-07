from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os
import uvicorn

if __name__ == "__main__":
    os.chdir(ROOT)
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

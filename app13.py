"""실행 전용. Spyder의 외부 터미널 또는 streamlit run app13.py 사용."""

from pathlib import Path
import subprocess
import sys

from streamlit.runtime.scriptrunner import get_script_run_ctx

if __name__ == "__main__":
    if get_script_run_ctx(suppress_warning=True) is None:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())],
            check=True,
        )
    else:
        from project13 import run

        run()

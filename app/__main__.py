"""Run the application with ``python -m app``.

Equivalent to ``python -m streamlit run app/main.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    entry = Path(__file__).resolve().parent / "main.py"
    try:
        from streamlit.web import cli as stcli
    except Exception:  # pragma: no cover - dependency guard
        print("Streamlit is not installed. Run: python -m pip install -r requirements.txt")
        raise SystemExit(1) from None

    sys.argv = ["streamlit", "run", str(entry)]
    raise SystemExit(stcli.main())


if __name__ == "__main__":
    main()

import os
import sys
from pathlib import Path

os.environ["GROQ_API_KEY"] = ""
os.environ["OPENAI_API_KEY"] = ""
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

UI = str(ROOT / "src" / "ui.py")


def _click(at, label):
    [b for b in at.button if label in b.label][0].click().run(timeout=60)


def test_ui_full_flow_all_pages():
    at = AppTest.from_file(UI, default_timeout=60).run()
    assert not at.exception
    at.selectbox[0].select("high_temp").run(timeout=60)
    _click(at, "Run agent")
    assert not at.exception
    for page in ["Agent Investigation", "Incident Resolution", "Shipment Monitoring", "Audit & Logs", "Dashboard"]:
        at.sidebar.radio[0].set_value(page).run(timeout=60)
        assert not at.exception, page
        if page == "Agent Investigation":
            _click(at, "Approve")
            assert not at.exception
    at.sidebar.radio[0].set_value("Incident Resolution").run(timeout=60)
    assert any("RESOLVED" in s.value or "ESCALATED" in s.value for s in at.subheader)

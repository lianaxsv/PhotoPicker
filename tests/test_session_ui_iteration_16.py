from pathlib import Path
from streamlit.testing.v1 import AppTest

def test_three_workspaces_and_finalists():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=100).run()
    assert not app.exception
    assert [t.label for t in app.tabs]==["Photo Check","Best Shot","Enhancement Studio"]
    assert len(app.multiselect[0].value)==3
    app.multiselect[0].set_value(app.multiselect[0].value[:2]).run()
    assert not app.exception
    assert len(app.multiselect[0].value)==2

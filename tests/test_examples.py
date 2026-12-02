"""Guards on the committed example notebook (no notebook tooling needed to run them)."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "examples" / "pricing_tour.ipynb"


def load_builder():
    spec = importlib.util.spec_from_file_location(
        "build_pricing_tour", ROOT / "examples" / "build_pricing_tour.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def notebook_cells():
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    return [(c["cell_type"], "".join(c["source"])) for c in cells], cells


def test_notebook_has_no_errors_or_warnings():
    _, cells = notebook_cells()
    for cell in cells:
        for output in cell.get("outputs", []):
            assert output["output_type"] != "error", output
            if output["output_type"] == "stream" and output["name"] == "stderr":
                assert "Warning" not in "".join(output["text"]), output


def test_every_code_cell_was_executed():
    _, cells = notebook_cells()
    for cell in cells:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is not None


def test_notebook_matches_builder():
    sources, _ = notebook_cells()
    assert sources == load_builder().build_cells(), (
        "examples/pricing_tour.ipynb is out of date: run `python examples/build_pricing_tour.py`"
    )


def test_figures_exist():
    for name in (
        "mc_convergence",
        "scheme_orders",
        "pde_convergence",
        "heston_smile",
        "cev_regimes",
        "barrier_distance",
    ):
        assert (ROOT / "docs" / "images" / f"{name}.png").is_file(), name


def test_readme_scheme_orders_match_notebook():
    # The README quotes the measured convergence orders; they must be the notebook's numbers.
    import re

    _, cells = notebook_cells()
    printed = "".join(
        "".join(o.get("text", ""))
        for c in cells
        if c["cell_type"] == "code"
        for o in c.get("outputs", [])
        if o["output_type"] == "stream"
    )
    orders = re.findall(r"^\w+ (?:strong|weak) order: ([0-9.]+)$", printed, re.M)
    readme = (ROOT / "README.md").read_text()
    quoted = re.findall(r"measured ([0-9.]+)", readme)
    assert quoted, "README quotes no measured orders"
    assert sorted(quoted) == sorted(orders), (quoted, orders)

import pytest

from tools.nbbuild import BANNER, Cell, contract_violations, parse_percent, to_ipynb

SAMPLE = '''# header comment before the first marker is ignored
# %%
import mlflow
mlflow.set_experiment("exp_ds_credit_risk")

# %% [markdown]
# ## Heading
#
# body text

# %% tags=["parameters"]
x = 1
'''


def test_parse_percent_roundtrip_tags():
    cells = parse_percent(SAMPLE)
    assert [c.kind for c in cells] == ["code", "markdown", "code"]
    assert cells[0].source == 'import mlflow\nmlflow.set_experiment("exp_ds_credit_risk")'
    assert cells[1].source == "## Heading\n\nbody text"
    assert cells[2].tags == ["parameters"] and cells[0].tags == []


def test_to_ipynb_attaches_lakehouse_and_env():
    nb = to_ipynb(
        parse_percent(SAMPLE),
        lakehouse={"default_lakehouse": "lh-id", "default_lakehouse_name": "lh_ds",
                   "default_lakehouse_workspace_id": "ws-id", "known_lakehouses": [{"id": "lh-id"}]},
        environment={"environmentId": "env-id", "workspaceId": "ws-id"},
    )
    deps = nb["metadata"]["dependencies"]
    assert deps["lakehouse"]["default_lakehouse_name"] == "lh_ds"
    assert deps["environment"]["environmentId"] == "env-id"
    assert nb["metadata"]["kernel_info"]["name"] == "synapse_pyspark"
    assert nb["nbformat"] == 4 and len(nb["cells"]) == 3
    assert nb["cells"][2]["metadata"]["tags"] == ["parameters"]
    assert nb["cells"][1]["cell_type"] == "markdown" and nb["cells"][1]["source"][0] == "## Heading\n"


def _md(words: int = 100, head: str = "Section") -> Cell:
    return Cell("markdown", f"### {head}\n" + " ".join(["word"] * words), [])


def valid_live_cells() -> list[Cell]:
    return [
        Cell("code", 'import mlflow\nmlflow.set_experiment("exp_ds_credit_risk")', []),
        Cell("markdown", f"> **{BANNER}**", []),
        _md(100, "Where this fits"),
        _md(100, "The question"),
        _md(100, "Live path"),
        Cell("markdown", "> **Presenter cue** say this.", []),
        Cell("code", "x = 1", ["parameters"]),
        _md(100, "Going deeper (not run live)"),
        Cell("markdown", "check", []),
        Cell("code", "assert True", ["checkpoint"]),
        Cell("markdown", "**Best practice shown:** seeds. **Next:** nb_ds_02", []),
    ]


LIVE = "nb_ds_01_spark_ml"


def test_valid_live_notebook_has_no_violations():
    assert contract_violations(valid_live_cells(), LIVE) == []


def test_rule_1_first_cell_must_be_code_with_set_experiment():
    cells = valid_live_cells()
    cells[0] = Cell("code", "import mlflow", [])
    assert any(v.startswith("rule 1") for v in contract_violations(cells, LIVE))
    cells[0] = Cell("markdown", "text", [])
    assert any(v.startswith("rule 1") for v in contract_violations(cells, LIVE))


def test_rule_2_banner_in_second_cell():
    cells = valid_live_cells()
    cells[1] = Cell("markdown", "no banner", [])
    assert any(v.startswith("rule 2") for v in contract_violations(cells, LIVE))


@pytest.mark.parametrize("phrase", ["Where this fits", "The question", "Live path", "Going deeper (not run live)"])
def test_rule_3_required_headings(phrase):
    cells = [c for c in valid_live_cells() if phrase not in c.source]
    assert any(v.startswith("rule 3") and phrase in v for v in contract_violations(cells, LIVE))


def test_rule_4_markdown_before_every_code_cell():
    cells = valid_live_cells()
    cells.insert(7, Cell("code", "y = 2", []))
    assert any(v.startswith("rule 4") for v in contract_violations(cells, LIVE))


def test_rule_5_presenter_cue_required():
    cells = [c for c in valid_live_cells() if "Presenter cue" not in c.source]
    assert any(v.startswith("rule 5") for v in contract_violations(cells, LIVE))


def test_rule_6_checkpoint_cell_required():
    cells = valid_live_cells()
    cells[9] = Cell("code", "assert True", [])
    assert any(v.startswith("rule 6") for v in contract_violations(cells, LIVE))


def test_rule_7_closing_cell():
    cells = valid_live_cells()
    cells[-1] = Cell("markdown", "bye", [])
    assert any(v.startswith("rule 7") for v in contract_violations(cells, LIVE))


@pytest.mark.parametrize(
    "snippet",
    ["%pip install x", "DefaultAzureCredential()", "abfss://x@y", "id = '0a1b2c3d-0a1b-0a1b-0a1b-0a1b2c3d4e5f'"],
)
def test_rule_8_forbidden_content(snippet):
    cells = valid_live_cells()
    cells[6] = Cell("code", snippet, ["parameters"])
    assert any(v.startswith("rule 8") for v in contract_violations(cells, LIVE))


def test_rule_9_minimum_markdown_words():
    cells = [Cell(c.kind, c.source if c.kind == "code" else c.source.split("\n")[0], c.tags) for c in valid_live_cells()]
    assert any(v.startswith("rule 9") for v in contract_violations(cells, LIVE))


def test_ops_notebooks_skip_rules_3_5_7_9():
    cells = [
        Cell("code", "x = 1", []),
        Cell("markdown", BANNER, []),
        Cell("markdown", "short", []),
        Cell("code", "y = 2", ["checkpoint"]),
    ]
    assert contract_violations(cells, "zz_verify_ds") == []


def test_prep_notebook_skips_live_only_rules():
    cells = [
        Cell("code", "x = 1", []),
        Cell("markdown", BANNER, []),
        Cell("code", "y = 2", ["checkpoint"]),
        Cell("markdown", "**Best practice shown:** seeds. **Next:** nb_ds_01_spark_ml", []),
    ]
    assert contract_violations(cells, "nb_ds_00_generate_data") == []

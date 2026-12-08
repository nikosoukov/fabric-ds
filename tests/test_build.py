import base64
import json

import pytest

from deploy.build import env_definition, notebook_definition, pipeline_definition, source_fingerprint

STATE = {"ws": "ws-1", "lh_ds": "lh-1", "env": "env-1", "nb": {"nb_ds_05_batch_scoring": "nb5-id"}}

VALID_PREP = '''# %%
x = 1

# %% [markdown]
# **SYNTHETIC DATA · for training only · no OSFI or OCA data**

# %% tags=["checkpoint"]
assert x == 1

# %% [markdown]
# **Best practice shown:** seeds. **Next:** nb_ds_01_spark_ml
'''


def _decode(part) -> str:
    return base64.b64decode(part["payload"]).decode("utf-8")


def test_env_definition_pins_runtime_and_wheel(tmp_path):
    wheel = tmp_path / "ds_helpers-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel-bytes")
    definition = env_definition(wheel, "1.3", "medium")
    parts = {p["path"]: p for p in definition["parts"]}
    assert base64.b64decode(parts["Libraries/CustomLibraries/ds_helpers-0.1.0-py3-none-any.whl"]["payload"]) == b"wheel-bytes"
    compute = _decode(parts["Setting/Sparkcompute.yml"])
    assert "runtime_version: 1.3" in compute and "executor_cores: 8" in compute
    assert "executor_cores: 4" in _decode({p["path"]: p for p in env_definition(wheel, "1.3", "small")["parts"]}["Setting/Sparkcompute.yml"])


def test_notebook_definition_embeds_lakehouse_and_env(tmp_path):
    path = tmp_path / "nb_ds_00_generate_data.py"
    path.write_text(VALID_PREP, encoding="utf-8")
    definition = notebook_definition(path, STATE)
    assert definition["format"] == "ipynb"
    nb = json.loads(_decode(definition["parts"][0]))
    deps = nb["metadata"]["dependencies"]
    assert deps["lakehouse"]["default_lakehouse"] == "lh-1" and deps["lakehouse"]["default_lakehouse_name"] == "lh_ds"
    assert deps["environment"] == {"environmentId": "env-1", "workspaceId": "ws-1"}


def test_notebook_definition_rejects_contract_violation(tmp_path):
    path = tmp_path / "nb_ds_00_generate_data.py"
    path.write_text("# %% [markdown]\n# starts with markdown\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rule 1"):
        notebook_definition(path, STATE)


def test_pipeline_activity_names_use_only_characters_fabric_accepts():
    # A "?" in an activity name makes Fabric reject the whole run at start with BadRequest, before any activity runs.
    import re

    def walk(activities):
        for activity in activities:
            yield activity
            props = activity.get("typeProperties", {})
            yield from walk(props.get("ifTrueActivities", []) + props.get("ifFalseActivities", []))

    content = json.loads(_decode(pipeline_definition(STATE)["parts"][0]))["properties"]
    bad = [a["name"] for a in walk(content["activities"]) if not re.fullmatch(r"[A-Za-z0-9_ \-]+", a["name"])]
    assert bad == [], f"activity names with characters Fabric rejects: {bad}"


def test_pipeline_definition_has_drift_branch_and_defaults():
    definition = pipeline_definition(STATE)
    content = json.loads(_decode(definition["parts"][0]))["properties"]
    names = [a["name"] for a in content["activities"]]
    assert names == ["Score loan book", "Drift failed", "Post failure alert"]
    score, drift, failure = content["activities"]
    assert score["typeProperties"]["notebookId"] == "nb5-id" and score["typeProperties"]["workspaceId"] == "ws-1"
    assert "drift_status" in drift["typeProperties"]["expression"]["value"]
    assert drift["typeProperties"]["ifTrueActivities"][0]["type"] == "Fail"
    assert failure["type"] == "Fail"
    params = content["parameters"]
    assert params["model_version"]["defaultValue"] == 2 and params["simulate_drift"]["defaultValue"] is False
    assert params["model_name"]["defaultValue"] == "ml_ds_credit_risk_pd"


def test_source_fingerprint_changes_with_source(tmp_path):
    (tmp_path / "src" / "ds_helpers").mkdir(parents=True)
    (tmp_path / "data_gen").mkdir()
    (tmp_path / "pyproject.toml").write_text("p", encoding="utf-8")
    (tmp_path / "src" / "ds_helpers" / "a.py").write_text("a = 1", encoding="utf-8")
    (tmp_path / "data_gen" / "b.py").write_text("b = 1", encoding="utf-8")
    first = source_fingerprint(tmp_path)
    assert first == source_fingerprint(tmp_path)
    (tmp_path / "src" / "ds_helpers" / "a.py").write_text("a = 2", encoding="utf-8")
    assert source_fingerprint(tmp_path) != first

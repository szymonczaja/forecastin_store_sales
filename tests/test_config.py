from pathlib import Path
import pytest
from src.config import load_config, validate_config, Config
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]

SECTION_KEYS = [
    (section, key) 
    for section, field in Config.model_fields.items()
    for key in field.annotation.model_fields
]

def test_load_config_ok(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("a: 1\n")
    assert load_config(p) == {"a": 1}


def test_load_config_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


@pytest.mark.parametrize("content, msg", [("", "empty"), ("- 1\n- 2\n", "dictionary")])
def test_load_config_invalid(tmp_path, content, msg):
    p = tmp_path / "c.yaml"
    p.write_text(content)
    with pytest.raises(ValueError, match=msg):
        load_config(p)


def test_project_config_is_valid():
    validate_config(load_config(ROOT / "configs/config.yaml"))


def test_validate_config_ok(config):
    result = validate_config(config)
    assert isinstance(result, dict) 
    assert set(result) == set(config) 
    assert isinstance(result["backtesting"]["initial_train_end"], str)


def test_missing_section(config):
    del config["hpo"]
    with pytest.raises(ValidationError, match="hpo"):
        validate_config(config)


def test_section_not_dict(config):
    config["model"] = [1]
    with pytest.raises(ValidationError, match="model"):
        validate_config(config)


@pytest.mark.parametrize("section, key", SECTION_KEYS)
def test_missing_nested_key(config, section, key):
    del config[section][key]
    with pytest.raises(ValidationError, match=f"{section}.{key}"):
        validate_config(config)


@pytest.mark.parametrize("section, key", [
    ("features", "horizon"), ("backtesting", "n_folds"), ("backtesting", "validation_days"),
    ("hpo", "n_trials"), ("hpo", "n_folds"), ("training", "early_stopping_days"), ("training", "early_stopping_rounds"), ("features", "rolling_std_window")])
@pytest.mark.parametrize("value", ["1", True, 1.5, 0, -1])
def test_integer_values(config, section, key, value):
    config[section][key] = value
    with pytest.raises(ValidationError, match=f"{section}.{key}"):
        validate_config(config)


@pytest.mark.parametrize("key", ["lags", "rolling_windows", "group_columns"])
@pytest.mark.parametrize("value", [[], "x", None])
def test_list_values(config, key, value):
    config["features"][key] = value
    with pytest.raises(ValidationError, match=f"features.{key}"):
        validate_config(config)


@pytest.mark.parametrize("key", ["lags", "rolling_windows"])
@pytest.mark.parametrize("value", [[0], [-1], [True], [1.0], ["1"]])
def test_list_positive_integers(config, key, value):
    config["features"][key] = value
    with pytest.raises(ValidationError, match=f"features.{key}"):
        validate_config(config)


@pytest.mark.parametrize("value", [[""], [1], ["a", None]])
def test_group_columns_strings(config, value):
    config["features"]["group_columns"] = value
    with pytest.raises(ValidationError, match="features.group_columns"):
        validate_config(config)


def test_model_params_not_dict(config):
    config["model"]["params"] = [1]
    with pytest.raises(ValidationError, match="model.params"):
        validate_config(config)


@pytest.mark.parametrize("section, key", [
    ("model", "name"), ("training", "eval_metric"), ("tracking", "experiment_name"),
    ("tracking", "tracking_uri"), ("hpo", "direction"), ("hpo", "metric")])
@pytest.mark.parametrize("value", ["", "  ", 1, None])
def test_string_values(config, section, key, value):
    config[section][key] = value
    with pytest.raises(ValidationError, match=f"{section}.{key}"):
        validate_config(config)


@pytest.mark.parametrize("value", ["true", 1, None])
def test_log_model_bool(config, value):
    config["tracking"]["log_model"] = value
    with pytest.raises(ValidationError, match="tracking.log_model"):
        validate_config(config)


def test_validation_days_equals_horizon(config):
    config["backtesting"]["validation_days"] = 3
    with pytest.raises(ValidationError, match="equal to features.horizon"):
        validate_config(config)


def test_direction_minimize(config):
    config["hpo"]["direction"] = "maximize"
    with pytest.raises(ValidationError, match="hpo.direction"):
        validate_config(config)

"""The experiment parameter record: one declaration every parameter surface reads.

An experiment's params.json is flat; ``ExperimentParams`` groups its parameters and is the
only list of them, their types, their defaults and who may set them. These
tests pin the conditions that must hold for that to stay true: every surface
is read off the record, a file reads back to the parameters it states, an
older experiment still loads, and a key or a value the record does not declare is
refused.
"""

from __future__ import annotations

from dataclasses import asdict

import pytest

from autotrade.pipelines.experiment_params import (
    PARAMETERS,
    ExperimentParams,
    Surface,
    console_request,
    parameters,
    read_param,
    read_param_or_default,
    session_models,
)
from autotrade.pipelines.hitl_state import WEB_CREATE_DEFAULTS, WEB_INTERNAL_PARAMS
from tests.unit.support.acceptance_fixture import CREATE_RULES

ROOTS = {"experiments_root": "experiments", "work_root": ".runtime/sandboxes"}


def _created(**request: object) -> dict[str, object]:
    return console_request(
        {"experiment_id": "experiment_a", **CREATE_RULES, **request},
        defaults=WEB_CREATE_DEFAULTS,
        **ROOTS,
    )


def test_every_console_surface_is_read_off_the_record() -> None:
    assert list(WEB_CREATE_DEFAULTS) == parameters(Surface.CONSOLE)
    assert WEB_INTERNAL_PARAMS == {name: PARAMETERS[name].stamp for name in parameters(Surface.MANAGED)}
    required = {name for name, spec in PARAMETERS.items() if spec.required}
    assert required == {"experiment_id", *CREATE_RULES, "research_start", "research_end", "forward_end", "heldout_end"}
    # The rule a create request must state, research_years, has no value
    # anywhere; alpha, the other required rule, carries the console's value
    # 0.05 and is no create-time requirement.
    assert all(WEB_CREATE_DEFAULTS[name] is None for name in ("experiment_id", *CREATE_RULES))
    assert WEB_CREATE_DEFAULTS["alpha"] == 0.05 and "alpha" not in required


def test_a_created_experiment_reads_back_to_the_parameters_it_states() -> None:
    created = _created(initial_cash=100_000, screen_boards=["main"], compact_token_threshold=None)
    params = ExperimentParams.from_record(created)

    assert params.experiment_id == "experiment_a"
    assert params.broker.initial_cash == 100_000
    assert params.data.screen_boards == ("main",)
    assert params.acceptance.research_years == CREATE_RULES["research_years"]
    assert params.environment.execution_mode == "sandbox"
    # Every parameter holds what the file states, or its default where the
    # file states nothing (the host parameters a create never writes).
    for name, spec in PARAMETERS.items():
        owner = params if spec.group is None else getattr(params, spec.group)
        stated = created.get(name, spec.default)
        assert getattr(owner, name) == (tuple(stated) if isinstance(stated, list) else stated), name


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("max_null_controls", True, "max_null_controls must be an integer, not bool"),
        ("include_macro", 1, "include_macro must be a boolean, not int"),
        ("initial_cash", "100000", "initial_cash must be a number, not str"),
        ("screen_boards", "main", "screen_boards must be a list of strings, not str"),
        ("research_directive", ["a"], "research_directive must be a string, not list"),
    ],
)
def test_a_value_of_another_type_is_refused(key: str, value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ExperimentParams.from_record({"experiment_id": "experiment_a", key: value})
    with pytest.raises(ValueError, match=message):
        _created(**{key: value})


def test_null_reads_as_unset_and_a_missing_key_as_its_default() -> None:
    params = ExperimentParams.from_record(
        {"experiment_id": "experiment_a", "window_months": None, "compact_token_threshold": "", "research_directive": ""}
    )

    assert params.data.window_months is None
    # A cleared form field sends "": unset for a number, the text itself for text.
    assert params.agent.compact_token_threshold is None
    assert params.packs.research_directive == ""
    assert params.budgets.max_null_controls == WEB_CREATE_DEFAULTS["max_null_controls"]


def test_an_undeclared_key_is_refused_and_a_stamp_is_skipped() -> None:
    with pytest.raises(ValueError, match=r"unknown experiment parameters: \['nl_budget'\]"):
        ExperimentParams.from_record({"experiment_id": "experiment_a", "nl_budget": 1})
    assert ExperimentParams.from_record({"experiment_id": "experiment_a", "_anything": 1}).experiment_id == "experiment_a"


@pytest.mark.parametrize(
    ("request_", "message"),
    [
        ({"min_dsr_probability": 0.9}, "unknown experiment parameters: min_dsr_probability"),
        ({"data_backend": "daily"}, "console-managed parameters are not accepted: data_backend"),
        ({"work_root": "/elsewhere"}, "console-managed parameters are not accepted: work_root"),
        # The retired endpoint and credential overrides are no parameter at all.
        ({"llm_base_url": "http://x"}, "unknown experiment parameters: llm_base_url"),
        ({"llm_api_key_env": "SECRET"}, "unknown experiment parameters: llm_api_key_env"),
        ({"delisting_rules": False}, "console-managed parameters are not accepted: delisting_rules"),
        ({"initial_control_mode": "auto"}, "console-managed parameters are not accepted: initial_control_mode"),
        ({"record_failed_attempts": True}, "console-managed parameters are not accepted: record_failed_attempts"),
        ({"research_years": None}, "missing required experiment parameters: research_years"),
        ({"experiment_id": "_hidden"}, "experiment_id must match"),
    ],
)
def test_a_create_request_states_only_console_parameters(request_: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _created(**request_)


def test_a_retired_key_is_no_longer_written_but_an_older_file_still_reads() -> None:
    # What the stored files carry from when each key was a parameter.
    carried = {
        "initial_control_mode": "auto",
        "record_failed_attempts": True,
        "data_backend": "pit",
        "developer_mode": "llm",
        "disable_context_compact": False,
    }
    assert not carried.keys() & _created().keys()
    older = ExperimentParams.from_record({"experiment_id": "experiment_a", **carried})
    assert asdict(older.retired) == carried


@pytest.mark.parametrize(
    ("key", "value"),
    [("data_backend", "daily"), ("developer_mode", "baseline"), ("disable_context_compact", True)],
)
def test_a_retired_key_that_asks_for_a_behaviour_that_is_gone_is_refused(key: str, value: object) -> None:
    """Such a file would otherwise run as the one behaviour left, which is not
    the experiment it describes."""

    with pytest.raises(ValueError, match=rf"experiment parameter {key}={value!r} is no longer supported"):
        ExperimentParams.from_record({"experiment_id": "experiment_a", key: value})


def test_a_reader_takes_the_one_declared_default_for_a_key_the_file_leaves_out() -> None:
    created = _created()
    # What the console stamps is what a reader of a file without the key reads.
    for name in set(parameters(Surface.CONSOLE)) - {"experiment_id", *CREATE_RULES}:
        assert read_param({}, name) == created[name] == PARAMETERS[name].default, name
    # A stated value, null included, reads as stated; a reader that takes an
    # empty value as unset gets the default for it too.
    assert read_param({"compact_token_threshold": None}, "compact_token_threshold") is None
    assert read_param({"compact_token_threshold": 5}, "compact_token_threshold") == 5
    assert read_param_or_default({"strategy_period": ""}, "strategy_period") == "day"
    assert read_param_or_default({"execution_mode": None}, "execution_mode") == "sandbox"
    # A host parameter the console never writes declares the worker's value.
    assert read_param({}, "work_root") == ".runtime/sandboxes"
    with pytest.raises(KeyError):
        read_param({"no_such_parameter": 1}, "no_such_parameter")


def test_each_session_role_left_out_takes_its_own_default() -> None:
    defaults = tuple(PARAMETERS[role].default for role in ("model", "subagent_model", "compact_model"))
    assert defaults == ("gpt-6-astra", "DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash")
    assert session_models({}) == defaults
    # Each role left out or empty takes its own default, never another role's.
    assert session_models({"model": "m", "subagent_model": "", "compact_model": None}) == (
        "m",
        *defaults[1:],
    )


def test_post_auction_ten_year_profile_uses_0926_and_preserves_0800_stored_experiment_compatibility() -> None:
    from autotrade.pipelines.experiment_params import (
        POST_AUCTION_INFERENCE_TIME,
        STANDARD_TEN_YEAR_EVENTS_DATASETS,
        STANDARD_TEN_YEAR_TEXT_DATASETS,
        console_defaults,
        post_auction_ten_year_overrides,
        read_param,
    )
    from scripts.experiments._profiles import (
        FUND_TITLE_TEN_YEAR_CSI1000,
        POST_AUCTION_TEN_YEAR_CSI1000,
        STANDARD_TEN_YEAR_SELECTION,
    )

    # Stored historical params.json without inference_time or stamped at 08:00 keep 08:00 compatibility.
    assert console_defaults()["inference_time"] == "08:00"
    assert read_param({}, "inference_time") == "08:00"
    assert read_param({"inference_time": "08:00"}, "inference_time") == "08:00"

    # New rounds on the modern 10-year profile use 09:26 post-auction and include the 7 high-signal events tables.
    assert POST_AUCTION_INFERENCE_TIME == "09:26"
    assert set(STANDARD_TEN_YEAR_EVENTS_DATASETS) == {
        "moneyflow",
        "margin_detail",
        "report_rc",
        "stk_holdertrade",
        "cyq_perf",
        "intraday_stats",
        "intraday_flow",
    }
    assert STANDARD_TEN_YEAR_TEXT_DATASETS == ("anns_d", "news", "research_report")
    assert FUND_TITLE_TEN_YEAR_CSI1000["inference_time"] == "09:26"
    assert POST_AUCTION_TEN_YEAR_CSI1000["inference_time"] == "09:26"
    assert POST_AUCTION_TEN_YEAR_CSI1000["include_events"] is True
    assert POST_AUCTION_TEN_YEAR_CSI1000["events_datasets"] == list(STANDARD_TEN_YEAR_EVENTS_DATASETS)
    assert STANDARD_TEN_YEAR_SELECTION["events_datasets"] == list(STANDARD_TEN_YEAR_EVENTS_DATASETS)
    overrides = post_auction_ten_year_overrides()
    assert overrides["inference_time"] == "09:26"
    assert overrides["events_datasets"] == list(STANDARD_TEN_YEAR_EVENTS_DATASETS)

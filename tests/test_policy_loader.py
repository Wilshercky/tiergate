from __future__ import annotations

import functools
import importlib
import json
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import ValidationError

from tiergate.guard import load_tool_policy, loads_tool_policy
from tiergate.models import PolicyGateVerdict, PolicyReasonCode, ToolCall
from tiergate.policies import evaluate_tool_policy_detailed
from tiergate.policies.models import ToolPolicy

_SPEC_EXAMPLE_YAML = """
schema_version: 1
rules:
  ping:
    verdict: allow
    args: {}
  lookup_order:
    verdict: allow
    target_arg_keys: [order_id]
    args:
      order_id:
        type: str
        pattern: "^ORD-[0-9]{4,12}$"
      include_history:
        type: bool
        required: false
        default: false
  issue_refund:
    verdict: require_approval
    target_arg_keys: [order_id]
    predicate: check_refund_cap
    args:
      order_id:
        type: str
        min_length: 4
        max_length: 32
      amount_usd:
        type: float
        gt: 0.0
        le: 5000.0
      currency:
        type: str
        enum: [USD, EUR, GBP]
      tags:
        type: list
        items: str
        required: false
        nullable: true
        max_items: 5
  drop_database:
    verdict: deny
    args: {}
"""


def _check_refund_cap(
    tool_name: str, args: Any
) -> PolicyGateVerdict | tuple[PolicyGateVerdict, str]:
    assert tool_name == "issue_refund"
    if float(args["amount_usd"]) > 1000.0:
        return (PolicyGateVerdict.DENY, "Refund exceeds cap")
    return PolicyGateVerdict.REQUIRE_APPROVAL


def test_loads_spec_example_yaml_and_evaluates_rules() -> None:
    policy = loads_tool_policy(
        _SPEC_EXAMPLE_YAML,
        format="yaml",
        predicates={"check_refund_cap": _check_refund_cap},
    )
    assert isinstance(policy, ToolPolicy)
    assert set(policy.rules.keys()) == {"ping", "lookup_order", "issue_refund", "drop_database"}

    ping_ok = evaluate_tool_policy_detailed(ToolCall(name="ping", arguments={}), policy=policy)
    assert ping_ok.decision.verdict is PolicyGateVerdict.ALLOW
    ping_bad = evaluate_tool_policy_detailed(
        ToolCall(name="ping", arguments={"extra": 1}), policy=policy
    )
    assert ping_bad.decision.verdict is PolicyGateVerdict.DENY
    assert ping_bad.decision.reason_code is PolicyReasonCode.SCHEMA_VIOLATION

    lookup_ok = evaluate_tool_policy_detailed(
        ToolCall(name="lookup_order", arguments={"order_id": "ORD-12345"}),
        policy=policy,
    )
    assert lookup_ok.decision.verdict is PolicyGateVerdict.ALLOW
    assert lookup_ok.validated_json_args == {"order_id": "ORD-12345", "include_history": False}

    lookup_bad = evaluate_tool_policy_detailed(
        ToolCall(name="lookup_order", arguments={"order_id": "BAD-1"}),
        policy=policy,
    )
    assert lookup_bad.decision.reason_code is PolicyReasonCode.SCHEMA_VIOLATION

    refund_req = evaluate_tool_policy_detailed(
        ToolCall(
            name="issue_refund",
            arguments={"order_id": "ORD-1042", "amount_usd": 500.0, "currency": "USD"},
        ),
        policy=policy,
    )
    assert refund_req.decision.verdict is PolicyGateVerdict.REQUIRE_APPROVAL
    assert refund_req.validated_json_args is not None
    assert refund_req.validated_json_args["tags"] is None

    refund_denied = evaluate_tool_policy_detailed(
        ToolCall(
            name="issue_refund",
            arguments={"order_id": "ORD-1042", "amount_usd": 1500.0, "currency": "USD"},
        ),
        policy=policy,
    )
    assert refund_denied.decision.verdict is PolicyGateVerdict.DENY
    assert refund_denied.decision.reason_code is PolicyReasonCode.POLICY_DENIED

    drop_res = evaluate_tool_policy_detailed(
        ToolCall(name="drop_database", arguments={}), policy=policy
    )
    assert drop_res.decision.verdict is PolicyGateVerdict.DENY
    assert drop_res.decision.reason_code is PolicyReasonCode.POLICY_DENIED


def test_load_tool_policy_detects_json_yaml_yml_and_rejects_unknown_suffix(
    tmp_path: Path,
) -> None:
    doc: dict[str, Any] = {
        "schema_version": 1,
        "rules": {"ping": {"verdict": "allow", "args": {}}},
    }
    json_path = tmp_path / "policy.json"
    json_path.write_text(json.dumps(doc), encoding="utf-8")
    assert "ping" in load_tool_policy(json_path).rules

    yaml_text = "schema_version: 1\nrules:\n  ping:\n    verdict: allow\n    args: {}\n"
    yaml_path = tmp_path / "policy.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    assert "ping" in load_tool_policy(yaml_path).rules

    yml_path = tmp_path / "policy.yml"
    yml_path.write_text(yaml_text, encoding="utf-8")
    assert "ping" in load_tool_policy(str(yml_path)).rules

    bad_path = tmp_path / "policy.toml"
    bad_path.write_text("schema_version = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="suffix"):
        load_tool_policy(bad_path)


@pytest.mark.parametrize(
    "bad_version",
    [None, 0, 2, True, False, 1.0, "1", [1]],
)
def test_schema_version_requires_exact_int_one(bad_version: object) -> None:
    payload = json.dumps(
        {
            "schema_version": bad_version,
            "rules": {"ping": {"verdict": "allow", "args": {}}},
        }
    )
    with pytest.raises(ValueError, match="schema_version"):
        loads_tool_policy(payload)


def test_schema_version_missing_rejected() -> None:
    payload = json.dumps({"rules": {"ping": {"verdict": "allow", "args": {}}}})
    with pytest.raises(ValueError, match="schema_version"):
        loads_tool_policy(payload)


@pytest.mark.parametrize(
    "doc",
    [
        {"schema_version": 1, "extra_top": True, "rules": {"p": {"verdict": "allow", "args": {}}}},
        {"schema_version": 1, "rules": {"p": {"verdict": "allow", "args": {}, "extra_rule": 1}}},
        {
            "schema_version": 1,
            "rules": {"p": {"verdict": "allow", "args": {"x": {"type": "int", "min": 1}}}},
        },
        {
            "schema_version": 1,
            "rules": {"p": {"verdict": "allow", "args": {"x": {"type": "int", "max": 10}}}},
        },
        {
            "schema_version": 1,
            "rules": {"p": {"verdict": "allow", "args": {"x": {"type": "str", "$ref": "#"}}}},
        },
    ],
)
def test_extra_forbid_on_doc_rule_and_field(doc: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        loads_tool_policy(json.dumps(doc))


def test_exact_runtime_type_before_value_validators_inline() -> None:
    doc = {
        "schema_version": 1,
        "rules": {
            "t": {
                "verdict": "allow",
                "args": {
                    "i": {"type": "int"},
                    "f": {"type": "float"},
                    "b": {"type": "bool"},
                    "s": {"type": "str"},
                    "lit_one": {"enum": [1]},
                    "lit_false": {"enum": [False]},
                },
            }
        },
    }
    policy = loads_tool_policy(json.dumps(doc))
    model = policy.rules["t"].args_model

    base: dict[str, Any] = {
        "i": 5,
        "f": 2,
        "b": True,
        "s": "ok",
        "lit_one": 1,
        "lit_false": False,
    }
    parsed = model.model_validate(base)
    dumped = parsed.model_dump()
    assert dumped == {
        "i": 5,
        "f": 2.0,
        "b": True,
        "s": "ok",
        "lit_one": 1,
        "lit_false": False,
    }
    assert type(dumped["f"]) is float

    bad_cases: list[tuple[str, object]] = [
        ("i", True),
        ("i", False),
        ("i", 5.0),
        ("i", "5"),
        ("i", None),
        ("f", True),
        ("f", False),
        ("f", "2.0"),
        ("f", float("nan")),
        ("f", float("inf")),
        ("f", float("-inf")),
        ("f", None),
        ("b", 0),
        ("b", 1),
        ("b", "true"),
        ("b", None),
        ("s", 123),
        ("s", True),
        ("s", None),
        ("lit_one", True),
        ("lit_one", 1.0),
        ("lit_one", "1"),
        ("lit_false", 0),
        ("lit_false", 0.0),
        ("lit_false", "false"),
    ]
    for field_name, bad_val in bad_cases:
        candidate: dict[str, Any] = dict(base)
        candidate[field_name] = bad_val
        with pytest.raises(ValidationError):
            model.model_validate(candidate)


def test_paired_inline_and_synthesized_list_validators() -> None:
    inline_doc = {
        "schema_version": 1,
        "rules": {
            "vecs": {
                "verdict": "allow",
                "args": {
                    "f": {"type": "float"},
                    "ints": {"type": "list", "items": "int"},
                    "floats": {"type": "list", "items": "float"},
                    "strs": {"type": "list", "items": "str"},
                    "bools": {"type": "list", "items": "bool"},
                },
            }
        },
    }

    def vecs(
        f: float,
        ints: list[int],
        floats: list[float],
        strs: list[str],
        bools: list[bool],
    ) -> None:
        return None

    inline_policy = loads_tool_policy(json.dumps(inline_doc))
    synth_policy = loads_tool_policy(
        json.dumps({"schema_version": 1, "rules": {"vecs": {"verdict": "allow"}}}),
        functions=[vecs],
    )

    for label, policy in [("inline", inline_policy), ("synthesized", synth_policy)]:
        model = policy.rules["vecs"].args_model
        ok: dict[str, Any] = {
            "f": 2,
            "ints": [1, 2],
            "floats": [1, 2.5],
            "strs": ["a", "b"],
            "bools": [True, False],
        }
        validated = model.model_validate(ok)
        dumped = validated.model_dump()
        assert dumped == {
            "f": 2.0,
            "ints": [1, 2],
            "floats": [1.0, 2.5],
            "strs": ["a", "b"],
            "bools": [True, False],
        }, f"Failed valid check for {label}"
        assert type(dumped["f"]) is float, f"Expected float scalar for {label}: {dumped['f']!r}"
        assert all(type(x) is float for x in dumped["floats"]), (
            f"Expected float elements for {label}: {dumped['floats']!r}"
        )

        bad_cases: list[tuple[str, object]] = [
            ("f", True),
            ("f", "2.0"),
            ("f", float("nan")),
            ("f", float("inf")),
            ("ints", (1, 2)),
            ("ints", {1, 2}),
            ("ints", [1, True]),
            ("ints", [1, 2.0]),
            ("ints", [1, "2"]),
            ("floats", (1, 2.5)),
            ("floats", [1, True]),
            ("floats", [1, "2"]),
            ("floats", [1, float("nan")]),
            ("floats", [1, float("inf")]),
            ("strs", ("a", "b")),
            ("strs", "ab"),
            ("strs", ["a", 1]),
            ("bools", (True,)),
            ("bools", [True, 1]),
            ("bools", [0]),
        ]
        for field_name, bad_val in bad_cases:
            candidate: dict[str, Any] = dict(ok)
            candidate[field_name] = bad_val
            with pytest.raises(ValidationError):
                model.model_validate(candidate)


def test_callable_only_strict_synthesis_literals_nullable_and_tool_context() -> None:
    def act(
        count: int,
        mode: Literal[1, 2],
        flag: Literal[False],
        note: str | None = None,
        tool_context: object = None,
    ) -> None:
        return None

    policy = loads_tool_policy(
        json.dumps({"schema_version": 1, "rules": {"act": {"verdict": "allow"}}}),
        functions=[act],
    )
    model = policy.rules["act"].args_model
    assert set(model.model_fields) == {"count", "mode", "flag", "note"}
    assert model.model_config.get("frozen") is True
    assert model.model_config.get("extra") == "forbid"

    valid = model.model_validate({"count": 3, "mode": 1, "flag": False})
    assert valid.model_dump() == {"count": 3, "mode": 1, "flag": False, "note": None}

    for bad in [
        {"count": True, "mode": 1, "flag": False},
        {"count": 3.0, "mode": 1, "flag": False},
        {"count": 3, "mode": True, "flag": False},
        {"count": 3, "mode": 1.0, "flag": False},
        {"count": 3, "mode": 1, "flag": 0},
        {"count": 3, "mode": 1, "flag": False, "extra": 1},
    ]:
        with pytest.raises(ValidationError):
            model.model_validate(bad)


def test_callable_only_synthesis_rejects_invalid_defaults_and_signatures() -> None:
    def bad_bool_default(x: int = True) -> None:
        return None

    def bad_nan_default(x: float = float("nan")) -> None:
        return None

    def bad_none_default(x: int = None) -> None:  # type: ignore[assignment]  # noqa: RUF013
        return None

    def bad_tuple_default(xs: list[int] = (1, 2)) -> None:  # type: ignore[assignment]
        return None

    def bad_varargs(*args: int) -> None:
        return None

    def bad_kwargs(**kwargs: str) -> None:
        return None

    def bad_unannotated(x) -> None:  # type: ignore[no-untyped-def]
        return None

    def bad_dict_ann(x: dict[str, int]) -> None:
        return None

    def bad_any_ann(x: Any) -> None:
        return None

    def bad_nested_list(x: list[list[int]]) -> None:
        return None

    def bad_union(x: int | str) -> None:
        return None

    def bad_private(_secret: str) -> None:
        return None

    def bad_model_config(model_config: str) -> None:
        return None

    bad_fns: list[tuple[str, object, str]] = [
        ("bad_bool_default", bad_bool_default, "Invalid default"),
        ("bad_nan_default", bad_nan_default, "Invalid default"),
        ("bad_none_default", bad_none_default, "Invalid default"),
        ("bad_tuple_default", bad_tuple_default, "Invalid default"),
        ("bad_varargs", bad_varargs, r"\*args/\*\*kwargs"),
        ("bad_kwargs", bad_kwargs, r"\*args/\*\*kwargs"),
        ("bad_unannotated", bad_unannotated, "annotated"),
        ("bad_dict_ann", bad_dict_ann, "Unsupported annotation"),
        ("bad_any_ann", bad_any_ann, "Unsupported annotation"),
        ("bad_nested_list", bad_nested_list, "Unsupported annotation"),
        ("bad_union", bad_union, "Unsupported union"),
        ("bad_private", bad_private, "Reserved"),
        ("bad_model_config", bad_model_config, "Reserved"),
    ]
    for name, fn, err_pat in bad_fns:
        doc = json.dumps({"schema_version": 1, "rules": {name: {"verdict": "allow"}}})
        with pytest.raises(ValueError, match=err_pat):
            loads_tool_policy(doc, functions=[fn])

    def sample(x: int) -> None:
        return None

    class SampleClass:
        pass

    bad_entries: list[object] = [functools.partial(sample, 1), lambda: None, SampleClass]
    for bad_entry in bad_entries:
        doc = json.dumps({"schema_version": 1, "rules": {"sample": {"verdict": "allow"}}})
        with pytest.raises(ValueError, match=r"partial|Invalid declared tool name|callable"):
            loads_tool_policy(doc, functions=[bad_entry])


def test_inline_vs_callable_5_point_compatibility() -> None:
    def refund(
        order_id: str,
        amount: float,
        currency: Literal["USD", "EUR"],
        tags: list[str] | None = None,
        retries: int = 2,
        tool_context: object = None,
    ) -> None:
        return None

    matching_doc = {
        "schema_version": 1,
        "rules": {
            "refund": {
                "verdict": "require_approval",
                "args": {
                    "order_id": {"type": "str", "min_length": 3},
                    "amount": {"type": "float", "gt": 0.0},
                    "currency": {"type": "str", "enum": ["USD", "EUR"]},
                    "tags": {"type": "list", "items": "str", "required": False, "nullable": True},
                    "retries": {"type": "int", "required": False, "default": 2, "ge": 0},
                },
            }
        },
    }
    policy = loads_tool_policy(json.dumps(matching_doc), functions=[refund])
    assert set(policy.rules["refund"].args_model.model_fields) == {
        "order_id",
        "amount",
        "currency",
        "tags",
        "retries",
    }

    def refund_plain_str(currency: str) -> None:
        return None

    narrow_doc = {
        "schema_version": 1,
        "rules": {
            "refund_plain_str": {
                "verdict": "allow",
                "args": {"currency": {"type": "str", "enum": ["USD", "EUR"]}},
            }
        },
    }
    assert (
        "refund_plain_str"
        in loads_tool_policy(json.dumps(narrow_doc), functions=[refund_plain_str]).rules
    )

    def wrong_name(order: str) -> None:
        return None

    with pytest.raises(ValueError, match="Parameter name drift"):
        loads_tool_policy(
            json.dumps(
                {
                    "schema_version": 1,
                    "rules": {
                        "wrong_name": {"verdict": "allow", "args": {"order_id": {"type": "str"}}}
                    },
                }
            ),
            functions=[wrong_name],
        )

    def opt_fn(x: int = 1) -> None:
        return None

    with pytest.raises(ValueError, match="Signature drift"):
        loads_tool_policy(
            json.dumps(
                {
                    "schema_version": 1,
                    "rules": {"opt_fn": {"verdict": "allow", "args": {"x": {"type": "int"}}}},
                }
            ),
            functions=[opt_fn],
        )

    def non_null_fn(x: int) -> None:
        return None

    with pytest.raises(ValueError, match="Signature drift"):
        loads_tool_policy(
            json.dumps(
                {
                    "schema_version": 1,
                    "rules": {
                        "non_null_fn": {
                            "verdict": "allow",
                            "args": {"x": {"type": "int", "nullable": True}},
                        }
                    },
                }
            ),
            functions=[non_null_fn],
        )

    def float_fn(x: float) -> None:
        return None

    def list_str_fn(xs: list[str]) -> None:
        return None

    def lit_fn(c: Literal["USD", "GBP"]) -> None:
        return None

    drift_cases: list[tuple[str, object, dict[str, Any]]] = [
        ("float_fn", float_fn, {"x": {"type": "int"}}),
        ("list_str_fn", list_str_fn, {"xs": {"type": "list", "items": "int"}}),
        ("lit_fn", lit_fn, {"c": {"type": "str", "enum": ["USD", "EUR"]}}),
        ("lit_fn", lit_fn, {"c": {"type": "str"}}),
    ]
    for fn_name, fn, args in drift_cases:
        with pytest.raises(ValueError, match="Signature drift"):
            loads_tool_policy(
                json.dumps(
                    {"schema_version": 1, "rules": {fn_name: {"verdict": "allow", "args": args}}}
                ),
                functions=[fn],
            )

    def default_int(x: int = 1) -> None:
        return None

    def default_float(x: float = 1.0) -> None:
        return None

    with pytest.raises(ValueError, match="Default drift"):
        loads_tool_policy(
            json.dumps(
                {
                    "schema_version": 1,
                    "rules": {
                        "default_int": {
                            "verdict": "allow",
                            "args": {"x": {"type": "int", "required": False, "default": 2}},
                        }
                    },
                }
            ),
            functions=[default_int],
        )

    with pytest.raises(ValueError, match="Default drift"):
        loads_tool_policy(
            json.dumps(
                {
                    "schema_version": 1,
                    "rules": {
                        "default_float": {
                            "verdict": "allow",
                            "args": {"x": {"type": "float", "required": False, "default": 1}},
                        }
                    },
                }
            ),
            functions=[default_float],
        )


def test_forbidden_inline_field_names_and_nullable_rules() -> None:
    for bad_field in ("_hidden", "model_config", "tool_context"):
        doc = {
            "schema_version": 1,
            "rules": {"t": {"verdict": "allow", "args": {bad_field: {"type": "str"}}}},
        }
        with pytest.raises(ValueError, match="Reserved"):
            loads_tool_policy(json.dumps(doc))

    # B2: required=False with nullable=False and no default is permitted at load time
    # while explicit null at call time is still rejected with schema_violation.
    omittable_pol = loads_tool_policy(
        json.dumps(
            {
                "schema_version": 1,
                "rules": {
                    "t": {
                        "verdict": "allow",
                        "args": {"x": {"type": "str", "required": False}},
                    }
                },
            }
        )
    )
    assert "t" in omittable_pol.rules

    with pytest.raises(ValueError, match="forbids default"):
        loads_tool_policy(
            json.dumps(
                {
                    "schema_version": 1,
                    "rules": {
                        "t": {
                            "verdict": "allow",
                            "args": {"x": {"type": "str", "required": True, "default": "a"}},
                        }
                    },
                }
            )
        )

    with pytest.raises(ValueError, match="Invalid default"):
        loads_tool_policy(
            json.dumps(
                {
                    "schema_version": 1,
                    "rules": {
                        "t": {
                            "verdict": "allow",
                            "args": {"x": {"type": "str", "required": False, "default": None}},
                        }
                    },
                }
            )
        )


def test_load_time_validation_errors_rules_bounds_regex_enum_and_predicates() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        loads_tool_policy(json.dumps({"schema_version": 1, "rules": {}}))

    for bad_name in ("*", "read_*", "tool?", "a[0]", " ping ", "a b", "ping\n", "<lambda>", ""):
        with pytest.raises(ValueError, match=r"Invalid|Control characters"):
            loads_tool_policy(
                json.dumps(
                    {"schema_version": 1, "rules": {bad_name: {"verdict": "allow", "args": {}}}}
                )
            )

    def undeclared(x: int) -> None:
        return None

    with pytest.raises(ValueError, match="missing from rules"):
        loads_tool_policy(
            json.dumps({"schema_version": 1, "rules": {"ping": {"verdict": "allow", "args": {}}}}),
            functions=[undeclared],
        )

    with pytest.raises(ValueError, match="requires inline 'args' or matching callable"):
        loads_tool_policy(
            json.dumps({"schema_version": 1, "rules": {"ping": {"verdict": "allow"}}})
        )

    ok_256 = "a" * 256
    assert (
        "t"
        in loads_tool_policy(
            json.dumps(
                {
                    "schema_version": 1,
                    "rules": {
                        "t": {"verdict": "allow", "args": {"s": {"type": "str", "pattern": ok_256}}}
                    },
                }
            )
        ).rules
    )

    for bad_pattern in ("[unclosed", "", "a" * 257):
        with pytest.raises(ValueError, match=r"Invalid regex|Pattern length"):
            loads_tool_policy(
                json.dumps(
                    {
                        "schema_version": 1,
                        "rules": {
                            "t": {
                                "verdict": "allow",
                                "args": {"s": {"type": "str", "pattern": bad_pattern}},
                            }
                        },
                    }
                )
            )

    for bad_enum in ([], ["a", "a"], [1, "1"], [1, True]):
        with pytest.raises(ValueError, match="enum"):
            loads_tool_policy(
                json.dumps(
                    {
                        "schema_version": 1,
                        "rules": {"t": {"verdict": "allow", "args": {"x": {"enum": bad_enum}}}},
                    }
                )
            )

    bad_field_specs: list[tuple[dict[str, Any], str]] = [
        ({"type": "int", "ge": 5, "le": 4}, "Inverted numeric bounds"),
        ({"type": "int", "gt": 5, "lt": 5}, "Inverted numeric bounds"),
        ({"type": "int", "ge": 5, "lt": 5}, "Inverted numeric bounds"),
        ({"type": "int", "gt": 5, "le": 5}, "Inverted numeric bounds"),
        ({"type": "int", "gt": 1, "lt": 2}, "Empty integer interval"),
        ({"type": "int", "ge": True}, "Expected int"),
        ({"type": "int", "le": 5.5}, "Expected int"),
        ({"type": "float", "ge": 2.0, "le": 1.0}, "Inverted numeric bounds"),
        ({"type": "float", "gt": 1.0, "lt": 1.0}, "Inverted numeric bounds"),
        ({"type": "float", "ge": True}, "Bad float"),
        ({"type": "str", "min_length": 5, "max_length": 2}, "Inverted length/item bounds"),
        ({"type": "str", "min_length": -1}, "greater than or equal to 0"),
        (
            {"type": "list", "items": "str", "min_items": 3, "max_items": 1},
            "Inverted length/item bounds",
        ),
        ({"type": "list", "items": "str", "min_items": -1}, "greater than or equal to 0"),
        ({"type": "list"}, "'items' is required"),
        ({"type": "str", "items": "str"}, "'items' is required"),
        ({"type": "str", "ge": 1}, "Numeric bounds forbidden"),
    ]
    for spec, match_pat in bad_field_specs:
        with pytest.raises(ValueError, match=match_pat):
            loads_tool_policy(
                json.dumps(
                    {"schema_version": 1, "rules": {"t": {"verdict": "allow", "args": {"x": spec}}}}
                )
            )

    p_int = loads_tool_policy(
        json.dumps(
            {
                "schema_version": 1,
                "rules": {
                    "t": {"verdict": "allow", "args": {"x": {"type": "int", "gt": 1, "lt": 3}}}
                },
            }
        )
    )
    assert p_int.rules["t"].args_model.model_validate({"x": 2}).model_dump() == {"x": 2}
    with pytest.raises(ValidationError):
        p_int.rules["t"].args_model.model_validate({"x": 1})

    async def async_pred(name: str, args: Any) -> PolicyGateVerdict:
        return PolicyGateVerdict.ALLOW

    with pytest.raises(ValueError, match="Unknown predicate"):
        loads_tool_policy(
            json.dumps(
                {
                    "schema_version": 1,
                    "rules": {"t": {"verdict": "allow", "args": {}, "predicate": "missing"}},
                }
            )
        )
    with pytest.raises(ValueError, match="synchronous"):
        loads_tool_policy(
            json.dumps(
                {
                    "schema_version": 1,
                    "rules": {"t": {"verdict": "allow", "args": {}, "predicate": "p"}},
                }
            ),
            predicates={"p": async_pred},  # type: ignore[dict-item]
        )
    with pytest.raises(ValueError, match="predicate is forbidden on DENY"):
        loads_tool_policy(
            json.dumps(
                {
                    "schema_version": 1,
                    "rules": {"t": {"verdict": "deny", "args": {}, "predicate": "p"}},
                }
            ),
            predicates={"p": _check_refund_cap},
        )


def test_duplicate_keys_yaml_anchors_aliases_merges_and_size_depth_caps(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        loads_tool_policy(
            '{"schema_version": 1, "rules": {"a": {"verdict": "deny", "args": {}}, '
            '"a": {"verdict": "allow", "args": {}}}}'
        )

    with pytest.raises(ValueError, match="Duplicate YAML key"):
        loads_tool_policy(
            "schema_version: 1\nrules:\n  a:\n    verdict: deny\n    args: {}\n"
            "  a:\n    verdict: allow\n    args: {}\n",
            format="yaml",
        )

    for bad_yaml, pat in [
        ("schema_version: 1\nbase: &b\n  verdict: allow\nrules:\n  a: *b\n", "anchors"),
        (
            "schema_version: 1\nrules:\n  a: &only_anchor\n    verdict: allow\n    args: {}\n",
            "anchors",
        ),
        ("schema_version: 1\nrules:\n  a:\n    <<: {verdict: allow}\n    args: {}\n", "merge"),
        (
            "schema_version: 1\nrules:\n  a: !!python/object/apply:os.system ['echo hi']\n",
            "Invalid YAML",
        ),
    ]:
        with pytest.raises(ValueError, match=pat):
            loads_tool_policy(bad_yaml, format="yaml")

    oversize = " " * (256 * 1024 + 1)
    with pytest.raises(ValueError, match="256 KiB"):
        loads_tool_policy(oversize)
    big_file = tmp_path / "big.json"
    big_file.write_bytes(b" " * (256 * 1024 + 1))
    with pytest.raises(ValueError, match="256 KiB"):
        load_tool_policy(big_file)

    deep_json = '{"a":' * 17 + "1" + "}" * 17
    with pytest.raises(ValueError, match="depth"):
        loads_tool_policy(deep_json)

    deep_yaml = "".join("  " * i + "a:\n" for i in range(17)) + "  " * 17 + "1\n"
    with pytest.raises(ValueError, match="depth"):
        loads_tool_policy(deep_yaml, format="yaml")


def test_missing_pyyaml_raises_crisp_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import_module = importlib.import_module

    def _block_yaml(name: str, package: str | None = None) -> Any:
        if name == "yaml" or name.startswith("yaml."):
            raise ModuleNotFoundError("No module named 'yaml'")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", _block_yaml)
    with pytest.raises(ImportError, match=r"tiergate\[yaml\]"):
        loads_tool_policy(
            "schema_version: 1\nrules:\n  p:\n    verdict: allow\n    args: {}\n",
            format="yaml",
        )


def test_bytes_utf8_wrappers_duplicates_multidoc_and_rule_key_constraints() -> None:
    raw_ok = json.dumps(
        {
            "schema_version": 1,
            "rules": {
                "search": {
                    "verdict": "allow",
                    "allow_untrusted_arg_keys": ["query"],
                    "args": {
                        "query": {"type": "str"},
                        "limit": {"type": "int", "required": True, "nullable": True},
                    },
                }
            },
        }
    ).encode("utf-8")
    policy = loads_tool_policy(raw_ok)
    model = policy.rules["search"].args_model
    assert model.model_validate({"query": "x", "limit": None}).model_dump() == {
        "query": "x",
        "limit": None,
    }
    with pytest.raises(ValidationError):
        model.model_validate({"query": "x"})

    with pytest.raises(ValueError, match="Invalid UTF-8"):
        loads_tool_policy(b"\xff\xfe")

    with pytest.raises(ValueError, match="Invalid YAML"):
        loads_tool_policy(
            "schema_version: 1\nrules:\n  a: {verdict: allow, args: {}}\n---\nschema_version: 1\n",
            format="yaml",
        )

    with pytest.raises(ValueError, match="Expected str"):
        loads_tool_policy(
            "schema_version: 1\nrules:\n  1: {verdict: allow, args: {}}\n", format="yaml"
        )

    # B2 regression: explicit !!map tag on empty/non-empty sequence or scalar must raise ValueError
    for bad_map_yaml in (
        "schema_version: 1\nrules:\n  t:\n    verdict: allow\n    args: !!map []\n",
        'schema_version: 1\nrules:\n  t:\n    verdict: allow\n    args: !!map ""\n',
        "schema_version: 1\nrules:\n  t:\n    verdict: allow\n    args: !!map [1]\n",
    ):
        with pytest.raises(ValueError, match="Expected YAML mapping"):
            loads_tool_policy(bad_map_yaml, format="yaml")
    ok_empty_args = loads_tool_policy(
        "schema_version: 1\nrules:\n  t:\n    verdict: allow\n    args: {}\n",
        format="yaml",
    )
    assert "t" in ok_empty_args.rules

    with pytest.raises(ValueError, match="Bad float"):
        loads_tool_policy(
            "schema_version: 1\nrules:\n  t:\n    verdict: allow\n    args:\n"
            "      x:\n        type: float\n        ge: .nan\n",
            format="yaml",
        )

    def dup(x: int) -> None:
        return None

    with pytest.raises(ValueError, match=r"(?i)duplicate") as dup_exc:
        loads_tool_policy(
            json.dumps({"schema_version": 1, "rules": {"dup": {"verdict": "allow"}}}),
            functions=[dup, dup],
        )
    assert "missing from rules" not in str(dup_exc.value).lower()

    def absent_rule(x: int) -> None:
        return None

    with pytest.raises(ValueError, match="missing from rules"):
        loads_tool_policy(
            json.dumps({"schema_version": 1, "rules": {"dup": {"verdict": "allow"}}}),
            functions=[absent_rule],
        )

    class _WrappedTool:
        name = "custom_tool"

        def func(self, item: str) -> None:
            return None

    wrapped_policy = loads_tool_policy(
        json.dumps({"schema_version": 1, "rules": {"custom_tool": {"verdict": "allow"}}}),
        functions=[_WrappedTool()],
    )
    assert set(wrapped_policy.rules["custom_tool"].args_model.model_fields) == {"item"}

    with pytest.raises(ValueError, match="target_arg_keys not in args_model fields"):
        loads_tool_policy(
            json.dumps(
                {
                    "schema_version": 1,
                    "rules": {
                        "t": {
                            "verdict": "allow",
                            "target_arg_keys": ["missing"],
                            "args": {},
                        }
                    },
                }
            )
        )

    with pytest.raises(ValueError, match="allow_untrusted_arg_keys is permitted only on ALLOW"):
        loads_tool_policy(
            json.dumps(
                {
                    "schema_version": 1,
                    "rules": {
                        "t": {
                            "verdict": "require_approval",
                            "allow_untrusted_arg_keys": ["x"],
                            "args": {"x": {"type": "str"}},
                        }
                    },
                }
            )
        )

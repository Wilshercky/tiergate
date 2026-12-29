"""Immutable Tool Policy and ToolRule models with function-signature synthesis (ADR-0005)."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Self, cast, get_type_hints

import pydantic
from pydantic import BaseModel, ConfigDict, create_model, field_validator, model_validator

from tiergate.models import FrozenJsonObject, JsonValue, PolicyGateDecision, PolicyGateVerdict

type ToolPolicyPredicate = Callable[
    [str, Mapping[str, JsonValue]],
    PolicyGateVerdict | tuple[PolicyGateVerdict, str],
]


_UNSET = object()


def _is_async_callable(obj: object) -> bool:
    if inspect.iscoroutinefunction(obj) or inspect.isasyncgenfunction(obj):
        return True
    if isinstance(obj, functools.partial):
        return _is_async_callable(obj.func)
    if (
        callable(obj)
        and not inspect.isfunction(obj)
        and not inspect.ismethod(obj)
        and not inspect.isclass(obj)
    ):
        call_attr: object = type(obj).__call__
        if inspect.iscoroutinefunction(call_attr) or inspect.isasyncgenfunction(call_attr):
            return True
    return False


def _validate_tool_name(raw_name: object) -> str:
    if (
        not isinstance(raw_name, str)
        or not raw_name.strip()
        or raw_name != raw_name.strip()
        or raw_name == "<lambda>"
    ):
        raise ValueError(f"Tool name must be a non-empty trimmed string, got {raw_name!r}")
    return raw_name


def _unwrap_tool_entry(entry: object) -> tuple[str, Callable[..., object]]:
    if isinstance(entry, functools.partial):
        raise ValueError("Tool entry must be a function or .func wrapper, not functools.partial")
    wrapped_func = cast(object, getattr(entry, "func", _UNSET))
    if wrapped_func is not _UNSET:
        if not callable(wrapped_func) or inspect.isclass(wrapped_func):
            msg = f"Tool wrapper .func must be callable, got {type(wrapped_func).__name__}"
            raise ValueError(msg)
        wrapper_name = cast(object, getattr(entry, "name", None))
        if isinstance(wrapper_name, str) and wrapper_name.strip():
            tool_name = _validate_tool_name(wrapper_name)
        else:
            tool_name = _validate_tool_name(getattr(wrapped_func, "__name__", None))
        return tool_name, wrapped_func

    if not callable(entry) or inspect.isclass(entry):
        msg = f"Tool entry must be a function or .func wrapper, got {type(entry).__name__}"
        raise ValueError(msg)
    tool_name = _validate_tool_name(getattr(entry, "__name__", None))
    return tool_name, entry


def _resolve_hint_globals(func: Callable[..., object]) -> dict[str, Any]:
    unwrapped: object = inspect.unwrap(func)
    while isinstance(unwrapped, functools.partial):
        unwrapped = unwrapped.func
    target: object = unwrapped.__func__ if inspect.ismethod(unwrapped) else unwrapped
    if not inspect.isfunction(target) and callable(target):
        target = type(target).__call__
    raw_globals = getattr(target, "__globals__", None)
    return cast(dict[str, Any], raw_globals) if isinstance(raw_globals, dict) else {}


def _build_args_model(tool_name: str, func: Callable[..., object]) -> type[BaseModel]:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Cannot inspect signature for tool {tool_name!r}: {exc}") from exc

    llm_params: list[inspect.Parameter] = []
    raw_annotations: dict[str, object] = {}
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            msg = f"Tool {tool_name!r} forbids *args (VAR_POSITIONAL) parameter {param.name!r}"
            raise ValueError(msg)
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            msg = f"Tool {tool_name!r} forbids **kwargs (VAR_KEYWORD) parameter {param.name!r}"
            raise ValueError(msg)
        if param.name == "tool_context":
            continue
        if param.name.startswith("_") or param.name == "model_config":
            msg = (
                f"Parameter {param.name!r} of tool {tool_name!r} uses a reserved "
                "leading-underscore or model_config name"
            )
            raise ValueError(msg)
        if param.annotation is inspect.Parameter.empty:
            msg = f"Parameter {param.name!r} of tool {tool_name!r} must be type-annotated"
            raise ValueError(msg)
        llm_params.append(param)
        raw_annotations[param.name] = param.annotation

    resolved_hints: dict[str, Any] = {}
    if raw_annotations:

        def _hint_proxy() -> None:
            return None

        _hint_proxy.__annotations__ = dict(raw_annotations)
        try:
            resolved_hints = get_type_hints(
                _hint_proxy,
                globalns=_resolve_hint_globals(func),
                include_extras=True,
            )
        except Exception as exc:
            msg = f"Failed to resolve type hints for tool {tool_name!r}: {exc}"
            raise ValueError(msg) from exc

    field_defs: dict[str, Any] = {}
    for param in llm_params:
        default: Any = ... if param.default is inspect.Parameter.empty else param.default
        field_defs[param.name] = (resolved_hints[param.name], default)

    try:
        model = create_model(
            f"_{tool_name}_Args",
            __config__=ConfigDict(frozen=True, extra="forbid"),
            **field_defs,
        )
    except (TypeError, ValueError) as exc:
        msg = f"Cannot synthesize argument schema for tool {tool_name!r}: {exc}"
        raise ValueError(msg) from exc

    expected_fields = {param.name for param in llm_params}
    if set(model.model_fields) != expected_fields:
        msg = (
            f"Synthesized schema for tool {tool_name!r} dropped or altered parameters: "
            f"expected {sorted(expected_fields)}, got {sorted(model.model_fields)}"
        )
        raise ValueError(msg)
    return model


def _serialized_field_key(model: type[BaseModel], field_name: str) -> str:
    if model.model_config.get("serialize_by_alias"):
        field_info = model.model_fields[field_name]
        if field_info.serialization_alias is not None:
            return field_info.serialization_alias
        if field_info.alias is not None:
            return field_info.alias
    return field_name


def serialized_field_candidates(model: type[BaseModel]) -> dict[str, tuple[str, ...]]:
    """Map each serialized JSON key to unique candidate Python parameter names."""
    out: dict[str, tuple[str, ...]] = {}
    for fname, fi in model.model_fields.items():
        skey = _serialized_field_key(model, fname)
        if skey in out:
            raise ValueError(f"Serialized key collision on {model.__name__}: {skey!r}")
        va, ac = fi.validation_alias, pydantic.AliasChoices
        bad = va is not None and not isinstance(va, (str, ac))
        ex = (va,) if isinstance(va, str) else (va.choices if isinstance(va, ac) else ())
        if bad or any(not isinstance(c, str) for c in ex):
            raise ValueError(f"Unsupported validation_alias on {model.__name__}.{fname}")
        al = (fi.alias,) if fi.alias is not None else ()
        out[skey] = tuple(dict.fromkeys((skey, fname, *al, *cast(tuple[str, ...], ex))))
    return out


class ToolRule(BaseModel):
    """Immutable Policy Gate declaration for one tool in a Tool Policy."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    args_model: type[BaseModel]
    verdict: PolicyGateVerdict
    target_arg_keys: frozenset[str] = frozenset()
    allow_untrusted_arg_keys: frozenset[str] = frozenset()
    unverified_text_arg_keys: frozenset[str] = frozenset()
    predicate: ToolPolicyPredicate | None = None

    @field_validator("args_model", mode="before")
    @classmethod
    def _validate_args_model(cls, value: object) -> type[BaseModel]:
        if not isinstance(value, type) or not issubclass(value, BaseModel):
            raise ValueError("args_model must be a Pydantic BaseModel subclass")
        if value.model_config.get("extra") != "forbid":
            raise ValueError(f"args_model {value.__name__!r} must enforce extra='forbid'")
        return value

    @field_validator("predicate", mode="before")
    @classmethod
    def _validate_predicate(cls, value: object) -> object:
        if value is None:
            return None
        if not callable(value):
            raise ValueError("predicate must be a synchronous callable")
        if _is_async_callable(value):
            raise ValueError("predicate must be synchronous (async callables are forbidden)")
        return value

    @model_validator(mode="after")
    def _validate_rule_constraints(self) -> Self:
        field_names = frozenset(self.args_model.model_fields)
        unknown_targets = self.target_arg_keys - field_names
        if unknown_targets:
            msg = f"target_arg_keys not in args_model fields: {sorted(unknown_targets)}"
            raise ValueError(msg)

        if self.allow_untrusted_arg_keys:
            if self.verdict is not PolicyGateVerdict.ALLOW:
                raise ValueError("allow_untrusted_arg_keys is permitted only on ALLOW rules")
            unknown_untrusted = self.allow_untrusted_arg_keys - field_names
            if unknown_untrusted:
                msg = (
                    "allow_untrusted_arg_keys not in args_model fields: "
                    f"{sorted(unknown_untrusted)}"
                )
                raise ValueError(msg)
            overlap = self.target_arg_keys & self.allow_untrusted_arg_keys
            if overlap:
                msg = (
                    "target_arg_keys and allow_untrusted_arg_keys must be disjoint: "
                    f"{sorted(overlap)}"
                )
                raise ValueError(msg)

        if self.unverified_text_arg_keys:
            if unk := self.unverified_text_arg_keys - field_names:
                raise ValueError(
                    f"unverified_text_arg_keys not in args_model fields: {sorted(unk)}"
                )
            if ov := self.target_arg_keys & self.unverified_text_arg_keys:
                raise ValueError(
                    f"target_arg_keys and unverified_text_arg_keys must be disjoint: {sorted(ov)}"
                )
            u_ser = {
                _serialized_field_key(self.args_model, k) for k in self.unverified_text_arg_keys
            }
            v_ser = {
                _serialized_field_key(self.args_model, k)
                for k in field_names - self.unverified_text_arg_keys
            }
            if col := u_ser & v_ser:
                raise ValueError(
                    f"Serialized keys of unverified args collide with verified: {sorted(col)}"
                )

        if self.predicate is not None and self.verdict is PolicyGateVerdict.DENY:
            raise ValueError("predicate is forbidden on DENY rules")

        return self

    @property
    def resolved_unverified_text_arg_keys(self) -> frozenset[str]:
        """Return serialized JSON keys emitted by args_model.model_dump(mode='json')."""
        if not self.unverified_text_arg_keys:
            return frozenset()
        return frozenset(
            _serialized_field_key(self.args_model, k) for k in self.unverified_text_arg_keys
        )


class ToolPolicy(BaseModel):
    """Closed-world immutable Tool Policy mapping tool names to ToolRule declarations."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    rules: Mapping[str, ToolRule]

    @field_validator("rules", mode="before")
    @classmethod
    def _validate_rule_keys(cls, value: object) -> dict[str, object]:
        if not isinstance(value, Mapping):
            raise ValueError(f"ToolPolicy.rules must be a mapping, got {type(value).__name__}")
        raw_mapping = cast(Mapping[object, object], value)
        validated: dict[str, object] = {}
        for key, rule in raw_mapping.items():
            validated[_validate_tool_name(key)] = rule
        return validated

    @field_validator("rules", mode="after")
    @classmethod
    def _freeze_rules(cls, value: Mapping[str, ToolRule]) -> Mapping[str, ToolRule]:
        return MappingProxyType(dict(value))

    @classmethod
    def from_functions(
        cls,
        *,
        allow: Sequence[object] = (),
        require_approval: Sequence[object] = (),
        deny: Sequence[object] = (),
    ) -> ToolPolicy:
        """Synthesize a strict ToolPolicy from typed functions or duck-typed .func wrappers."""
        verdict_groups: tuple[tuple[PolicyGateVerdict, str, Sequence[object]], ...] = (
            (PolicyGateVerdict.ALLOW, "allow", allow),
            (PolicyGateVerdict.REQUIRE_APPROVAL, "require_approval", require_approval),
            (PolicyGateVerdict.DENY, "deny", deny),
        )
        rules: dict[str, ToolRule] = {}
        for verdict, label, entries in verdict_groups:
            raw_entries = cast(object, entries)
            if isinstance(raw_entries, (str, bytes)) or not isinstance(raw_entries, Sequence):
                raise ValueError(f"{label} must be a sequence of tool functions or wrappers")
            for entry in cast(Sequence[object], raw_entries):
                tool_name, func = _unwrap_tool_entry(entry)
                if tool_name in rules:
                    raise ValueError(f"Duplicate tool name {tool_name!r} in ToolPolicy")
                args_model = _build_args_model(tool_name, func)
                rules[tool_name] = ToolRule(args_model=args_model, verdict=verdict)
        return cls(rules=rules)


class ToolPolicyEvaluation(BaseModel):
    """Detailed fail-closed evaluation result for a ToolCall against a ToolPolicy."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    decision: PolicyGateDecision
    validated_json_args: FrozenJsonObject | None = None
    rule_verdict: PolicyGateVerdict | None = None

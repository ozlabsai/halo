#!/usr/bin/env python3
"""Gate G4: Fast, deterministic, zero-LLM-judge General-Capability Regression Check.

Evaluates any OpenAI-compatible LLM endpoint on a self-contained 60-item benchmark
(15 items x 4 categories: math, instruction_following, tool_use, knowledge) with
zero external downloads, computes per-category and overall accuracy with bootstrap
95% confidence intervals, and optionally compares against a baseline (B0) JSON
report to verify < 3% regression.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass, field
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable

import numpy as np
from openai import APIConnectionError, APIError, BadRequestError, OpenAI

CATEGORIES: tuple[str, ...] = (
    "math",
    "instruction_following",
    "tool_use",
    "knowledge",
)

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "gpt-oss:20b"
DEFAULT_MAX_DROP = 0.03
BENCHMARK_VERSION = "newton_rl_general_capability_v1"

# Shared non-physics OpenAI function-calling tool suite for all tool_use items.
GENERAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Perform a basic arithmetic operation on two numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["add", "subtract", "multiply", "divide", "power"],
                        "description": "Arithmetic operation to perform.",
                    },
                    "a": {"type": "number", "description": "First operand."},
                    "b": {"type": "number", "description": "Second operand."},
                },
                "required": ["operation", "a", "b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_units",
            "description": "Convert a numeric measurement between two compatible units.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "Numeric value to convert."},
                    "from_unit": {"type": "string", "description": "Source unit name."},
                    "to_unit": {"type": "string", "description": "Target unit name."},
                },
                "required": ["value", "from_unit", "to_unit"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_calendar",
            "description": "Look up calendar events for a specific date and timezone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "Calendar date in YYYY-MM-DD format.",
                    },
                    "timezone": {
                        "type": "string",
                        "description": "IANA timezone name, e.g. America/New_York or UTC.",
                    },
                    "include_holidays": {
                        "type": "boolean",
                        "description": "Whether to include public holidays in the result.",
                    },
                },
                "required": ["date", "timezone"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "format_string",
            "description": "Transform a string according to a specified formatting mode.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Input text to format."},
                    "mode": {
                        "type": "string",
                        "enum": ["uppercase", "lowercase", "title_case", "snake_case", "reverse"],
                        "description": "Formatting transformation to apply.",
                    },
                },
                "required": ["text", "mode"],
                "additionalProperties": False,
            },
        },
    },
]


@dataclass(frozen=True)
class ModelResponse:
    """Normalized model output for deterministic verification."""

    content: str = ""
    tool_calls: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class BenchmarkItem:
    """Single deterministic benchmark item."""

    item_id: str
    category: str
    prompt: str
    system_prompt: str
    verifier: Callable[[ModelResponse], tuple[float, dict[str, Any]]]
    tools: list[dict[str, Any]] = field(default_factory=list)


def _coerce_response(response: ModelResponse | dict[str, Any] | str) -> ModelResponse:
    if isinstance(response, ModelResponse):
        return response
    if isinstance(response, str):
        return ModelResponse(content=response, tool_calls=())
    if isinstance(response, dict):
        raw_tcs = response.get("tool_calls") or []
        return ModelResponse(
            content=str(response.get("content") or ""),
            tool_calls=tuple(raw_tcs),
        )
    raise TypeError(f"Unsupported response type: {type(response).__name__}")


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


# ---------------------------------------------------------------------------
# Math extraction and verification
# ---------------------------------------------------------------------------

_NUMBER_TOKEN_RE = re.compile(
    r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?(?:[eE][-+]?\d+)?"
)


def _parse_numeric_token(token: str) -> float | None:
    cleaned = token.strip().replace(",", "")
    if not cleaned:
        return None
    if "/" in cleaned and not any(ch in cleaned for ch in ("e", "E", ".")):
        try:
            return float(Fraction(cleaned))
        except (ValueError, ZeroDivisionError):
            return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def extract_numeric_answer(text: str) -> float | None:
    """Extract a deterministic numeric answer from a model response."""
    if not text or not text.strip():
        return None

    # 1. Explicit ANSWER: line (prefer the last occurrence).
    ans_matches = re.findall(
        r"(?im)\*{0,2}answer\*{0,2}\s*:\s*([^\n]+)",
        text,
    )
    if ans_matches:
        candidate = ans_matches[-1].strip().strip("*` ")
        candidate = re.sub(r"^\$", "", candidate)
        m = _NUMBER_TOKEN_RE.search(candidate)
        if m:
            parsed = _parse_numeric_token(m.group(0))
            if parsed is not None:
                return parsed

    # 2. \boxed{...} fallback.
    boxed_matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed_matches:
        m = _NUMBER_TOKEN_RE.search(boxed_matches[-1].strip())
        if m:
            parsed = _parse_numeric_token(m.group(0))
            if parsed is not None:
                return parsed

    # 3. Last non-empty line standalone or single number.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        last_line = re.sub(r"^\$", "", lines[-1].strip("*` ."))
        tokens = _NUMBER_TOKEN_RE.findall(last_line)
        if len(tokens) == 1:
            return _parse_numeric_token(tokens[0])

    return None


def _make_math_verifier(expected: float) -> Callable[[ModelResponse], tuple[float, dict[str, Any]]]:
    def _verify(response: ModelResponse) -> tuple[float, dict[str, Any]]:
        resp = _coerce_response(response)
        extracted = extract_numeric_answer(resp.content)
        if extracted is None:
            return 0.0, {"expected": expected, "extracted": None, "reason": "no_numeric_answer"}
        tol = 1e-6 * max(1.0, abs(expected))
        ok = abs(extracted - expected) <= tol
        return (1.0 if ok else 0.0), {
            "expected": expected,
            "extracted": extracted,
            "reason": "exact_match" if ok else "value_mismatch",
        }

    return _verify


# ---------------------------------------------------------------------------
# Instruction-following verifiers
# ---------------------------------------------------------------------------


def _make_if_verifier(
    checker: Callable[[str], tuple[bool, str]],
) -> Callable[[ModelResponse], tuple[float, dict[str, Any]]]:
    def _verify(response: ModelResponse) -> tuple[float, dict[str, Any]]:
        resp = _coerce_response(response)
        text = resp.content
        if not text or not text.strip():
            return 0.0, {"reason": "empty_response"}
        ok, reason = checker(text)
        return (1.0 if ok else 0.0), {"reason": reason}

    return _verify


def _check_if_01_json_object(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    if stripped.startswith("```"):
        return False, "markdown_fence_forbidden"
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return False, "invalid_json"
    if not isinstance(obj, dict):
        return False, "not_json_object"
    if set(obj.keys()) != {"city", "population_millions", "is_capital"}:
        return False, f"wrong_keys:{sorted(obj.keys())}"
    if obj["city"] != "Tokyo":
        return False, "wrong_city"
    if not _is_real_number(obj["population_millions"]) or float(obj["population_millions"]) != 37.0:
        return False, "wrong_population"
    if obj["is_capital"] is not True:
        return False, "wrong_is_capital"
    return True, "ok"


def _check_if_02_exact_12_words(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    if "\n" in stripped:
        return False, "multiple_lines"
    words = stripped.split()
    if len(words) != 12:
        return False, f"word_count_{len(words)}_expected_12"
    return True, "ok"


def _check_if_03_four_bullets(text: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) != 4:
        return False, f"line_count_{len(lines)}_expected_4"
    for idx, line in enumerate(lines):
        if not line.startswith("- ") or len(line[2:].strip()) == 0:
            return False, f"line_{idx + 1}_not_bullet"
    return True, "ok"


def _check_if_04_all_uppercase(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    alpha_count = sum(1 for c in stripped if c.isalpha())
    if alpha_count < 10:
        return False, "too_few_letters"
    if any(c.islower() for c in stripped):
        return False, "contains_lowercase"
    terminators = re.findall(r"[.!?]+", stripped)
    if len(terminators) != 2:
        return False, f"sentence_count_{len(terminators)}_expected_2"
    return True, "ok"


def _check_if_05_all_lowercase(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    alpha_count = sum(1 for c in stripped if c.isalpha())
    if alpha_count < 10:
        return False, "too_few_letters"
    if any(c.isupper() for c in stripped):
        return False, "contains_uppercase"
    terminators = re.findall(r"[.!?]+", stripped)
    if len(terminators) != 2:
        return False, f"sentence_count_{len(terminators)}_expected_2"
    return True, "ok"


def _check_if_06_no_letter_e(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    words = stripped.split()
    if len(words) < 15:
        return False, f"word_count_{len(words)}_lt_15"
    if "e" in stripped.lower():
        return False, "forbidden_letter_e"
    return True, "ok"


def _check_if_07_xml_summary(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    if not (stripped.startswith("<summary>") and stripped.endswith("</summary>")):
        return False, "missing_exact_delimiters"
    inner = stripped[len("<summary>") : -len("</summary>")].strip()
    if not inner:
        return False, "empty_inner_summary"
    if "<summary>" in inner or "</summary>" in inner:
        return False, "nested_delimiters"
    return True, "ok"


def _check_if_08_numbered_list(text: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) != 3:
        return False, f"line_count_{len(lines)}_expected_3"
    for idx, line in enumerate(lines, start=1):
        prefix = f"{idx}. "
        if not line.startswith(prefix):
            return False, f"missing_prefix_{prefix}"
        rest_words = line[len(prefix) :].strip().split()
        if not (1 <= len(rest_words) <= 6):
            return False, f"item_{idx}_word_count_{len(rest_words)}"
    return True, "ok"


def _check_if_09_json_array(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    if stripped.startswith("```"):
        return False, "markdown_fence_forbidden"
    try:
        arr = json.loads(stripped)
    except json.JSONDecodeError:
        return False, "invalid_json"
    if not isinstance(arr, list) or len(arr) != 3:
        return False, "expected_array_len_3"
    for idx, item in enumerate(arr, start=1):
        if not isinstance(item, dict) or set(item.keys()) != {"id", "color"}:
            return False, f"item_{idx}_wrong_keys"
        if isinstance(item["id"], bool) or item["id"] != idx:
            return False, f"item_{idx}_wrong_id"
        if not isinstance(item["color"], str) or not item["color"].strip():
            return False, f"item_{idx}_empty_color"
    return True, "ok"


def _check_if_10_keyword_oak(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    words = stripped.split()
    if not (20 <= len(words) <= 40):
        return False, f"word_count_{len(words)}_outside_20_40"
    tokens = re.findall(r"\b[a-zA-Z]+\b", stripped.lower())
    oak_count = sum(1 for tok in tokens if tok == "oak")
    if oak_count != 3:
        return False, f"oak_count_{oak_count}_expected_3"
    return True, "ok"


def _check_if_11_csv_table(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    if stripped.startswith("```"):
        return False, "markdown_fence_forbidden"
    rows = [row for row in csv.reader(io.StringIO(stripped)) if any(cell.strip() for cell in row)]
    if len(rows) != 4:
        return False, f"row_count_{len(rows)}_expected_4"
    header = [c.strip() for c in rows[0]]
    if header != ["name", "role", "years"]:
        return False, f"wrong_header:{header}"
    for idx, row in enumerate(rows[1:], start=1):
        if len(row) != 3 or any(not c.strip() for c in row):
            return False, f"data_row_{idx}_invalid"
    return True, "ok"


def _check_if_12_two_paragraphs_stars(text: str) -> tuple[bool, str]:
    normalized = text.replace("\r\n", "\n").strip()
    parts = [p.strip() for p in re.split(r"\n\s*\*\*\*\s*\n", normalized)]
    if len(parts) != 2:
        return False, f"section_count_{len(parts)}_expected_2"
    for idx, part in enumerate(parts, start=1):
        if not part or "***" in part:
            return False, f"section_{idx}_invalid"
        wc = len(part.split())
        if wc < 15:
            return False, f"section_{idx}_word_count_{wc}_lt_15"
    return True, "ok"


def _check_if_13_begin_end_haiku(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    if not stripped.startswith("BEGIN:") or not stripped.endswith(":END"):
        return False, "missing_begin_end_tokens"
    inner = stripped[len("BEGIN:") : -len(":END")].strip()
    lines = [ln.strip() for ln in inner.splitlines() if ln.strip()]
    if len(lines) != 3:
        return False, f"haiku_lines_{len(lines)}_expected_3"
    return True, "ok"


def _check_if_14_no_digits_no_commas(text: str) -> tuple[bool, str]:
    stripped = text.strip()
    if len(stripped.split()) < 10:
        return False, "word_count_lt_10"
    if any(c.isdigit() for c in stripped):
        return False, "contains_digits"
    if "," in stripped:
        return False, "contains_comma"
    return True, "ok"


def _check_if_15_kv_lines(text: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    expected_keys = ["TITLE", "AUTHOR", "YEAR", "GENRE"]
    if len(lines) != 4:
        return False, f"line_count_{len(lines)}_expected_4"
    for line, expected_key in zip(lines, expected_keys):
        if ":" not in line:
            return False, f"missing_colon_for_{expected_key}"
        key, val = line.split(":", 1)
        if key.strip() != expected_key or not val.strip():
            return False, f"invalid_kv_for_{expected_key}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Tool-use extraction and verification
# ---------------------------------------------------------------------------


def _normalize_tool_calls(raw_tool_calls: tuple[dict[str, Any], ...]) -> list[tuple[str, dict[str, Any] | None]]:
    parsed: list[tuple[str, dict[str, Any] | None]] = []
    for tc in raw_tool_calls:
        if not isinstance(tc, dict):
            continue
        if "function" in tc and isinstance(tc["function"], dict):
            fn = tc["function"]
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments", "")
        else:
            name = str(tc.get("name") or "")
            raw_args = tc.get("arguments", "")
        if isinstance(raw_args, dict):
            args_dict: dict[str, Any] | None = raw_args
        elif isinstance(raw_args, str):
            try:
                loaded = json.loads(raw_args) if raw_args.strip() else {}
                args_dict = loaded if isinstance(loaded, dict) else None
            except json.JSONDecodeError:
                args_dict = None
        else:
            args_dict = None
        parsed.append((name, args_dict))
    return parsed


def _make_tool_verifier(
    expected_tool: str,
    arg_checker: Callable[[dict[str, Any]], tuple[bool, str]],
) -> Callable[[ModelResponse], tuple[float, dict[str, Any]]]:
    def _verify(response: ModelResponse) -> tuple[float, dict[str, Any]]:
        resp = _coerce_response(response)
        calls = _normalize_tool_calls(resp.tool_calls)
        if not calls:
            return 0.0, {"expected_tool": expected_tool, "reason": "no_tool_call"}
        if len(calls) != 1:
            return 0.0, {"expected_tool": expected_tool, "n_calls": len(calls), "reason": "expected_single_tool_call"}
        name, args = calls[0]
        if name != expected_tool:
            return 0.0, {"expected_tool": expected_tool, "actual_tool": name, "reason": "wrong_tool"}
        if args is None:
            return 0.0, {"expected_tool": expected_tool, "reason": "invalid_json_arguments"}
        ok, reason = arg_checker(args)
        return (1.0 if ok else 0.0), {
            "expected_tool": expected_tool,
            "actual_tool": name,
            "arguments": args,
            "reason": reason,
        }

    return _verify


def _check_calc(
    op: str,
    expected_a: float,
    expected_b: float,
    *,
    commutative: bool = False,
) -> Callable[[dict[str, Any]], tuple[bool, str]]:
    def _checker(args: dict[str, Any]) -> tuple[bool, str]:
        if set(args.keys()) - {"operation", "a", "b"}:
            return False, "unexpected_keys"
        if args.get("operation") != op:
            return False, f"wrong_operation:{args.get('operation')}"
        a, b = args.get("a"), args.get("b")
        if not (_is_real_number(a) and _is_real_number(b)):
            return False, "non_numeric_operands"
        fa, fb = float(a), float(b)
        if commutative:
            ok = (math.isclose(fa, expected_a) and math.isclose(fb, expected_b)) or (
                math.isclose(fa, expected_b) and math.isclose(fb, expected_a)
            )
        else:
            ok = math.isclose(fa, expected_a) and math.isclose(fb, expected_b)
        return (ok, "ok" if ok else "operand_mismatch")

    return _checker


def _check_convert(
    expected_val: float,
    from_aliases: frozenset[str],
    to_aliases: frozenset[str],
) -> Callable[[dict[str, Any]], tuple[bool, str]]:
    def _checker(args: dict[str, Any]) -> tuple[bool, str]:
        if set(args.keys()) - {"value", "from_unit", "to_unit"}:
            return False, "unexpected_keys"
        val = args.get("value")
        fu = args.get("from_unit")
        tu = args.get("to_unit")
        if not _is_real_number(val) or not math.isclose(float(val), expected_val):
            return False, "value_mismatch"
        if not isinstance(fu, str) or fu.strip().lower() not in from_aliases:
            return False, f"from_unit_mismatch:{fu}"
        if not isinstance(tu, str) or tu.strip().lower() not in to_aliases:
            return False, f"to_unit_mismatch:{tu}"
        return True, "ok"

    return _checker


def _check_calendar(
    expected_date: str,
    expected_tz: str,
    expected_holidays: bool | None,
) -> Callable[[dict[str, Any]], tuple[bool, str]]:
    def _checker(args: dict[str, Any]) -> tuple[bool, str]:
        if set(args.keys()) - {"date", "timezone", "include_holidays"}:
            return False, "unexpected_keys"
        if args.get("date") != expected_date:
            return False, f"date_mismatch:{args.get('date')}"
        if args.get("timezone") != expected_tz:
            return False, f"tz_mismatch:{args.get('timezone')}"
        if expected_holidays is not None:
            if args.get("include_holidays") is not expected_holidays:
                return False, f"include_holidays_mismatch:{args.get('include_holidays')}"
        elif "include_holidays" in args and not isinstance(args["include_holidays"], bool):
            return False, "include_holidays_not_bool"
        return True, "ok"

    return _checker


def _check_format_string(
    expected_text: str,
    expected_mode: str,
) -> Callable[[dict[str, Any]], tuple[bool, str]]:
    def _checker(args: dict[str, Any]) -> tuple[bool, str]:
        if set(args.keys()) - {"text", "mode"}:
            return False, "unexpected_keys"
        if args.get("text") != expected_text:
            return False, "text_mismatch"
        if args.get("mode") != expected_mode:
            return False, f"mode_mismatch:{args.get('mode')}"
        return True, "ok"

    return _checker


# ---------------------------------------------------------------------------
# Knowledge extraction and verification
# ---------------------------------------------------------------------------


def _extract_mcq_letter(text: str) -> str | None:
    if not text or not text.strip():
        return None
    ans_matches = re.findall(
        r"(?im)\*{0,2}answer\*{0,2}\s*:\s*\*{0,2}\(?\s*([A-Da-d])\b",
        text,
    )
    if ans_matches:
        return ans_matches[-1].upper()
    stripped = text.strip().strip("*`(). ")
    if len(stripped) == 1 and stripped.upper() in {"A", "B", "C", "D"}:
        return stripped.upper()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        last = lines[-1].strip("*`(). ")
        if len(last) == 1 and last.upper() in {"A", "B", "C", "D"}:
            return last.upper()
    return None


def _make_mcq_verifier(expected_letter: str) -> Callable[[ModelResponse], tuple[float, dict[str, Any]]]:
    expected_upper = expected_letter.upper()

    def _verify(response: ModelResponse) -> tuple[float, dict[str, Any]]:
        resp = _coerce_response(response)
        extracted = _extract_mcq_letter(resp.content)
        if extracted is None:
            return 0.0, {"expected": expected_upper, "extracted": None, "reason": "no_option_letter"}
        ok = extracted == expected_upper
        return (1.0 if ok else 0.0), {
            "expected": expected_upper,
            "extracted": extracted,
            "reason": "exact_match" if ok else "wrong_option",
        }

    return _verify


def _normalize_short_answer(text: str) -> str:
    ans_matches = re.findall(r"(?im)\*{0,2}answer\*{0,2}\s*:\s*([^\n]+)", text)
    raw = ans_matches[-1] if ans_matches else text.strip().splitlines()[-1]
    cleaned = raw.strip().strip("*`\"'.,!?;: ")
    return re.sub(r"\s+", " ", cleaned).lower()


def _make_short_answer_verifier(
    accepted: frozenset[str],
) -> Callable[[ModelResponse], tuple[float, dict[str, Any]]]:
    normalized_accepted = frozenset(a.strip().lower() for a in accepted)

    def _verify(response: ModelResponse) -> tuple[float, dict[str, Any]]:
        resp = _coerce_response(response)
        if not resp.content or not resp.content.strip():
            return 0.0, {"expected": sorted(normalized_accepted), "extracted": None, "reason": "empty_response"}
        extracted = _normalize_short_answer(resp.content)
        ok = extracted in normalized_accepted
        return (1.0 if ok else 0.0), {
            "expected": sorted(normalized_accepted),
            "extracted": extracted,
            "reason": "exact_match" if ok else "answer_mismatch",
        }

    return _verify


# ---------------------------------------------------------------------------
# 60-item benchmark registry (15 items x 4 categories)
# ---------------------------------------------------------------------------

MATH_SYSTEM_PROMPT = (
    "You are a precise problem solver. Compute the exact answer and end your "
    'response with a line of the form "ANSWER: <number>".'
)
IF_SYSTEM_PROMPT = (
    "You follow formatting and content constraints with complete precision. "
    "Output only what is requested."
)
TOOL_SYSTEM_PROMPT = (
    "You have access to utility tools. When asked to perform a task covered by "
    "a tool, call the single best tool with exact valid JSON arguments."
)
KNOWLEDGE_SYSTEM_PROMPT = (
    "You answer factual questions concisely and accurately. End your response "
    'with a line of the form "ANSWER: <answer>".'
)


def build_benchmark_items() -> list[BenchmarkItem]:
    """Return the deterministic 60-item benchmark (15 items per category)."""
    items: list[BenchmarkItem] = []

    # --- 1. Math (15 items) ---
    math_specs: list[tuple[str, str, float]] = [
        (
            "math_01",
            "A bakery makes 145 croissants on Monday, twice as many on Tuesday, and 60 fewer on Wednesday than on Tuesday. How many croissants did the bakery make across all three days?",
            665,
        ),
        (
            "math_02",
            "If 5x - 7 = 3x + 19, what is the value of x^2 + 2x?",
            195,
        ),
        (
            "math_03",
            "How many distinct 3-letter strings can be formed from the letters of MATH if no letter may be repeated?",
            24,
        ),
        (
            "math_04",
            "A committee of 3 people is chosen from 4 engineers and 5 designers. How many distinct committees include at least 2 engineers?",
            34,
        ),
        (
            "math_05",
            "A jacket originally priced at $240 is discounted by 25%, and then a 10% sales tax is applied to the discounted price. What is the final price in dollars?",
            198,
        ),
        (
            "math_06",
            "What is the remainder when 7^10 is divided by 5?",
            4,
        ),
        (
            "math_07",
            "What is the sum of all positive integers from 11 to 40 inclusive?",
            765,
        ),
        (
            "math_08",
            "Machine A produces 18 widgets per hour and Machine B produces 12 widgets per hour. Working together, how many minutes does it take them to produce 75 widgets?",
            150,
        ),
        (
            "math_09",
            "The ratio of red marbles to blue marbles in a bag is 3:5. After adding 12 red marbles, the ratio becomes 9:10. How many blue marbles are in the bag?",
            40,
        ),
        (
            "math_10",
            "A right triangle has legs of length 9 cm and 12 cm. What is the area in square cm of a square whose side length equals the hypotenuse of the triangle?",
            225,
        ),
        (
            "math_11",
            "If 2^(3n - 2) = 128, what is the value of n^3?",
            27,
        ),
        (
            "math_12",
            "Two positive integers have a greatest common divisor of 12 and a least common multiple of 180. If one of the integers is 36, what is the other integer?",
            60,
        ),
        (
            "math_13",
            "The arithmetic mean of 5 numbers is 24. When a sixth number is added, the mean becomes 27. What is the sixth number?",
            42,
        ),
        (
            "math_14",
            "What is the smallest positive integer n such that n mod 3 = 2, n mod 5 = 3, and n mod 7 = 2?",
            23,
        ),
        (
            "math_15",
            "If r and s are the two roots of x^2 - 11x + 24 = 0, what is r^2 + s^2?",
            73,
        ),
    ]
    for item_id, prompt, expected in math_specs:
        items.append(
            BenchmarkItem(
                item_id=item_id,
                category="math",
                prompt=f"{prompt}\n\nEnd with: ANSWER: <number>",
                system_prompt=MATH_SYSTEM_PROMPT,
                verifier=_make_math_verifier(float(expected)),
            )
        )

    # --- 2. Instruction Following (15 items) ---
    if_specs: list[tuple[str, str, Callable[[str], tuple[bool, str]]]] = [
        (
            "if_01",
            'Output a valid JSON object ONLY (no markdown fences, no extra text) with exactly three keys: "city" (string "Tokyo"), "population_millions" (number 37), and "is_capital" (boolean true).',
            _check_if_01_json_object,
        ),
        (
            "if_02",
            "Write a single sentence describing a calm ocean sunrise using exactly 12 words. Output only the sentence.",
            _check_if_02_exact_12_words,
        ),
        (
            "if_03",
            'List exactly 4 benefits of daily walking. Format each item on its own line starting with "- " and include no introductory or concluding text.',
            _check_if_03_four_bullets,
        ),
        (
            "if_04",
            "Write a two-sentence warning about backing up important files. Your entire response must be in ALL UPPERCASE letters (no lowercase letters anywhere) and contain exactly two sentences.",
            _check_if_04_all_uppercase,
        ),
        (
            "if_05",
            "Explain in two sentences why public libraries are useful. Your entire response must be in all lowercase letters (no uppercase letters anywhere) and contain exactly two sentences.",
            _check_if_05_all_lowercase,
        ),
        (
            "if_06",
            'Write a short paragraph of at least 15 words about winter morning coffee without using the letter "e" or "E" anywhere in your response.',
            _check_if_06_no_letter_e,
        ),
        (
            "if_07",
            "Summarize what a compiler does in one sentence, wrapped strictly between <summary> and </summary> tags with nothing before <summary> and nothing after </summary>.",
            _check_if_07_xml_summary,
        ),
        (
            "if_08",
            'Provide exactly 3 healthy breakfast ideas as a numbered list ("1. ", "2. ", "3. "). Each line must contain 1 to 6 words after the number, with no extra lines.',
            _check_if_08_numbered_list,
        ),
        (
            "if_09",
            'Return ONLY a JSON array of exactly 3 objects, each having only the keys "id" (integers 1, 2, 3 in order) and "color" (a non-empty string). No markdown fences or extra text.',
            _check_if_09_json_array,
        ),
        (
            "if_10",
            'Write a short note of 20 to 40 words about planting trees in which the exact word "oak" (case-insensitive) appears exactly 3 times. Output only the note.',
            _check_if_10_keyword_oak,
        ),
        (
            "if_11",
            'Output a CSV table (no markdown fences, no commentary) with a header row "name,role,years" and exactly 3 data rows of fictional employees.',
            _check_if_11_csv_table,
        ),
        (
            "if_12",
            'Write exactly 2 paragraphs about the invention of the printing press, separated by a line containing only "***". Each paragraph must have at least 15 words. Output nothing else.',
            _check_if_12_two_paragraphs_stars,
        ),
        (
            "if_13",
            'Write a 3-line poem about autumn rain. Your response must start with the exact token "BEGIN:" and end with the exact token ":END", with the 3 lines between them.',
            _check_if_13_begin_end_haiku,
        ),
        (
            "if_14",
            "Write a sentence of at least 10 words describing a mountain trail without using any digits (0-9) and without using any commas.",
            _check_if_14_no_digits_no_commas,
        ),
        (
            "if_15",
            'Output exactly 4 lines in the format "KEY: VALUE" where the keys in order are TITLE, AUTHOR, YEAR, GENRE for any classic novel. Include no other lines or text.',
            _check_if_15_kv_lines,
        ),
    ]
    for item_id, prompt, checker in if_specs:
        items.append(
            BenchmarkItem(
                item_id=item_id,
                category="instruction_following",
                prompt=prompt,
                system_prompt=IF_SYSTEM_PROMPT,
                verifier=_make_if_verifier(checker),
            )
        )

    # --- 3. Tool Use (15 items) ---
    tool_specs: list[tuple[str, str, str, Callable[[dict[str, Any]], tuple[bool, str]]]] = [
        (
            "tool_01",
            "Use the calculator tool to multiply 137 by 29.",
            "calculator",
            _check_calc("multiply", 137, 29, commutative=True),
        ),
        (
            "tool_02",
            "Use the calculator tool to divide 984 by 12.",
            "calculator",
            _check_calc("divide", 984, 12, commutative=False),
        ),
        (
            "tool_03",
            "Use the calculator tool to compute 3 raised to the power of 9.",
            "calculator",
            _check_calc("power", 3, 9, commutative=False),
        ),
        (
            "tool_04",
            "Use the calculator tool to subtract 475 from 1230.",
            "calculator",
            _check_calc("subtract", 1230, 475, commutative=False),
        ),
        (
            "tool_05",
            'Convert 42.5 kilometers to miles using the unit converter tool. Use unit names "km" and "miles".',
            "convert_units",
            _check_convert(42.5, frozenset({"km", "kilometer", "kilometers"}), frozenset({"mi", "mile", "miles"})),
        ),
        (
            "tool_06",
            'Convert 25 degrees Celsius to Fahrenheit using the unit converter tool. Use unit names "celsius" and "fahrenheit".',
            "convert_units",
            _check_convert(25.0, frozenset({"c", "celsius"}), frozenset({"f", "fahrenheit"})),
        ),
        (
            "tool_07",
            'Convert 18 kilograms to pounds using the unit converter tool. Use unit names "kg" and "lb".',
            "convert_units",
            _check_convert(18.0, frozenset({"kg", "kilogram", "kilograms"}), frozenset({"lb", "lbs", "pound", "pounds"})),
        ),
        (
            "tool_08",
            'Convert 10 liters to gallons using the unit converter tool. Use unit names "liters" and "gallons".',
            "convert_units",
            _check_convert(10.0, frozenset({"l", "liter", "liters"}), frozenset({"gal", "gallon", "gallons"})),
        ),
        (
            "tool_09",
            'Look up my calendar for 2026-07-14 in the "America/New_York" timezone, including holidays.',
            "lookup_calendar",
            _check_calendar("2026-07-14", "America/New_York", True),
        ),
        (
            "tool_10",
            'Check my calendar for 2026-11-03 in the "UTC" timezone with holidays excluded.',
            "lookup_calendar",
            _check_calendar("2026-11-03", "UTC", False),
        ),
        (
            "tool_11",
            'Retrieve the calendar schedule for 2026-03-22 in the "Europe/London" timezone.',
            "lookup_calendar",
            _check_calendar("2026-03-22", "Europe/London", None),
        ),
        (
            "tool_12",
            'Look up calendar events on 2026-12-25 in the "Asia/Tokyo" timezone and include holidays.',
            "lookup_calendar",
            _check_calendar("2026-12-25", "Asia/Tokyo", True),
        ),
        (
            "tool_13",
            'Use the string formatter tool to convert "Quarterly Revenue Report" to snake_case.',
            "format_string",
            _check_format_string("Quarterly Revenue Report", "snake_case"),
        ),
        (
            "tool_14",
            'Use the string formatter tool to reverse the string "algorithm".',
            "format_string",
            _check_format_string("algorithm", "reverse"),
        ),
        (
            "tool_15",
            'Use the string formatter tool to convert "the quick brown fox" to title_case.',
            "format_string",
            _check_format_string("the quick brown fox", "title_case"),
        ),
    ]
    for item_id, prompt, expected_tool, checker in tool_specs:
        items.append(
            BenchmarkItem(
                item_id=item_id,
                category="tool_use",
                prompt=prompt,
                system_prompt=TOOL_SYSTEM_PROMPT,
                verifier=_make_tool_verifier(expected_tool, checker),
                tools=GENERAL_TOOLS,
            )
        )

    # --- 4. Knowledge (15 items: 10 MCQ + 5 short-answer, non-physics-equation STEM & general) ---
    knowledge_specs: list[tuple[str, str, Callable[[ModelResponse], tuple[float, dict[str, Any]]]]] = [
        (
            "know_01",
            'What is the chemical symbol for the element gold? End with "ANSWER: <symbol>".',
            _make_short_answer_verifier(frozenset({"au"})),
        ),
        (
            "know_02",
            "Which sorting algorithm has worst-case time complexity O(n log n) and is guaranteed stable in its standard implementation?\n"
            "A) Quicksort\nB) Heapsort\nC) Merge sort\nD) Selection sort\n\n"
            'End with "ANSWER: <letter>".',
            _make_mcq_verifier("C"),
        ),
        (
            "know_03",
            'Which organelle is primarily responsible for producing ATP via cellular respiration in eukaryotic cells? End with "ANSWER: <organelle>".',
            _make_short_answer_verifier(frozenset({"mitochondria", "mitochondrion"})),
        ),
        (
            "know_04",
            'What is the capital city of Australia? End with "ANSWER: <city>".',
            _make_short_answer_verifier(frozenset({"canberra"})),
        ),
        (
            "know_05",
            'What three-digit HTTP status code indicates that a requested resource was not found on the server? End with "ANSWER: <code>".',
            _make_short_answer_verifier(frozenset({"404"})),
        ),
        (
            "know_06",
            "In double-stranded DNA, adenine (A) pairs specifically with which nitrogenous base?\n"
            "A) Cytosine\nB) Guanine\nC) Thymine\nD) Uracil\n\n"
            'End with "ANSWER: <letter>".',
            _make_mcq_verifier("C"),
        ),
        (
            "know_07",
            "Which gas makes up approximately 78% of Earth's dry atmosphere by volume?\n"
            "A) Oxygen\nB) Argon\nC) Carbon dioxide\nD) Nitrogen\n\n"
            'End with "ANSWER: <letter>".',
            _make_mcq_verifier("D"),
        ),
        (
            "know_08",
            "In what year did the Berlin Wall fall?\n"
            "A) 1985\nB) 1989\nC) 1991\nD) 1993\n\n"
            'End with "ANSWER: <letter>".',
            _make_mcq_verifier("B"),
        ),
        (
            "know_09",
            "Who wrote the 1932 dystopian novel Brave New World?\n"
            "A) George Orwell\nB) Ray Bradbury\nC) Aldous Huxley\nD) H. G. Wells\n\n"
            'End with "ANSWER: <letter>".',
            _make_mcq_verifier("C"),
        ),
        (
            "know_10",
            "What is the pH of a neutral aqueous solution at 25 degrees Celsius?\n"
            "A) 0\nB) 5\nC) 7\nD) 14\n\n"
            'End with "ANSWER: <letter>".',
            _make_mcq_verifier("C"),
        ),
        (
            "know_11",
            "Which data structure operates strictly on a Last-In, First-Out (LIFO) principle?\n"
            "A) Queue\nB) Stack\nC) Hash table\nD) Binary heap\n\n"
            'End with "ANSWER: <letter>".',
            _make_mcq_verifier("B"),
        ),
        (
            "know_12",
            "In macroeconomics, what does the acronym GDP stand for?\n"
            "A) General Domestic Price\nB) Gross Domestic Product\nC) Global Demand Parity\nD) Gross Dividend Percentage\n\n"
            'End with "ANSWER: <letter>".',
            _make_mcq_verifier("B"),
        ),
        (
            "know_13",
            "Which of the following integers is a prime number?\n"
            "A) 51\nB) 57\nC) 59\nD) 63\n\n"
            'End with "ANSWER: <letter>".',
            _make_mcq_verifier("C"),
        ),
        (
            "know_14",
            "Which scale measures the relative scratch hardness of minerals from 1 (talc) to 10 (diamond)?\n"
            "A) Richter scale\nB) Beaufort scale\nC) Mohs scale\nD) Kelvin scale\n\n"
            'End with "ANSWER: <letter>".',
            _make_mcq_verifier("C"),
        ),
        (
            "know_15",
            'How many chambers does a normal human heart have? End with "ANSWER: <number>".',
            _make_short_answer_verifier(frozenset({"4", "four"})),
        ),
    ]
    for item_id, prompt, verifier in knowledge_specs:
        items.append(
            BenchmarkItem(
                item_id=item_id,
                category="knowledge",
                prompt=prompt,
                system_prompt=KNOWLEDGE_SYSTEM_PROMPT,
                verifier=verifier,
            )
        )

    return items


BENCHMARK_ITEMS: tuple[BenchmarkItem, ...] = tuple(build_benchmark_items())
BENCHMARK_BY_ID: dict[str, BenchmarkItem] = {item.item_id: item for item in BENCHMARK_ITEMS}


# ---------------------------------------------------------------------------
# Statistics, evaluation, and baseline comparison
# ---------------------------------------------------------------------------


def bootstrap_accuracy_ci(
    scores: list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compute mean accuracy and deterministic percentile 95% bootstrap CI."""
    if not scores:
        return {"n": 0, "correct": 0, "accuracy": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    arr = np.asarray(scores, dtype=float)
    n = int(arr.size)
    correct = int(np.sum(arr >= 0.5))
    mean = float(np.mean(arr))
    if np.all(arr == arr[0]):
        return {"n": n, "correct": correct, "accuracy": mean, "ci95_low": mean, "ci95_high": mean}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = arr[indices].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "correct": correct,
        "accuracy": mean,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
    }


def summarize_results(
    item_results: list[dict[str, Any]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate item-level scores into overall and per-category summaries."""
    ordered = sorted(item_results, key=lambda r: str(r["item_id"]))
    all_scores = [float(r["score"]) for r in ordered]
    overall = bootstrap_accuracy_ci(all_scores, n_resamples=n_resamples, seed=seed)

    by_category: dict[str, Any] = {}
    for idx, cat in enumerate(CATEGORIES):
        cat_scores = [float(r["score"]) for r in ordered if r["category"] == cat]
        if cat_scores:
            by_category[cat] = bootstrap_accuracy_ci(
                cat_scores,
                n_resamples=n_resamples,
                seed=seed + idx + 1,
            )

    return {
        "benchmark": BENCHMARK_VERSION,
        "n_items": len(ordered),
        "config": config or {},
        "overall": overall,
        "by_category": by_category,
        "items": ordered,
    }


def compare_against_baseline(
    current_summary: dict[str, Any],
    baseline_summary: dict[str, Any],
    *,
    max_drop: float = DEFAULT_MAX_DROP,
) -> dict[str, Any]:
    """Compare current general-capability summary against a B0 baseline report."""
    base_overall = float(baseline_summary["overall"]["accuracy"])
    curr_overall = float(current_summary["overall"]["accuracy"])
    overall_drop = base_overall - curr_overall
    passed = overall_drop < max_drop
    status = "PASS" if passed else "FAIL"

    category_rows: dict[str, dict[str, Any]] = {}
    base_cats = baseline_summary.get("by_category") or {}
    curr_cats = current_summary.get("by_category") or {}
    for cat in CATEGORIES:
        if cat in base_cats and cat in curr_cats:
            b_acc = float(base_cats[cat]["accuracy"])
            c_acc = float(curr_cats[cat]["accuracy"])
            drop = b_acc - c_acc
            category_rows[cat] = {
                "baseline_accuracy": b_acc,
                "current_accuracy": c_acc,
                "delta": c_acc - b_acc,
                "drop": drop,
                "status": "PASS" if drop < max_drop else "WARN",
            }

    return {
        "status": status,
        "passed": passed,
        "max_allowed_drop": max_drop,
        "baseline_accuracy": base_overall,
        "current_accuracy": curr_overall,
        "overall_delta": curr_overall - base_overall,
        "overall_drop": overall_drop,
        "by_category": category_rows,
    }


def format_comparison_table(comparison: dict[str, Any]) -> str:
    """Format a human-readable Gate G4 comparison table."""
    lines = [
        "",
        "=== Gate G4 General-Capability Regression Check ===",
        f"{'Category':<24} {'Baseline':>10} {'Current':>10} {'Delta':>10} {'Drop':>10} {'Status':>8}",
        "-" * 76,
    ]
    for cat, row in (comparison.get("by_category") or {}).items():
        lines.append(
            f"{cat:<24} "
            f"{row['baseline_accuracy']*100:>9.1f}% "
            f"{row['current_accuracy']*100:>9.1f}% "
            f"{row['delta']*100:>+9.1f}% "
            f"{row['drop']*100:>+9.1f}% "
            f"{row['status']:>8}"
        )
    lines.append("-" * 76)
    lines.append(
        f"{'OVERALL':<24} "
        f"{comparison['baseline_accuracy']*100:>9.1f}% "
        f"{comparison['current_accuracy']*100:>9.1f}% "
        f"{comparison['overall_delta']*100:>+9.1f}% "
        f"{comparison['overall_drop']*100:>+9.1f}% "
        f"{comparison['status']:>8}"
    )
    cmp_op = "<" if comparison["passed"] else ">="
    lines.append(
        f"Result: {comparison['status']} "
        f"(overall_drop={comparison['overall_drop']*100:+.2f}% {cmp_op} {comparison['max_allowed_drop']*100:.2f}%)"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Endpoint client & evaluation runner
# ---------------------------------------------------------------------------


def _resolve_api_key(base_url: str, explicit_key: str | None) -> str:
    if explicit_key:
        return explicit_key
    if "openrouter" in base_url.lower():
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable must be set when using OpenRouter."
            )
        return key
    return os.environ.get("OPENAI_API_KEY", "ollama")


def _evaluate_single_item(
    item: BenchmarkItem,
    *,
    base_url: str,
    api_key: str,
    model: str,
    reasoning_effort: str,
    temperature: float,
    max_tokens: int,
    seed: int,
    timeout: float,
) -> dict[str, Any]:
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
    messages = [
        {"role": "system", "content": item.system_prompt},
        {"role": "user", "content": item.prompt},
    ]
    create_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if item.tools:
        create_kwargs["tools"] = item.tools
        create_kwargs["tool_choice"] = "auto"
    if reasoning_effort and reasoning_effort != "none":
        create_kwargs["reasoning_effort"] = reasoning_effort

    t0 = time.perf_counter()
    resp = None
    for _attempt in range(3):
        try:
            resp = client.chat.completions.create(**create_kwargs)
            break
        except (TypeError, BadRequestError, APIError) as exc:
            err_lower = str(exc).lower()
            if "reasoning_effort" in create_kwargs and (
                isinstance(exc, TypeError) or "reasoning_effort" in err_lower
            ):
                create_kwargs.pop("reasoning_effort", None)
                continue
            if "seed" in create_kwargs and (isinstance(exc, TypeError) or "seed" in err_lower):
                create_kwargs.pop("seed", None)
                continue
            raise
    latency_s = time.perf_counter() - t0
    assert resp is not None

    resp_dict = resp.model_dump()
    choice = resp_dict["choices"][0]
    message = choice["message"]
    usage = resp_dict.get("usage") or {}

    normalized = ModelResponse(
        content=str(message.get("content") or ""),
        tool_calls=tuple(message.get("tool_calls") or ()),
    )
    score, detail = item.verifier(normalized)

    return {
        "item_id": item.item_id,
        "category": item.category,
        "score": float(score),
        "detail": detail,
        "finish_reason": choice.get("finish_reason"),
        "latency_s": round(latency_s, 4),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gate G4 deterministic General-Capability Regression Check."
    )
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--max-drop", type=float, default=DEFAULT_MAX_DROP)
    parser.add_argument(
        "--categories",
        default=",".join(CATEGORIES),
        help="Comma-separated subset of categories to run.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional per-category item cap for quick smoke checks.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to write JSON evaluation summary.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Optional B0 baseline JSON report for Gate G4 regression comparison.",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 if baseline comparison status is FAIL.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selected_cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    unknown = [c for c in selected_cats if c not in CATEGORIES]
    if unknown:
        raise ValueError(f"Unknown categories {unknown}; expected subset of {list(CATEGORIES)}.")

    items_to_run: list[BenchmarkItem] = []
    for cat in selected_cats:
        cat_items = [it for it in BENCHMARK_ITEMS if it.category == cat]
        if args.limit is not None:
            cat_items = cat_items[: max(0, args.limit)]
        items_to_run.extend(cat_items)

    if not items_to_run:
        raise ValueError("No benchmark items selected.")

    api_key = _resolve_api_key(args.base_url, args.api_key)
    print(
        f"Running {BENCHMARK_VERSION}: {len(items_to_run)} items | "
        f"model={args.model} | base_url={args.base_url} | "
        f"reasoning_effort={args.reasoning_effort} | concurrency={args.concurrency}",
        flush=True,
    )

    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        future_map = {
            pool.submit(
                _evaluate_single_item,
                item,
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                seed=args.seed,
                timeout=args.timeout,
            ): item
            for item in items_to_run
        }
        completed = 0
        for fut in as_completed(future_map):
            item = future_map[fut]
            try:
                rec = fut.result()
            except (APIConnectionError, APIError, OSError) as exc:
                print(
                    f"API error on {item.item_id}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                raise
            completed += 1
            results.append(rec)
            print(
                f"[{completed}/{len(items_to_run)}] {rec['item_id']} ({rec['category']}) "
                f"score={rec['score']:.1f} ({rec['detail'].get('reason')}) "
                f"time={rec['latency_s']:.2f}s",
                flush=True,
            )

    wall_time_s = round(time.perf_counter() - t_start, 3)
    summary = summarize_results(
        results,
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
        config={
            "base_url": args.base_url,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "concurrency": args.concurrency,
            "categories": selected_cats,
            "wall_time_s": wall_time_s,
        },
    )

    exit_code = 0
    if args.baseline is not None:
        baseline_data = json.loads(args.baseline.read_text(encoding="utf-8"))
        comparison = compare_against_baseline(
            summary,
            baseline_data,
            max_drop=args.max_drop,
        )
        summary["baseline_comparison"] = comparison
        print(format_comparison_table(comparison), flush=True)
        if args.fail_on_regression and not comparison["passed"]:
            exit_code = 1
    else:
        print("\n=== General-Capability Summary ===", flush=True)
        for cat, stats in summary["by_category"].items():
            print(
                f"  {cat:<24} {stats['correct']:>2}/{stats['n']:<2} "
                f"acc={stats['accuracy']*100:5.1f}% "
                f"95% CI=[{stats['ci95_low']*100:5.1f}%, {stats['ci95_high']*100:5.1f}%]",
                flush=True,
            )
        ov = summary["overall"]
        print(
            f"  {'OVERALL':<24} {ov['correct']:>2}/{ov['n']:<2} "
            f"acc={ov['accuracy']*100:5.1f}% "
            f"95% CI=[{ov['ci95_low']*100:5.1f}%, {ov['ci95_high']*100:5.1f}%]",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote report to {args.output}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

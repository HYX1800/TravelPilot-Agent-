from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE_FILE = PROJECT_ROOT / "eval" / "travel_questions.json"


@dataclass
class TurnResult:
    case_id: str
    case_name: str
    turn_index: int
    message: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalReport:
    passed: bool
    total_turns: int
    passed_turns: int
    failed_turns: int
    elapsed_ms: float
    results: list[TurnResult]


def _configure_offline_environment(*, online: bool) -> None:
    """默认关闭外部 LLM/Embedding，让评测稳定、低成本、可重复。

    如果需要真实模型评测，运行时加 --online，脚本会尊重本地 .env。
    """

    if online:
        return

    os.environ["LLM_API_KEY"] = ""
    os.environ["DASHSCOPE_API_KEY"] = ""
    os.environ["LLM_BASE_URL"] = ""
    os.environ["QWEN_BASE_URL"] = ""
    os.environ["RAG_RETRIEVAL_MODE"] = "keyword"
    os.environ["RAG_AUTO_BUILD_INDEX"] = "false"


def _load_cases(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"评测文件不存在：{path}")

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, list):
        raise ValueError("评测文件顶层必须是 list")

    return payload


def _get_by_path(data: Any, dotted_path: str) -> Any:
    current = data
    for part in dotted_path.split("."):
        if isinstance(current, dict):
            current = current.get(part)
            continue

        if isinstance(current, list) and part.isdigit():
            index = int(part)
            current = current[index] if 0 <= index < len(current) else None
            continue

        return None

    return current


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if value == "":
        return True
    if isinstance(value, (list, dict, tuple, set)) and len(value) == 0:
        return True
    return False


def _task_status_map(state: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for task in state.get("task_list", []):
        if not isinstance(task, dict):
            continue
        task_type = str(task.get("task_type", ""))
        if task_type:
            result[task_type] = str(task.get("status", ""))
    return result


def _check_expectations(state: dict[str, Any], expect: dict[str, Any]) -> list[str]:
    failures: list[str] = []

    for path, expected in expect.get("equals", {}).items():
        actual = _get_by_path(state, path)
        if actual != expected:
            failures.append(f"equals 失败：{path} 期望 {expected!r}，实际 {actual!r}")

    for path, forbidden in expect.get("not_equals", {}).items():
        actual = _get_by_path(state, path)
        if actual == forbidden:
            failures.append(f"not_equals 失败：{path} 不应等于 {forbidden!r}")

    for path, options in expect.get("one_of", {}).items():
        actual = _get_by_path(state, path)
        if actual not in options:
            failures.append(f"one_of 失败：{path} 期望属于 {options!r}，实际 {actual!r}")

    for path, expected_text in expect.get("contains_text", {}).items():
        actual = _get_by_path(state, path)
        if not isinstance(actual, str) or str(expected_text) not in actual:
            failures.append(f"contains_text 失败：{path} 期望包含 {expected_text!r}，实际 {actual!r}")

    for path, expected_items in expect.get("contains_all", {}).items():
        actual = _get_by_path(state, path)
        if not isinstance(actual, list):
            failures.append(f"contains_all 失败：{path} 不是 list，实际 {actual!r}")
            continue
        missing_items = [item for item in expected_items if item not in actual]
        if missing_items:
            failures.append(f"contains_all 失败：{path} 缺少 {missing_items!r}，实际 {actual!r}")

    for path, min_length in expect.get("min_lengths", {}).items():
        actual = _get_by_path(state, path)
        if not hasattr(actual, "__len__"):
            failures.append(f"min_lengths 失败：{path} 没有长度，实际 {actual!r}")
            continue
        if len(actual) < int(min_length):
            failures.append(f"min_lengths 失败：{path} 期望长度 >= {min_length}，实际 {len(actual)}")

    for path, max_length in expect.get("max_lengths", {}).items():
        actual = _get_by_path(state, path)
        if not hasattr(actual, "__len__"):
            failures.append(f"max_lengths 失败：{path} 没有长度，实际 {actual!r}")
            continue
        if len(actual) > int(max_length):
            failures.append(f"max_lengths 失败：{path} 期望长度 <= {max_length}，实际 {len(actual)}")

    for path in expect.get("not_empty", []):
        actual = _get_by_path(state, path)
        if _is_empty(actual):
            failures.append(f"not_empty 失败：{path} 为空")

    for path, minimum in expect.get("min_values", {}).items():
        actual = _get_by_path(state, path)
        if not isinstance(actual, (int, float)) or actual < float(minimum):
            failures.append(f"min_values 失败：{path} 期望 >= {minimum!r}，实际 {actual!r}")

    for path, maximum in expect.get("max_values", {}).items():
        actual = _get_by_path(state, path)
        if not isinstance(actual, (int, float)) or actual > float(maximum):
            failures.append(f"max_values 失败：{path} 期望 <= {maximum!r}，实际 {actual!r}")

    task_statuses = _task_status_map(state)

    for task_type in expect.get("task_types_include", []):
        if task_type not in task_statuses:
            failures.append(f"task_types_include 失败：缺少任务 {task_type!r}，实际 {list(task_statuses)}")

    for task_type, expected_status in expect.get("task_statuses", {}).items():
        actual_status = task_statuses.get(task_type)
        if actual_status != expected_status:
            failures.append(f"task_statuses 失败：{task_type} 期望 {expected_status!r}，实际 {actual_status!r}")

    if expect.get("error_is_none") is True and state.get("error") is not None:
        failures.append(f"error_is_none 失败：error={state.get('error')!r}")

    return failures


def _state_summary(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "trace_id": state.get("trace_id", ""),
        "primary_intent": state.get("primary_intent", ""),
        "destination": state.get("destination", ""),
        "departure_city": state.get("departure_city", ""),
        "days": state.get("days"),
        "travelers": state.get("travelers"),
        "budget": state.get("budget"),
        "need_human_input": state.get("need_human_input"),
        "missing_fields": state.get("missing_fields", []),
        "budget_status": _get_by_path(state, "budget_result.status"),
        "task_statuses": _task_status_map(state),
        "error": state.get("error"),
    }


def run_eval_cases(
        cases: list[dict[str, Any]],
        *,
        selected_case_ids: set[str] | None = None,
        fail_fast: bool = False,
) -> EvalReport:
    from backend.travel_graph import run_travel_agent
    from backend.travel_state import create_initial_state

    start_time = perf_counter()
    results: list[TurnResult] = []

    for case in cases:
        case_id = str(case.get("id", ""))
        if selected_case_ids and case_id not in selected_case_ids:
            continue

        case_name = str(case.get("name", case_id))
        planning_mode = str(case.get("planning_mode", "standard"))
        session_id = str(case.get("session_id", f"eval_{case_id}"))
        turns = case.get("turns", [])
        if not isinstance(turns, list) or not turns:
            result = TurnResult(
                case_id=case_id,
                case_name=case_name,
                turn_index=0,
                message="",
                passed=False,
                failures=["case.turns 必须是非空 list"],
            )
            results.append(result)
            if fail_fast:
                break
            continue

        previous_state: dict[str, Any] = {}

        for index, turn in enumerate(turns, start=1):
            message = str(turn.get("message", ""))
            use_previous_state = bool(turn.get("use_previous_state", index > 1))
            request_previous_state = previous_state if use_previous_state else {}
            extra_inputs = turn.get("extra_inputs", {}) if isinstance(turn.get("extra_inputs", {}), dict) else {}

            turn_start = perf_counter()
            state = create_initial_state(
                message=message,
                session_id=session_id,
                planning_mode=planning_mode,
                previous_state=request_previous_state,
                extra_inputs=extra_inputs,
            )
            final_state = run_travel_agent(state)
            elapsed_ms = round((perf_counter() - turn_start) * 1000, 2)

            expect = turn.get("expect", {}) if isinstance(turn.get("expect", {}), dict) else {}
            failures = _check_expectations(final_state, expect)
            passed = not failures

            results.append(
                TurnResult(
                    case_id=case_id,
                    case_name=case_name,
                    turn_index=index,
                    message=message,
                    passed=passed,
                    failures=failures,
                    elapsed_ms=elapsed_ms,
                    summary=_state_summary(final_state),
                )
            )

            previous_state = final_state.get("state_snapshot", {}) if isinstance(final_state, dict) else {}

            if fail_fast and not passed:
                elapsed_total = round((perf_counter() - start_time) * 1000, 2)
                return _build_report(results, elapsed_total)

    elapsed_total = round((perf_counter() - start_time) * 1000, 2)
    return _build_report(results, elapsed_total)


def _build_report(results: list[TurnResult], elapsed_ms: float) -> EvalReport:
    passed_turns = sum(1 for result in results if result.passed)
    failed_turns = len(results) - passed_turns
    return EvalReport(
        passed=failed_turns == 0,
        total_turns=len(results),
        passed_turns=passed_turns,
        failed_turns=failed_turns,
        elapsed_ms=elapsed_ms,
        results=results,
    )


def _report_to_dict(report: EvalReport) -> dict[str, Any]:
    return {
        "passed": report.passed,
        "total_turns": report.total_turns,
        "passed_turns": report.passed_turns,
        "failed_turns": report.failed_turns,
        "elapsed_ms": report.elapsed_ms,
        "results": [
            {
                "case_id": result.case_id,
                "case_name": result.case_name,
                "turn_index": result.turn_index,
                "message": result.message,
                "passed": result.passed,
                "failures": result.failures,
                "elapsed_ms": result.elapsed_ms,
                "summary": result.summary,
            }
            for result in report.results
        ],
    }


def _print_text_report(report: EvalReport) -> None:
    print("TravelPilot Agent 评测结果")
    print("=" * 60)
    print(f"Total turns : {report.total_turns}")
    print(f"Passed      : {report.passed_turns}")
    print(f"Failed      : {report.failed_turns}")
    print(f"Elapsed     : {report.elapsed_ms} ms")
    print()

    for result in report.results:
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {result.case_id} / turn {result.turn_index} - {result.case_name}")
        print(f"  message : {result.message}")
        print(f"  elapsed : {result.elapsed_ms} ms")
        print(f"  summary : {json.dumps(result.summary, ensure_ascii=False)}")
        if result.failures:
            print("  failures:")
            for failure in result.failures:
                print(f"    - {failure}")
        print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.eval_travel_agent",
        description="运行 TravelPilot Agent 主链路评测。默认离线执行，不调用外部 LLM/Embedding。",
    )
    parser.add_argument(
        "--case-file",
        type=Path,
        default=DEFAULT_CASE_FILE,
        help="评测用例 JSON 文件路径。",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="只运行指定 case id。可重复传入。",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="使用本地 .env 中的 LLM/Embedding 配置；默认会禁用外部调用，走规则兜底。",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="遇到第一个失败用例后立即停止。",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="输出 JSON 报告，方便 CI 或脚本读取。",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    _configure_offline_environment(online=args.online)

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    cases = _load_cases(args.case_file)
    selected_case_ids = set(args.case_id) if args.case_id else None
    report = run_eval_cases(
        cases,
        selected_case_ids=selected_case_ids,
        fail_fast=args.fail_fast,
    )

    if args.json:
        print(json.dumps(_report_to_dict(report), ensure_ascii=False, indent=2))
    else:
        _print_text_report(report)

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

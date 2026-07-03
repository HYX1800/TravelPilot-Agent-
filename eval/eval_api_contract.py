from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ApiCaseResult:
    case_id: str
    name: str
    passed: bool
    status_code: int | None = None
    elapsed_ms: float = 0.0
    failures: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class ApiEvalReport:
    passed: bool
    total_cases: int
    passed_cases: int
    failed_cases: int
    elapsed_ms: float
    results: list[ApiCaseResult]


def _configure_offline_environment(*, online: bool) -> None:
    """默认关闭外部 LLM/Embedding，让 API 契约测试稳定、低成本。"""

    if online:
        return

    os.environ["LLM_API_KEY"] = ""
    os.environ["DASHSCOPE_API_KEY"] = ""
    os.environ["LLM_BASE_URL"] = ""
    os.environ["QWEN_BASE_URL"] = ""
    os.environ["RAG_RETRIEVAL_MODE"] = "keyword"
    os.environ["RAG_AUTO_BUILD_INDEX"] = "false"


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
    if value is None or value == "":
        return True
    if isinstance(value, (list, dict, tuple, set)) and len(value) == 0:
        return True
    return False


def _assert_equal(payload: dict[str, Any], path: str, expected: Any, failures: list[str]) -> None:
    actual = _get_by_path(payload, path)
    if actual != expected:
        failures.append(f"{path} 期望 {expected!r}，实际 {actual!r}")


def _assert_not_empty(payload: dict[str, Any], path: str, failures: list[str]) -> None:
    actual = _get_by_path(payload, path)
    if _is_empty(actual):
        failures.append(f"{path} 不应为空，实际 {actual!r}")


def _assert_type(payload: dict[str, Any], path: str, expected_type: type, failures: list[str]) -> None:
    actual = _get_by_path(payload, path)
    if not isinstance(actual, expected_type):
        failures.append(f"{path} 类型应为 {expected_type.__name__}，实际 {type(actual).__name__}: {actual!r}")


def _summary_from_response(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {"payload_type": type(payload).__name__}

    return {
        "primary_intent": payload.get("primary_intent"),
        "need_human_input": payload.get("need_human_input"),
        "trace_id": payload.get("trace_id"),
        "error": payload.get("error"),
        "rag_focus": _get_by_path(payload, "data.rag_diagnostics.query_focus"),
        "task_count": len(payload.get("task_list", [])) if isinstance(payload.get("task_list"), list) else 0,
        "debug_keys": sorted(list(payload.get("debug", {}).keys())) if isinstance(payload.get("debug"), dict) else [],
    }


def _run_case(
        *,
        client: Any,
        case_id: str,
        name: str,
        runner: Callable[[Any, list[str]], tuple[int | None, dict[str, Any]]],
) -> ApiCaseResult:
    start_time = perf_counter()
    failures: list[str] = []
    status_code: int | None = None
    payload: dict[str, Any] = {}

    try:
        status_code, payload = runner(client, failures)
    except Exception as exc:  # pragma: no cover - 这里是测试脚本兜底保护
        failures.append(f"用例执行异常：{exc}")

    elapsed_ms = round((perf_counter() - start_time) * 1000, 2)
    return ApiCaseResult(
        case_id=case_id,
        name=name,
        passed=not failures,
        status_code=status_code,
        elapsed_ms=elapsed_ms,
        failures=failures,
        summary=_summary_from_response(payload),
    )


def _case_health(client: Any, failures: list[str]) -> tuple[int, dict[str, Any]]:
    response = client.get("/api/v1/health")
    payload = response.json()
    if response.status_code != 200:
        failures.append(f"HTTP 状态码期望 200，实际 {response.status_code}")
    _assert_equal(payload, "status", "ok", failures)
    _assert_not_empty(payload, "service", failures)
    _assert_type(payload, "rag", dict, failures)
    return response.status_code, payload


def _case_validation_error(client: Any, failures: list[str]) -> tuple[int, dict[str, Any]]:
    response = client.post("/api/v1/travel/chat", json={"message": ""})
    payload = response.json()
    if response.status_code != 422:
        failures.append(f"HTTP 状态码期望 422，实际 {response.status_code}")
    _assert_equal(payload, "error", "request_validation_error", failures)
    _assert_not_empty(payload, "message", failures)
    return response.status_code, payload


def _case_basic_planning(client: Any, failures: list[str]) -> tuple[int, dict[str, Any]]:
    response = client.post(
        "/api/v1/travel/chat",
        json={
            "message": "我和女朋友从上海去杭州玩 3 天，预算 3000，喜欢自然风景和美食，想轻松一点。",
            "session_id": "api_contract_basic",
            "planning_mode": "standard",
            "previous_state": {},
            "extra_inputs": {},
        },
    )
    payload = response.json()
    if response.status_code != 200:
        failures.append(f"HTTP 状态码期望 200，实际 {response.status_code}")
    _assert_equal(payload, "primary_intent", "travel_planning", failures)
    _assert_equal(payload, "need_human_input", False, failures)
    _assert_not_empty(payload, "answer", failures)
    _assert_not_empty(payload, "trace_id", failures)
    _assert_type(payload, "state_snapshot", dict, failures)
    if payload.get("debug") not in ({}, None):
        failures.append("include_debug=false 时 debug 应为空对象")
    return response.status_code, payload


def _case_debug_payload(client: Any, failures: list[str]) -> tuple[int, dict[str, Any]]:
    response = client.post(
        "/api/v1/travel/chat",
        json={
            "message": "杭州西湖适合安排多久？",
            "session_id": "api_contract_debug",
            "planning_mode": "standard",
            "previous_state": {},
            "extra_inputs": {},
            "include_debug": True,
        },
    )
    payload = response.json()
    if response.status_code != 200:
        failures.append(f"HTTP 状态码期望 200，实际 {response.status_code}")
    _assert_equal(payload, "primary_intent", "travel_qa", failures)
    _assert_equal(payload, "data.rag_diagnostics.query_focus", "duration", failures)
    _assert_type(payload, "debug.node_logs", list, failures)
    _assert_type(payload, "debug.tool_calls", list, failures)
    _assert_not_empty(payload, "debug.trace_id", failures)
    return response.status_code, payload


def _case_multiturn_modify(client: Any, failures: list[str]) -> tuple[int, dict[str, Any]]:
    first = client.post(
        "/api/v1/travel/chat",
        json={
            "message": "我和朋友去杭州 3 天，2 个人，预算 1000，想省钱但别太赶。",
            "session_id": "api_contract_multiturn",
            "planning_mode": "standard",
            "previous_state": {},
            "extra_inputs": {},
        },
    )
    first_payload = first.json()
    if first.status_code != 200:
        failures.append(f"第一轮 HTTP 状态码期望 200，实际 {first.status_code}")
        return first.status_code, first_payload
    _assert_equal(first_payload, "need_human_input", True, failures)
    _assert_type(first_payload, "state_snapshot", dict, failures)

    second = client.post(
        "/api/v1/travel/chat",
        json={
            "message": "接受适度超预算，优先保证体验",
            "session_id": "api_contract_multiturn",
            "planning_mode": "standard",
            "previous_state": first_payload.get("state_snapshot", {}),
            "extra_inputs": {},
        },
    )
    second_payload = second.json()
    if second.status_code != 200:
        failures.append(f"第二轮 HTTP 状态码期望 200，实际 {second.status_code}")
    _assert_equal(second_payload, "primary_intent", "travel_modify", failures)
    _assert_equal(second_payload, "need_human_input", False, failures)
    _assert_equal(second_payload, "data.summary.constraints.accept_over_budget", True, failures)
    return second.status_code, second_payload


def run_api_contract_eval(*, selected_case_ids: set[str] | None = None, online: bool = False) -> ApiEvalReport:
    _configure_offline_environment(online=online)

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from fastapi.testclient import TestClient
    from backend.main import app

    cases: list[tuple[str, str, Callable[[Any, list[str]], tuple[int | None, dict[str, Any]]]]] = [
        ("health", "健康检查返回轻量状态", _case_health),
        ("validation_error", "请求校验错误结构稳定", _case_validation_error),
        ("basic_planning", "完整旅行规划 API 契约", _case_basic_planning),
        ("debug_payload", "include_debug 返回调试摘要", _case_debug_payload),
        ("multiturn_modify", "预算冲突后继续规划", _case_multiturn_modify),
    ]

    client = TestClient(app)
    start_time = perf_counter()
    results: list[ApiCaseResult] = []

    for case_id, name, runner in cases:
        if selected_case_ids and case_id not in selected_case_ids:
            continue
        results.append(_run_case(client=client, case_id=case_id, name=name, runner=runner))

    elapsed_ms = round((perf_counter() - start_time) * 1000, 2)
    passed_cases = sum(1 for result in results if result.passed)
    failed_cases = len(results) - passed_cases
    return ApiEvalReport(
        passed=failed_cases == 0,
        total_cases=len(results),
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        elapsed_ms=elapsed_ms,
        results=results,
    )


def _report_to_dict(report: ApiEvalReport) -> dict[str, Any]:
    return {
        "passed": report.passed,
        "total_cases": report.total_cases,
        "passed_cases": report.passed_cases,
        "failed_cases": report.failed_cases,
        "elapsed_ms": report.elapsed_ms,
        "results": [
            {
                "case_id": result.case_id,
                "name": result.name,
                "passed": result.passed,
                "status_code": result.status_code,
                "elapsed_ms": result.elapsed_ms,
                "failures": result.failures,
                "summary": result.summary,
            }
            for result in report.results
        ],
    }


def _print_text_report(report: ApiEvalReport) -> None:
    print("TravelPilot API 契约测试结果")
    print("=" * 60)
    print(f"Total cases : {report.total_cases}")
    print(f"Passed      : {report.passed_cases}")
    print(f"Failed      : {report.failed_cases}")
    print(f"Elapsed     : {report.elapsed_ms} ms")
    print()

    for result in report.results:
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {result.case_id} - {result.name}")
        print(f"  status  : {result.status_code}")
        print(f"  elapsed : {result.elapsed_ms} ms")
        print(f"  summary : {json.dumps(result.summary, ensure_ascii=False)}")
        if result.failures:
            print("  failures:")
            for failure in result.failures:
                print(f"    - {failure}")
        print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.eval_api_contract",
        description="运行 TravelPilot FastAPI 接口契约测试。默认离线执行，不调用外部 LLM/Embedding。",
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
        help="使用本地 .env 中的 LLM/Embedding 配置；默认会禁用外部调用。",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="输出 JSON 报告。",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    selected_case_ids = set(args.case_id) if args.case_id else None
    report = run_api_contract_eval(selected_case_ids=selected_case_ids, online=args.online)

    if args.json:
        print(json.dumps(_report_to_dict(report), ensure_ascii=False, indent=2))
    else:
        _print_text_report(report)

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

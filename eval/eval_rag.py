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
DEFAULT_CASE_FILE = PROJECT_ROOT / "eval" / "rag_questions.json"


@dataclass
class RagCaseResult:
    case_id: str
    name: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class RagEvalReport:
    passed: bool
    total_cases: int
    passed_cases: int
    failed_cases: int
    elapsed_ms: float
    results: list[RagCaseResult]


def _configure_offline_environment(*, online: bool) -> None:
    """默认只测关键词 RAG，避免评测依赖外部 Embedding 服务。"""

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
        raise FileNotFoundError(f"RAG 评测文件不存在：{path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("RAG 评测文件顶层必须是 list")
    return payload


def _sources(result: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for item in result.get("raw_sources", []):
        if isinstance(item, dict):
            source = str(item.get("source", ""))
            if source:
                values.append(source)
    return values


def _check_case(result: dict[str, Any], expect: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    hit_count = int(result.get("hit_count", 0) or 0)
    rag_context = str(result.get("rag_context", ""))
    source_values = _sources(result)

    if "min_hit_count" in expect and hit_count < int(expect["min_hit_count"]):
        failures.append(f"hit_count 期望 >= {expect['min_hit_count']}，实际 {hit_count}")

    if "max_hit_count" in expect and hit_count > int(expect["max_hit_count"]):
        failures.append(f"hit_count 期望 <= {expect['max_hit_count']}，实际 {hit_count}")

    if expect.get("context_empty") is True and rag_context.strip():
        failures.append("rag_context 期望为空，但实际有内容")

    if "query_focus" in expect and result.get("query_focus") != expect["query_focus"]:
        failures.append(f"query_focus 期望 {expect['query_focus']!r}，实际 {result.get('query_focus')!r}")

    include_any = expect.get("sources_include_any", [])
    if include_any:
        if not any(expected in source_values for expected in include_any):
            failures.append(f"sources_include_any 失败：期望任一 {include_any!r}，实际 {source_values!r}")

    for keyword in expect.get("context_contains_all", []):
        if str(keyword) not in rag_context:
            failures.append(f"context_contains_all 失败：缺少 {keyword!r}")

    contains_any = expect.get("context_contains_any", [])
    if contains_any and not any(str(keyword) in rag_context for keyword in contains_any):
        failures.append(f"context_contains_any 失败：期望任一 {contains_any!r}")

    return failures


def run_rag_eval_cases(
        cases: list[dict[str, Any]],
        *,
        selected_case_ids: set[str] | None = None,
        fail_fast: bool = False,
) -> RagEvalReport:
    from backend.rag.service import search_travel_knowledge

    started = perf_counter()
    results: list[RagCaseResult] = []

    for case in cases:
        case_id = str(case.get("id", ""))
        if selected_case_ids and case_id not in selected_case_ids:
            continue

        name = str(case.get("name", case_id))
        destination = str(case.get("destination", ""))
        question = str(case.get("question", ""))
        preferences = case.get("preferences", {}) if isinstance(case.get("preferences", {}), dict) else {}
        top_k = int(case.get("top_k", 5) or 5)

        case_started = perf_counter()
        result = search_travel_knowledge(
            destination=destination,
            preferences=preferences,
            top_k=top_k,
            question_text=question,
        )
        elapsed_ms = round((perf_counter() - case_started) * 1000, 2)

        expect = case.get("expect", {}) if isinstance(case.get("expect", {}), dict) else {}
        failures = _check_case(result, expect)
        passed = not failures

        results.append(
            RagCaseResult(
                case_id=case_id,
                name=name,
                passed=passed,
                failures=failures,
                elapsed_ms=elapsed_ms,
                summary={
                    "destination": destination,
                    "question": question,
                    "hit_count": result.get("hit_count", 0),
                    "query_focus": result.get("query_focus", ""),
                    "retrieval_mode": result.get("retrieval_mode", ""),
                    "sources": _sources(result),
                },
            )
        )

        if fail_fast and not passed:
            break

    total_elapsed = round((perf_counter() - started) * 1000, 2)
    passed_cases = sum(1 for item in results if item.passed)
    failed_cases = len(results) - passed_cases
    return RagEvalReport(
        passed=failed_cases == 0,
        total_cases=len(results),
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        elapsed_ms=total_elapsed,
        results=results,
    )


def _report_to_dict(report: RagEvalReport) -> dict[str, Any]:
    return {
        "passed": report.passed,
        "total_cases": report.total_cases,
        "passed_cases": report.passed_cases,
        "failed_cases": report.failed_cases,
        "elapsed_ms": report.elapsed_ms,
        "results": [
            {
                "case_id": item.case_id,
                "name": item.name,
                "passed": item.passed,
                "failures": item.failures,
                "elapsed_ms": item.elapsed_ms,
                "summary": item.summary,
            }
            for item in report.results
        ],
    }


def _print_report(report: RagEvalReport) -> None:
    print("TravelPilot RAG 评测结果")
    print("=" * 60)
    print(f"Total cases : {report.total_cases}")
    print(f"Passed      : {report.passed_cases}")
    print(f"Failed      : {report.failed_cases}")
    print(f"Elapsed     : {report.elapsed_ms} ms")
    print()

    for item in report.results:
        status = "PASS" if item.passed else "FAIL"
        print(f"[{status}] {item.case_id} - {item.name}")
        print(f"  elapsed : {item.elapsed_ms} ms")
        print(f"  summary : {json.dumps(item.summary, ensure_ascii=False)}")
        if item.failures:
            print("  failures:")
            for failure in item.failures:
                print(f"    - {failure}")
        print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.eval_rag",
        description="运行 TravelPilot 本地 RAG 检索评测。默认离线执行，不调用外部 Embedding。",
    )
    parser.add_argument("--case-file", type=Path, default=DEFAULT_CASE_FILE)
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--online", action="store_true", help="使用本地 .env 的 Embedding 配置执行向量/混合检索")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    _configure_offline_environment(online=args.online)

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    cases = _load_cases(args.case_file)
    selected_case_ids = set(args.case_id) if args.case_id else None
    report = run_rag_eval_cases(cases, selected_case_ids=selected_case_ids, fail_fast=args.fail_fast)

    if args.json:
        print(json.dumps(_report_to_dict(report), ensure_ascii=False, indent=2))
    else:
        _print_report(report)

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

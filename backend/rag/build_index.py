# backend/rag/build_index.py

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from typing import Any

from backend.rag.vectorstore import get_vectorstore_status


DEFAULT_TIMEOUT_SECONDS = 300


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _print_status(status: dict[str, Any]) -> None:
    print("TravelPilot RAG 索引状态")
    print("-" * 40)
    print(f"Markdown chunks     : {status.get('markdown_document_count', 0)}")
    print(f"Chroma installed    : {status.get('chromadb_available', False)}")
    print(f"Embedding configured: {status.get('embedding_configured', False)}")
    print(f"Persist dir         : {status.get('persist_dir', '')}")
    print(f"Collection          : {status.get('collection_name', '')}")
    print(f"Collection count    : {status.get('collection_count', 'not checked')}")
    print(f"Retrieval mode      : {status.get('rag_retrieval_mode', '')}")
    print(f"Auto build index    : {status.get('rag_auto_build_index', False)}")
    print(f"Ready               : {status.get('ready', False)}")
    if status.get("error"):
        print(f"Error               : {status.get('error')}")


def _print_build_result(result: dict[str, Any]) -> None:
    print("TravelPilot RAG 索引构建结果")
    print("-" * 40)
    print(f"Success      : {result.get('success', False)}")
    print(f"Indexed count: {result.get('indexed_count', 0)}")
    print(f"Skipped      : {result.get('skipped', False)}")
    if result.get("error"):
        print(f"Error        : {result.get('error')}")


def _print_query_result(result: dict[str, Any]) -> None:
    print("\n向量检索测试结果")
    print("-" * 40)
    print(f"Success      : {result.get('success', False)}")
    print(f"Hit count    : {result.get('hit_count', 0)}")
    print(f"Indexed count: {result.get('indexed_count', 0)}")
    if result.get("error"):
        print(f"Error        : {result.get('error')}")
        return

    for index, item in enumerate(result.get("scored_documents", []), start=1):
        document = item.get("document", {})
        score = item.get("score", 0)
        source = document.get("source", "")
        preview = str(document.get("content", "")).replace("\n", " ")[:100]
        print(f"[{index}] score={score} source={source}")
        print(f"    {preview}")


def _parse_child_json(stdout: str) -> dict[str, Any]:
    """从子进程 stdout 中解析最后一个 JSON object。"""

    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    for line in reversed(lines):
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    return {
        "success": False,
        "error": "子进程没有返回合法 JSON",
        "stdout": stdout[-1000:],
    }


def _run_child(code: str, timeout_seconds: int) -> dict[str, Any]:
    """在 python -c 子进程里执行 Chroma 相关操作。\n\n    当前沙盒中，直接在 python -m 命令主进程里初始化 Chroma 偶尔会卡住。\n    用子进程隔离后，即使第三方库初始化异常，也可以通过 timeout 得到结构化错误。\n    """

    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "error": f"Chroma/Embedding 子进程执行超过 {timeout_seconds} 秒，已停止。请检查网络、API Key、Chroma 持久化目录或依赖版本。",
        }

    parsed = _parse_child_json(completed.stdout)

    if completed.returncode != 0:
        parsed.setdefault("success", False)
        parsed["error"] = parsed.get("error") or completed.stderr.strip() or f"子进程退出码：{completed.returncode}"
        parsed["stderr"] = completed.stderr[-1000:]

    return parsed


def _build_index_in_child(*, force: bool, timeout_seconds: int) -> dict[str, Any]:
    code = f"""
import json
from backend.rag.vectorstore import build_vectorstore_index
result = build_vectorstore_index(force_rebuild={force!r})
print(json.dumps(result, ensure_ascii=False))
""".strip()
    return _run_child(code, timeout_seconds)


def _query_in_child(*, query_text: str, top_k: int, timeout_seconds: int) -> dict[str, Any]:
    query_json = json.dumps(query_text, ensure_ascii=False)
    code = f"""
import json
from backend.rag.vectorstore import search_vector_knowledge
result = search_vector_knowledge(query_text={query_json}, top_k={int(top_k)})
print(json.dumps(result, ensure_ascii=False))
""".strip()
    return _run_child(code, timeout_seconds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.rag.build_index",
        description="构建、重建或检查 TravelPilot 本地 Chroma RAG 索引。",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制删除并重建 Chroma collection。",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="只查看轻量索引状态，不执行构建，也不读取 collection.count()。",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="",
        help="构建后执行一次向量检索测试，例如：--query '杭州 美食 西湖'。",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="配合 --query 使用，控制返回条数。",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="构建索引或测试检索的子进程超时时间，单位秒。",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式输出，方便脚本或 CI 读取。",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.status:
        status = get_vectorstore_status(check_collection=False)
        if args.json:
            _print_json({"status": status})
        else:
            _print_status(status)
        return 0 if not status.get("error") else 1

    before_status = get_vectorstore_status(check_collection=False)
    build_result = _build_index_in_child(force=args.force, timeout_seconds=max(1, args.timeout))
    after_status = get_vectorstore_status(check_collection=False)

    payload: dict[str, Any] = {
        "before_status": before_status,
        "build_result": build_result,
        "after_status": after_status,
    }

    if args.query:
        query_result = _query_in_child(
            query_text=args.query,
            top_k=max(1, args.top_k),
            timeout_seconds=max(1, args.timeout),
        )
        payload["query_result"] = query_result

    if args.json:
        _print_json(payload)
    else:
        _print_build_result(build_result)
        print()
        _print_status(after_status)
        if args.query:
            _print_query_result(payload["query_result"])

    return 0 if build_result.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())

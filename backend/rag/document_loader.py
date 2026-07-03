# backend/rag/document_loader.py

from __future__ import annotations

from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAVEL_DATA_DIR = PROJECT_ROOT / "data" / "travel"


def split_markdown_into_chunks(content: str, max_chars: int = 700) -> list[str]:
    """
    将 Markdown 文本切成较小片段。

    这是 MVP 切分方式：
    - 按空行分段
    - 尽量把相邻段落合并到 max_chars 以内
    - 不做复杂语义切分

    后续升级：
    - 可以按标题层级切分
    - 可以按 token 数切分
    - 可以保留标题路径作为 metadata
    """

    paragraphs = [
        paragraph.strip()
        for paragraph in content.split("\n\n")
        if paragraph.strip()
    ]

    chunks: list[str] = []
    current_chunk = ""

    for paragraph in paragraphs:
        if not current_chunk:
            current_chunk = paragraph
            continue

        if len(current_chunk) + len(paragraph) + 2 <= max_chars:
            current_chunk = current_chunk + "\n\n" + paragraph
        else:
            chunks.append(current_chunk)
            current_chunk = paragraph

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def _infer_category(relative_path: Path) -> str:
    if len(relative_path.parts) >= 2:
        return relative_path.parts[0]

    return "unknown"


def _infer_destination(path: Path) -> str:
    return path.stem


def load_markdown_documents(
        base_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """
    加载 data/travel 下的 Markdown 文档。

    返回结构示例：
    {
        "content": "...",
        "source": "destinations/hangzhou.md",
        "source_label": "destinations/hangzhou.md",
        "category": "destinations",
        "destination": "hangzhou",
        "chunk_index": 0
    }
    """

    root = Path(base_dir) if base_dir else DEFAULT_TRAVEL_DATA_DIR

    if not root.exists():
        return []

    documents: list[dict[str, Any]] = []

    markdown_files = sorted(root.rglob("*.md"))

    for file_path in markdown_files:
        relative_path = file_path.relative_to(root)

        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = file_path.read_text(encoding="utf-8-sig")

        chunks = split_markdown_into_chunks(content)

        for index, chunk in enumerate(chunks):
            documents.append(
                {
                    "content": chunk,
                    "source": str(relative_path).replace("\\", "/"),
                    "source_label": str(relative_path).replace("\\", "/"),
                    "category": _infer_category(relative_path),
                    "destination": _infer_destination(file_path),
                    "chunk_index": index,
                }
            )

    return documents

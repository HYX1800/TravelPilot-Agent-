# backend/rag/vectorstore.py

from __future__ import annotations

import hashlib
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from backend.config import get_settings
from backend.llm_client import call_embeddings, is_embedding_configured
from backend.rag.document_loader import load_markdown_documents


_VECTORSTORE_READY = False


class VectorStoreError(RuntimeError):
    """统一表示向量库初始化、入库或检索失败。"""


def _load_chromadb():
    try:
        import chromadb  # type: ignore
    except ImportError as exc:
        raise VectorStoreError("缺少 chromadb 依赖，请先执行：pip install -r requirements.txt") from exc

    return chromadb


def _get_collection():
    settings = get_settings()
    chromadb = _load_chromadb()

    persist_dir = Path(settings.chroma_persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(persist_dir))
    return client.get_or_create_collection(
        name=settings.chroma_collection_name,
        metadata={
            "description": "TravelPilot local travel knowledge base",
            "embedding_model": settings.embedding_model_name,
        },
    )


def _build_document_id(document: dict[str, Any]) -> str:
    source = str(document.get("source", ""))
    chunk_index = str(document.get("chunk_index", 0))
    content = str(document.get("content", ""))
    raw_id = f"{source}:{chunk_index}:{content}"
    digest = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:24]
    return f"travel_{digest}"


def _normalize_metadata(document: dict[str, Any]) -> dict[str, Any]:
    """把文档 metadata 转成 Chroma 可接受的标量值。

    Chroma 的 metadata 不能放 dict/list/None，所以这里统一转成 str/int/float/bool。
    """

    return {
        "source": str(document.get("source", "")),
        "source_label": str(document.get("source_label", "")),
        "category": str(document.get("category", "")),
        "destination": str(document.get("destination", "")),
        "chunk_index": int(document.get("chunk_index", 0) or 0),
    }


def _collection_count(collection: Any) -> int:
    try:
        return int(collection.count())
    except Exception:
        return 0




def get_vectorstore_status(*, check_collection: bool = False) -> dict[str, Any]:
    """返回当前向量库的可用性与索引状态。

    默认只做轻量诊断，不创建 Chroma collection，也不触发 embedding。
    这能避免在命令行查看状态时，因为 Chroma 初始化或 SQLite 锁等待导致命令卡住。

    如果需要读取 collection.count()，可以传入 check_collection=True。
    """

    settings = get_settings()
    documents = load_markdown_documents()

    status: dict[str, Any] = {
        "embedding_configured": is_embedding_configured(),
        "chromadb_available": False,
        "persist_dir": str(Path(settings.chroma_persist_dir)),
        "collection_name": settings.chroma_collection_name,
        "collection_count": None,
        "collection_checked": False,
        "markdown_document_count": len(documents),
        "rag_retrieval_mode": settings.rag_retrieval_mode,
        "rag_auto_build_index": settings.rag_auto_build_index,
        "ready": False,
        "error": "",
    }

    if find_spec("chromadb") is None:
        status["error"] = "缺少 chromadb 依赖，请先执行：pip install -r requirements.txt"
        return status

    status["chromadb_available"] = True

    if not check_collection:
        return status

    try:
        collection = _get_collection()
        collection_count = _collection_count(collection)
        status["collection_checked"] = True
        status["collection_count"] = collection_count
        status["ready"] = bool(status["embedding_configured"] and collection_count > 0)
    except Exception as exc:
        status["error"] = str(exc)

    return status

def build_vectorstore_index(
        *,
        force_rebuild: bool = False,
        documents: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """把本地 Markdown 旅行资料写入 Chroma。

    当前是 MVP 级索引构建：
    - 文档切分仍由 document_loader 负责；
    - embedding 使用 OpenAI-compatible embeddings 接口；
    - Chroma 做本地持久化；
    - 如果没有配置 embedding 或缺少依赖，返回 success=False，调用方可回退关键词检索。
    """

    global _VECTORSTORE_READY

    settings = get_settings()

    if not is_embedding_configured():
        return {
            "success": False,
            "indexed_count": 0,
            "skipped": True,
            "error": "Embedding 未配置，无法构建向量索引",
        }

    try:
        collection = _get_collection()
    except Exception as exc:
        return {
            "success": False,
            "indexed_count": 0,
            "skipped": True,
            "error": str(exc),
        }

    existing_count = _collection_count(collection)
    if existing_count > 0 and not force_rebuild:
        _VECTORSTORE_READY = True
        return {
            "success": True,
            "indexed_count": existing_count,
            "skipped": True,
            "error": "",
        }

    if existing_count == 0 and not settings.rag_auto_build_index and not force_rebuild:
        return {
            "success": False,
            "indexed_count": 0,
            "skipped": True,
            "error": "向量索引为空，且 RAG_AUTO_BUILD_INDEX=false；请手动调用 build_vectorstore_index(force_rebuild=True)",
        }

    if force_rebuild and existing_count > 0:
        try:
            chromadb = _load_chromadb()
            client = chromadb.PersistentClient(path=str(Path(settings.chroma_persist_dir)))
            client.delete_collection(name=settings.chroma_collection_name)
            collection = client.get_or_create_collection(
                name=settings.chroma_collection_name,
                metadata={
                    "description": "TravelPilot local travel knowledge base",
                    "embedding_model": settings.embedding_model_name,
                },
            )
        except Exception as exc:
            return {
                "success": False,
                "indexed_count": 0,
                "skipped": False,
                "error": f"重建 Chroma collection 失败：{exc}",
            }

    travel_documents = documents if documents is not None else load_markdown_documents()
    if not travel_documents:
        return {
            "success": False,
            "indexed_count": 0,
            "skipped": True,
            "error": "没有找到可入库的 Markdown 旅行资料",
        }

    texts = [str(document.get("content", "")) for document in travel_documents]
    embedding_result = call_embeddings(texts)

    if not embedding_result.success:
        return {
            "success": False,
            "indexed_count": 0,
            "skipped": False,
            "error": embedding_result.error,
        }

    ids = [_build_document_id(document) for document in travel_documents]
    metadatas = [_normalize_metadata(document) for document in travel_documents]

    try:
        collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embedding_result.embeddings,
        )
    except Exception as exc:
        return {
            "success": False,
            "indexed_count": 0,
            "skipped": False,
            "error": f"写入 Chroma 失败：{exc}",
        }

    indexed_count = _collection_count(collection)
    _VECTORSTORE_READY = True

    return {
        "success": True,
        "indexed_count": indexed_count,
        "skipped": False,
        "error": "",
    }


def _distance_to_score(distance: Any) -> float:
    try:
        value = float(distance)
    except (TypeError, ValueError):
        return 0.0

    if value < 0:
        return 0.0

    return round(1.0 / (1.0 + value), 4)


def search_vector_knowledge(
        *,
        query_text: str,
        top_k: int = 5,
) -> dict[str, Any]:
    """使用 Chroma 检索旅行知识。

    返回结构刻意贴近 service.py 原有的 scored_documents，避免上层工具改动过大。
    """

    if not query_text.strip():
        return {
            "success": False,
            "scored_documents": [],
            "hit_count": 0,
            "indexed_count": 0,
            "error": "query_text 为空，无法进行向量检索",
        }

    index_result = build_vectorstore_index(force_rebuild=False)
    if not index_result.get("success"):
        return {
            "success": False,
            "scored_documents": [],
            "hit_count": 0,
            "indexed_count": index_result.get("indexed_count", 0),
            "error": index_result.get("error", "向量索引不可用"),
        }

    query_embedding_result = call_embeddings([query_text])
    if not query_embedding_result.success:
        return {
            "success": False,
            "scored_documents": [],
            "hit_count": 0,
            "indexed_count": index_result.get("indexed_count", 0),
            "error": query_embedding_result.error,
        }

    try:
        collection = _get_collection()
        result = collection.query(
            query_embeddings=query_embedding_result.embeddings,
            n_results=max(1, int(top_k)),
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        return {
            "success": False,
            "scored_documents": [],
            "hit_count": 0,
            "indexed_count": index_result.get("indexed_count", 0),
            "error": f"Chroma 检索失败：{exc}",
        }

    documents = result.get("documents", [[]])[0] if isinstance(result, dict) else []
    metadatas = result.get("metadatas", [[]])[0] if isinstance(result, dict) else []
    distances = result.get("distances", [[]])[0] if isinstance(result, dict) else []

    scored_documents: list[dict[str, Any]] = []

    for index, content in enumerate(documents):
        metadata = metadatas[index] if index < len(metadatas) and isinstance(metadatas[index], dict) else {}
        distance = distances[index] if index < len(distances) else None

        document = {
            "content": str(content or ""),
            "source": str(metadata.get("source", "")),
            "source_label": str(metadata.get("source_label", "")),
            "category": str(metadata.get("category", "")),
            "destination": str(metadata.get("destination", "")),
            "chunk_index": int(metadata.get("chunk_index", 0) or 0),
        }

        if not document["content"].strip():
            continue

        scored_documents.append(
            {
                "document": document,
                "score": _distance_to_score(distance),
                "distance": distance,
                "retrieval_mode": "vector",
            }
        )

    return {
        "success": True,
        "scored_documents": scored_documents,
        "hit_count": len(scored_documents),
        "indexed_count": index_result.get("indexed_count", 0),
        "error": "",
    }

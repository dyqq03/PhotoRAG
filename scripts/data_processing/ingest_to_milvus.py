#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#python .\scripts\ingest_to_milvus.py --drop-existing --run-search-test

"""
ingest_to_milvus.py

将 PhotoRAG 的主知识库与辅助知识库 JSONL 导入 Milvus。

输入：
- photography_knowledge_main.jsonl
- photography_knowledge_auxiliary.jsonl

输出：
- Milvus collection: photography_knowledge
- data/milvus_ingest_report.json

设计原则：
1. content 是知识正文，用于展示和拼接 RAG prompt。
2. embedding_text 用于生成向量，默认由 metadata + content 轻量拼接而成，并作为普通字段入库，方便排查召回原因。
3. library_tier、scene_type、parameter_type、effect_type 等 metadata 作为普通字段存入 Milvus，用于过滤、排序、追溯。
4. main 文件统一标记 library_tier=core。
5. auxiliary 文件统一标记 library_tier=auxiliary。
6. main 和 auxiliary 出现相同 id 时，优先保留 main。
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests

try:
    from pymilvus import (
        Collection,
        CollectionSchema,
        DataType,
        FieldSchema,
        connections,
        utility,
    )
except ModuleNotFoundError:
    Collection = Any
    CollectionSchema = None
    DataType = None
    FieldSchema = None
    connections = None
    utility = None


DEFAULT_MAIN_FILE = Path("photography_knowledge_main.jsonl")
DEFAULT_AUXILIARY_FILE = Path("photography_knowledge_auxiliary.jsonl")
DEFAULT_REPORT_FILE = Path("data/milvus_ingest_report.json")

DEFAULT_COLLECTION_NAME = "photography_knowledge"

DEFAULT_MILVUS_HOST = "127.0.0.1"
DEFAULT_MILVUS_PORT = "19530"

DEFAULT_EMBEDDING_MODEL = "text-embedding-v4"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_BATCH_SIZE = 10
MAX_EMBEDDING_BATCH_SIZE = 10

MAX_CONTENT_LENGTH = 12000
MAX_VARCHAR_LENGTH = 65535


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将 PhotoRAG 主知识库与辅助知识库导入 Milvus。"
    )

    parser.add_argument(
        "--main-file",
        default=str(DEFAULT_MAIN_FILE),
        help="主知识库 JSONL 文件路径。",
    )
    parser.add_argument(
        "--auxiliary-file",
        default=str(DEFAULT_AUXILIARY_FILE),
        help="辅助知识库 JSONL 文件路径。",
    )
    parser.add_argument(
        "--collection-name",
        default=DEFAULT_COLLECTION_NAME,
        help="Milvus collection 名称。",
    )
    parser.add_argument(
        "--milvus-host",
        default=os.getenv("MILVUS_HOST", DEFAULT_MILVUS_HOST),
        help="Milvus host。",
    )
    parser.add_argument(
        "--milvus-port",
        default=os.getenv("MILVUS_PORT", DEFAULT_MILVUS_PORT),
        help="Milvus port。",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        help="Embedding 模型名称。",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("LLM_BASE_URL", os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL)),
        help="OpenAI 兼容 embedding 接口 base url，默认读取 LLM_BASE_URL 或 OPENAI_BASE_URL。",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", "")),
        help="Embedding API key，默认读取 LLM_API_KEY 或 OPENAI_API_KEY。",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="每批 embedding 与入库数量。DashScope text-embedding-v4 单批最大 10 条。",
    )
    parser.add_argument(
        "--request-timeout",
        type=int,
        default=120,
        help="Embedding 请求超时时间，单位秒。",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Embedding 请求最大重试次数。",
    )
    parser.add_argument(
        "--retry-wait",
        type=float,
        default=3.0,
        help="Embedding 请求重试间隔，单位秒。",
    )
    parser.add_argument(
        "--drop-existing",
        action="store_true",
        help="如果 collection 已存在，先删除再重建。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只读取、规范化、统计，不连接 Milvus，不调用 embedding。",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="最多处理多少条记录；0 表示全部。",
    )
    parser.add_argument(
        "--report-file",
        default=str(DEFAULT_REPORT_FILE),
        help="入库报告输出路径。",
    )
    parser.add_argument(
        "--no-metadata-in-embedding",
        action="store_true",
        help="只用 content 生成 embedding，不拼接 metadata。",
    )
    parser.add_argument(
        "--run-search-test",
        action="store_true",
        help="入库后执行一次简单向量检索测试。",
    )
    parser.add_argument(
        "--test-query",
        default="晚上街边拍人像，背景有霓虹灯，想要背景虚化和电影感，应该怎么调参数？",
        help="检索测试 query。",
    )
    return parser.parse_args()


def read_jsonl(file_path: Path) -> list[dict[str, Any]]:
    if not file_path.exists():
        print(f"[WARN] 文件不存在，跳过: {file_path}")
        return []

    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
            else:
                print(f"[WARN] 非对象 JSON，跳过 {file_path}:{line_no}")
        except json.JSONDecodeError as exc:
            print(f"[WARN] JSON 解析失败，跳过 {file_path}:{line_no}: {exc}")
    return records


def as_string(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        items = value
    else:
        items = [value]

    results: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        results.append(text)
    return results


def truncate_text(text: str, max_len: int) -> str:
    text = as_string(text)
    if len(text) <= max_len:
        return text
    return text[:max_len]


def list_to_text(values: list[str]) -> str:
    """将数组字段同步转换为逗号分隔文本，方便 Milvus 表达式过滤和人工排查。"""
    return ",".join(values)


def pick_first(values: list[str], default: str = "") -> str:
    """从来源数组中取第一个值作为轻量标量字段，复杂来源仍保留在 JSON metadata 中。"""
    return values[0] if values else default


def normalize_record(raw: dict[str, Any], library_tier: str) -> dict[str, Any] | None:
    """
    统一主库和辅助库字段。

    Milvus 入库字段：
    - id
    - content
    - embedding_text
    - category
    - scene_type
    - subject
    - subject_motion
    - lighting
    - effect_type
    - effect_type_text
    - parameter_type
    - parameter_type_text
    - difficulty
    - library_tier
    - source_ids
    - source_names
    - source_urls
    - metadata
    """

    record_id = as_string(raw.get("id"))
    content = as_string(raw.get("content"))

    if not record_id or not content:
        return None

    category = as_string(raw.get("category"), "parameter")
    scene_type = as_string(raw.get("scene_type"), "general")
    subject = as_string(raw.get("subject"), "general")
    subject_motion = as_string(raw.get("subject_motion"), "unknown")
    lighting = as_string(raw.get("lighting"), "unknown")
    difficulty = as_string(raw.get("difficulty"), "beginner")

    effect_type = as_list(raw.get("effect_type"))
    parameter_type = as_list(raw.get("parameter_type"))

    source_ids = as_list(raw.get("source_ids"))
    if not source_ids:
        source_ids = as_list(raw.get("raw_id"))
    if not source_ids:
        source_ids = [record_id]

    source_names = as_list(raw.get("source_names"))
    if not source_names:
        source_names = as_list(raw.get("source_name"))

    source_urls = as_list(raw.get("source_urls"))
    if not source_urls:
        source_urls = as_list(raw.get("source_url"))

    source_levels = as_list(raw.get("source_levels"))
    if not source_levels:
        source_levels = as_list(raw.get("source_level"))

    source_titles = as_list(raw.get("source_titles"))
    if not source_titles:
        source_titles = as_list(raw.get("source_title"))

    metadata = {
        "raw_id": raw.get("raw_id", ""),
        "page_file": raw.get("page_file", ""),
        "source_titles": source_titles,
        "merge_profile": raw.get("merge_profile", ""),
        "source_rule_count": raw.get("source_rule_count", 1),
        "created_at": raw.get("created_at", ""),
        "cleaned_at": raw.get("cleaned_at", ""),
        "source_ids": source_ids,
        "source_names": source_names,
        "source_urls": source_urls,
        "source_levels": source_levels,
    }

    normalized = {
        "id": record_id,
        "content": truncate_text(content, MAX_CONTENT_LENGTH),
        "category": category,
        "scene_type": scene_type,
        "subject": subject,
        "subject_motion": subject_motion,
        "lighting": lighting,
        "effect_type": effect_type,
        "effect_type_text": list_to_text(effect_type),
        "parameter_type": parameter_type,
        "parameter_type_text": list_to_text(parameter_type),
        "difficulty": difficulty,
        "library_tier": library_tier,
        "source_ids": source_ids,
        "source_names": source_names,
        "source_name": pick_first(source_names),
        "source_urls": source_urls,
        "source_url": pick_first(source_urls),
        "source_levels": source_levels,
        "source_level": pick_first(source_levels, "unknown"),
        "metadata": metadata,
    }
    return normalized


def build_embedding_text(record: dict[str, Any], include_metadata: bool = True) -> str:
    """
    embedding_text 是真正送去 embedding 模型的文本。

    第一版可以将 metadata 轻量拼接进去，让向量更容易捕捉场景、参数和效果。
    Milvus 中仍然单独保存 metadata 字段，方便过滤。
    """
    content = record["content"]
    if not include_metadata:
        return content

    scene_type = record.get("scene_type", "general")
    subject = record.get("subject", "general")
    subject_motion = record.get("subject_motion", "unknown")
    lighting = record.get("lighting", "unknown")
    category = record.get("category", "")
    difficulty = record.get("difficulty", "")
    effect_type = ", ".join(record.get("effect_type", []))
    parameter_type = ", ".join(record.get("parameter_type", []))
    library_tier = record.get("library_tier", "")

    parts = [
        f"知识层级：{library_tier}",
        f"类别：{category}",
        f"场景：{scene_type}",
        f"主体：{subject}",
        f"主体运动：{subject_motion}",
        f"光线条件：{lighting}",
        f"难度：{difficulty}",
    ]
    if effect_type:
        parts.append(f"目标效果：{effect_type}")
    if parameter_type:
        parts.append(f"相关参数：{parameter_type}")
    parts.append(f"知识内容：{content}")

    return "\n".join(parts)


def load_and_prepare_records(
    main_file: Path,
    auxiliary_file: Path,
    max_records: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    main_raw = read_jsonl(main_file)
    auxiliary_raw = read_jsonl(auxiliary_file)

    records_by_id: dict[str, dict[str, Any]] = {}
    skipped_invalid = 0
    skipped_duplicate_aux = 0

    # 主库优先
    for raw in main_raw:
        record = normalize_record(raw, library_tier="core")
        if record is None:
            skipped_invalid += 1
            continue
        records_by_id[record["id"]] = record

    # 辅库遇到同 ID 时跳过，避免 core 和 auxiliary 重复
    for raw in auxiliary_raw:
        record = normalize_record(raw, library_tier="auxiliary")
        if record is None:
            skipped_invalid += 1
            continue
        if record["id"] in records_by_id:
            skipped_duplicate_aux += 1
            continue
        records_by_id[record["id"]] = record

    records = list(records_by_id.values())
    if max_records > 0:
        records = records[:max_records]

    stats = {
        "main_raw_count": len(main_raw),
        "auxiliary_raw_count": len(auxiliary_raw),
        "prepared_count": len(records),
        "skipped_invalid": skipped_invalid,
        "skipped_duplicate_aux": skipped_duplicate_aux,
        "core_count": sum(1 for r in records if r["library_tier"] == "core"),
        "auxiliary_count": sum(1 for r in records if r["library_tier"] == "auxiliary"),
    }
    return records, stats


def build_embedding_session(api_key: str) -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "Connection": "close",
        }
    )
    return session


def embed_texts_once(
    session: requests.Session,
    base_url: str,
    model: str,
    texts: list[str],
    timeout: int,
) -> list[list[float]]:
    endpoint = base_url.rstrip("/") + "/embeddings"
    payload = {
        "model": model,
        "input": texts,
    }
    response = session.post(endpoint, json=payload, timeout=timeout)
    if response.status_code >= 400:
        error_body = response.text.strip()
        if len(error_body) > 800:
            error_body = error_body[:800] + "..."
        raise RuntimeError(
            f"Embedding 接口请求失败: HTTP {response.status_code}; "
            f"endpoint={endpoint}; model={model}; response={error_body}"
        )
    data = response.json()

    embeddings_data = data.get("data")
    if not isinstance(embeddings_data, list):
        raise ValueError(f"Embedding 响应缺少 data 数组: {data}")

    # OpenAI 兼容格式通常按 index 返回，稳妥起见排序
    embeddings_data = sorted(embeddings_data, key=lambda item: item.get("index", 0))

    vectors: list[list[float]] = []
    for item in embeddings_data:
        embedding = item.get("embedding")
        if not isinstance(embedding, list):
            raise ValueError(f"Embedding 响应中存在非法 embedding: {item}")
        vectors.append([float(x) for x in embedding])

    if len(vectors) != len(texts):
        raise ValueError(f"Embedding 数量不匹配，输入 {len(texts)}，返回 {len(vectors)}")

    return vectors


def embed_texts_with_retry(
    session: requests.Session,
    base_url: str,
    model: str,
    texts: list[str],
    timeout: int,
    max_retries: int,
    retry_wait: float,
) -> list[list[float]]:
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            return embed_texts_once(
                session=session,
                base_url=base_url,
                model=model,
                texts=texts,
                timeout=timeout,
            )
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            print(f"[WARN] embedding 失败，准备重试 ({attempt}/{max_retries}): {exc}")
            if retry_wait > 0:
                time.sleep(retry_wait)

    assert last_error is not None
    raise last_error


def connect_milvus(host: str, port: str) -> None:
    if connections is None:
        raise ModuleNotFoundError("未安装 pymilvus，请先执行：pip install pymilvus")
    connections.connect(alias="default", host=host, port=port)


def create_collection(collection_name: str, dim: int, drop_existing: bool) -> Collection:
    if utility is None or FieldSchema is None or CollectionSchema is None or DataType is None:
        raise ModuleNotFoundError("未安装 pymilvus，请先执行：pip install pymilvus")
    if utility.has_collection(collection_name):
        if drop_existing:
            print(f"[INFO] 删除已有 collection: {collection_name}")
            utility.drop_collection(collection_name)
        else:
            print(f"[INFO] 使用已有 collection: {collection_name}")
            collection = Collection(collection_name)
            expected_fields = {
                "id",
                "content",
                "embedding_text",
                "category",
                "scene_type",
                "subject",
                "subject_motion",
                "lighting",
                "difficulty",
                "library_tier",
                "effect_type",
                "effect_type_text",
                "parameter_type",
                "parameter_type_text",
                "source_ids",
                "source_names",
                "source_name",
                "source_urls",
                "source_url",
                "source_levels",
                "source_level",
                "metadata",
                "dense_vector",
            }
            existing_fields = {field.name for field in collection.schema.fields}
            missing_fields = sorted(expected_fields - existing_fields)
            if missing_fields:
                raise RuntimeError(
                    "已有 collection schema 与当前脚本不一致，缺少字段："
                    f"{missing_fields}。请确认旧数据不需要后，使用 --drop-existing 重建。"
                )
            return collection

    fields = [
        FieldSchema(
            name="id",
            dtype=DataType.VARCHAR,
            is_primary=True,
            auto_id=False,
            max_length=256,
        ),
        FieldSchema(
            name="content",
            dtype=DataType.VARCHAR,
            max_length=MAX_VARCHAR_LENGTH,
        ),
        FieldSchema(
            name="embedding_text",
            dtype=DataType.VARCHAR,
            max_length=MAX_VARCHAR_LENGTH,
        ),
        FieldSchema(
            name="category",
            dtype=DataType.VARCHAR,
            max_length=64,
        ),
        FieldSchema(
            name="scene_type",
            dtype=DataType.VARCHAR,
            max_length=128,
        ),
        FieldSchema(
            name="subject",
            dtype=DataType.VARCHAR,
            max_length=128,
        ),
        FieldSchema(
            name="subject_motion",
            dtype=DataType.VARCHAR,
            max_length=64,
        ),
        FieldSchema(
            name="lighting",
            dtype=DataType.VARCHAR,
            max_length=128,
        ),
        FieldSchema(
            name="difficulty",
            dtype=DataType.VARCHAR,
            max_length=64,
        ),
        FieldSchema(
            name="library_tier",
            dtype=DataType.VARCHAR,
            max_length=32,
        ),
        FieldSchema(
            name="effect_type",
            dtype=DataType.JSON,
        ),
        FieldSchema(
            name="effect_type_text",
            dtype=DataType.VARCHAR,
            max_length=512,
        ),
        FieldSchema(
            name="parameter_type",
            dtype=DataType.JSON,
        ),
        FieldSchema(
            name="parameter_type_text",
            dtype=DataType.VARCHAR,
            max_length=512,
        ),
        FieldSchema(
            name="source_ids",
            dtype=DataType.JSON,
        ),
        FieldSchema(
            name="source_names",
            dtype=DataType.JSON,
        ),
        FieldSchema(
            name="source_name",
            dtype=DataType.VARCHAR,
            max_length=256,
        ),
        FieldSchema(
            name="source_urls",
            dtype=DataType.JSON,
        ),
        FieldSchema(
            name="source_url",
            dtype=DataType.VARCHAR,
            max_length=2048,
        ),
        FieldSchema(
            name="source_levels",
            dtype=DataType.JSON,
        ),
        FieldSchema(
            name="source_level",
            dtype=DataType.VARCHAR,
            max_length=64,
        ),
        FieldSchema(
            name="metadata",
            dtype=DataType.JSON,
        ),
        FieldSchema(
            name="dense_vector",
            dtype=DataType.FLOAT_VECTOR,
            dim=dim,
        ),
    ]

    schema = CollectionSchema(
        fields=fields,
        description="PhotoRAG photography knowledge base",
        enable_dynamic_field=False,
    )

    collection = Collection(
        name=collection_name,
        schema=schema,
        using="default",
        shards_num=2,
    )

    print(f"[INFO] 创建 collection: {collection_name}, dim={dim}")
    return collection


def create_vector_index(collection: Collection) -> None:
    existing_indexes = collection.indexes
    if existing_indexes:
        print("[INFO] collection 已存在索引，跳过创建索引。")
        return

    index_params = {
        "index_type": "HNSW",
        "metric_type": "COSINE",
        "params": {
            "M": 8,
            "efConstruction": 64,
        },
    }

    print("[INFO] 创建向量索引 HNSW/COSINE")
    collection.create_index(
        field_name="dense_vector",
        index_params=index_params,
    )


def chunk_list(items: list[Any], batch_size: int) -> list[list[Any]]:
    return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]


def insert_batch(collection: Collection, records: list[dict[str, Any]], vectors: list[list[float]]) -> None:
    if len(records) != len(vectors):
        raise ValueError("records 和 vectors 数量不一致")

    embedding_texts = [r["embedding_text"] for r in records]
    data = [
        [r["id"] for r in records],
        [r["content"] for r in records],
        embedding_texts,
        [r["category"] for r in records],
        [r["scene_type"] for r in records],
        [r["subject"] for r in records],
        [r["subject_motion"] for r in records],
        [r["lighting"] for r in records],
        [r["difficulty"] for r in records],
        [r["library_tier"] for r in records],
        [r["effect_type"] for r in records],
        [r["effect_type_text"] for r in records],
        [r["parameter_type"] for r in records],
        [r["parameter_type_text"] for r in records],
        [r["source_ids"] for r in records],
        [r["source_names"] for r in records],
        [r["source_name"] for r in records],
        [r["source_urls"] for r in records],
        [r["source_url"] for r in records],
        [r["source_levels"] for r in records],
        [r["source_level"] for r in records],
        [r["metadata"] for r in records],
        vectors,
    ]

    collection.insert(data)


def write_report(report_file: Path, report: dict[str, Any]) -> None:
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_collection_count(collection: Collection) -> int:
    collection.flush()
    return collection.num_entities


def run_search_test(
    collection: Collection,
    session: requests.Session,
    base_url: str,
    model: str,
    query: str,
    timeout: int,
    max_retries: int,
    retry_wait: float,
) -> list[dict[str, Any]]:
    query_vector = embed_texts_with_retry(
        session=session,
        base_url=base_url,
        model=model,
        texts=[query],
        timeout=timeout,
        max_retries=max_retries,
        retry_wait=retry_wait,
    )[0]

    collection.load()

    search_params = {
        "metric_type": "COSINE",
        "params": {
            "ef": 64,
        },
    }

    results = collection.search(
        data=[query_vector],
        anns_field="dense_vector",
        param=search_params,
        limit=5,
        expr='library_tier == "core"',
        output_fields=[
            "id",
            "content",
            "embedding_text",
            "category",
            "scene_type",
            "subject",
            "subject_motion",
            "lighting",
            "parameter_type",
            "parameter_type_text",
            "effect_type",
            "effect_type_text",
            "library_tier",
            "source_name",
            "source_level",
            "source_urls",
            "metadata",
        ],
    )

    hits: list[dict[str, Any]] = []
    for hit in results[0]:
        entity = hit.entity
        hits.append(
            {
                "score": float(hit.score),
                "id": entity.get("id"),
                "scene_type": entity.get("scene_type"),
                "subject": entity.get("subject"),
                "subject_motion": entity.get("subject_motion"),
                "lighting": entity.get("lighting"),
                "library_tier": entity.get("library_tier"),
                "parameter_type": entity.get("parameter_type"),
                "parameter_type_text": entity.get("parameter_type_text"),
                "effect_type": entity.get("effect_type"),
                "effect_type_text": entity.get("effect_type_text"),
                "content": entity.get("content"),
                "source_name": entity.get("source_name"),
                "source_level": entity.get("source_level"),
                "source_urls": entity.get("source_urls"),
            }
        )
    return hits


def main() -> None:
    args = parse_args()
    if args.batch_size > MAX_EMBEDDING_BATCH_SIZE:
        print(
            f"[WARN] 当前 embedding 模型单批最多支持 {MAX_EMBEDDING_BATCH_SIZE} 条，"
            f"已将 batch_size 从 {args.batch_size} 调整为 {MAX_EMBEDDING_BATCH_SIZE}。"
        )
        args.batch_size = MAX_EMBEDDING_BATCH_SIZE

    records, prepare_stats = load_and_prepare_records(
        main_file=Path(args.main_file),
        auxiliary_file=Path(args.auxiliary_file),
        max_records=args.max_records,
    )

    print("[INFO] 数据准备完成")
    print(json.dumps(prepare_stats, ensure_ascii=False, indent=2))

    if not records:
        raise ValueError("没有可入库记录。")

    include_metadata = not args.no_metadata_in_embedding
    for record in records:
        record["embedding_text"] = truncate_text(
            build_embedding_text(record, include_metadata=include_metadata),
            MAX_VARCHAR_LENGTH,
        )

    if args.dry_run:
        report = {
            "mode": "dry_run",
            "prepare_stats": prepare_stats,
            "include_metadata_in_embedding": include_metadata,
            "sample_records": records[:3],
        }
        write_report(Path(args.report_file), report)
        print(f"[INFO] dry-run 完成，报告已写入: {args.report_file}")
        return

    if not args.api_key:
        raise ValueError("未提供 API Key，请通过 --api-key、OPENAI_API_KEY 或 LLM_API_KEY 传入。")

    embedding_session = build_embedding_session(args.api_key)

    # 先取第一条生成 embedding，用于确定向量维度
    first_vector = embed_texts_with_retry(
        session=embedding_session,
        base_url=args.base_url,
        model=args.embedding_model,
        texts=[records[0]["embedding_text"]],
        timeout=args.request_timeout,
        max_retries=args.max_retries,
        retry_wait=args.retry_wait,
    )[0]

    dim = len(first_vector)
    print(f"[INFO] embedding dim = {dim}")

    connect_milvus(args.milvus_host, args.milvus_port)
    collection = create_collection(
        collection_name=args.collection_name,
        dim=dim,
        drop_existing=args.drop_existing,
    )
    create_vector_index(collection)

    inserted = 0
    batches = chunk_list(records, max(1, args.batch_size))

    for batch_index, batch in enumerate(batches, start=1):
        print(f"[INFO] 入库批次 {batch_index}/{len(batches)}，数量 {len(batch)}")

        texts = [
            record["embedding_text"]
            for record in batch
        ]

        # 如果第一条记录也在第一批里，仍然重新算一次，逻辑更简单。
        vectors = embed_texts_with_retry(
            session=embedding_session,
            base_url=args.base_url,
            model=args.embedding_model,
            texts=texts,
            timeout=args.request_timeout,
            max_retries=args.max_retries,
            retry_wait=args.retry_wait,
        )

        insert_batch(collection, batch, vectors)
        inserted += len(batch)

    collection.flush()
    collection.load()

    total_entities = get_collection_count(collection)

    report: dict[str, Any] = {
        "mode": "ingest",
        "collection_name": args.collection_name,
        "embedding_model": args.embedding_model,
        "embedding_dim": dim,
        "prepare_stats": prepare_stats,
        "inserted": inserted,
        "collection_num_entities": total_entities,
        "include_metadata_in_embedding": include_metadata,
    }

    if args.run_search_test:
        try:
            hits = run_search_test(
                collection=collection,
                session=embedding_session,
                base_url=args.base_url,
                model=args.embedding_model,
                query=args.test_query,
                timeout=args.request_timeout,
                max_retries=args.max_retries,
                retry_wait=args.retry_wait,
            )
            report["search_test"] = {
                "query": args.test_query,
                "hits": hits,
            }
            print("[INFO] 检索测试结果：")
            print(json.dumps(hits, ensure_ascii=False, indent=2))
        except Exception as exc:
            report["search_test_error"] = str(exc)
            print(f"[WARN] 检索测试失败: {exc}")

    write_report(Path(args.report_file), report)
    print(f"[INFO] 入库完成，报告已写入: {args.report_file}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断。")
        sys.exit(130)

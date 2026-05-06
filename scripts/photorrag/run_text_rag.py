#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""CLI entry point for the PhotoRAG text MVP.

Usage:
python .\scripts\photorrag\run_text_rag.py --question "晚上街边拍人像，背景有霓虹灯，想要电影感，怎么调？"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photorrag.config import PhotoRAGConfig
from photorrag.pipeline import PhotoRAGPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 PhotoRAG 纯文本 RAG 参数建议流程。")
    parser.add_argument("--question", "-q", default="", help="用户摄影问题。")
    parser.add_argument("--interactive", "-i", action="store_true", help="进入交互模式。")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON，而不是 Markdown。")
    parser.add_argument("--output", "-o", default="", help="可选：把输出写入指定文件。")
    parser.add_argument("--top-k-per-query", type=int, default=0, help="每条 query 的 Milvus 召回数量。")
    parser.add_argument("--final-top-k", type=int, default=0, help="最终保留的证据数量。")
    parser.add_argument("--collection-name", default="", help="覆盖 Milvus collection 名称。")
    parser.add_argument("--milvus-host", default="", help="覆盖 Milvus host。")
    parser.add_argument("--milvus-port", default="", help="覆盖 Milvus port。")
    parser.add_argument("--llm-model", default="", help="覆盖文本生成模型名称，例如 qwen-plus。")
    parser.add_argument("--core-only", action="store_true", help="只检索 core 知识。")
    parser.add_argument("--no-bm25", action="store_true", help="关闭 BM25，只使用 Milvus dense retrieval。")
    parser.add_argument(
        "--metadata-filter-mode",
        choices=["soft", "hard", "off"],
        default="",
        help="metadata filter 模式：soft 默认只影响排序，hard 做检索前过滤，off 关闭。",
    )
    parser.add_argument("--no-heuristic-fallback", action="store_true", help="LLM 输出失败时不启用规则兜底。")
    parser.add_argument("--no-model-only-fallback", action="store_true", help="无可靠检索证据时不启用大模型自有知识回答。")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> PhotoRAGConfig:
    config = PhotoRAGConfig()
    if args.top_k_per_query > 0:
        config.top_k_per_query = args.top_k_per_query
    if args.final_top_k > 0:
        config.final_top_k = args.final_top_k
    if args.collection_name:
        config.collection_name = args.collection_name
    if args.milvus_host:
        config.milvus_host = args.milvus_host
    if args.milvus_port:
        config.milvus_port = args.milvus_port
    if args.llm_model:
        config.llm_model = args.llm_model
    if args.core_only:
        config.search_core_only = True
    if args.no_bm25:
        config.enable_bm25 = False
    if args.metadata_filter_mode:
        config.metadata_filter_mode = args.metadata_filter_mode
    if args.no_heuristic_fallback:
        config.allow_heuristic_fallback = False
    if args.no_model_only_fallback:
        config.allow_model_only_fallback = False
    return config


def emit(text: str, output_path: str) -> None:
    print(text)
    if output_path:
        Path(output_path).write_text(text, encoding="utf-8")


def run_once(pipeline: PhotoRAGPipeline, question: str, as_json: bool, output_path: str = "") -> None:
    result = pipeline.run(question)
    if as_json:
        text = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    else:
        text = result.final_markdown
    emit(text, output_path)


def main() -> None:
    args = parse_args()
    pipeline = PhotoRAGPipeline(build_config(args))

    if args.interactive:
        print("PhotoRAG 交互模式。输入 exit / quit 退出。")
        while True:
            question = input("\n用户问题> ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                continue
            run_once(pipeline, question, as_json=args.json)
        return

    question = args.question.strip()
    if not question:
        question = input("请输入摄影参数问题：").strip()
    run_once(pipeline, question, as_json=args.json, output_path=args.output)


if __name__ == "__main__":
    main()

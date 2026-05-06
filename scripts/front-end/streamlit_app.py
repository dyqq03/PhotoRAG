#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Streamlit interface for the phase-one and phase-two PhotoRAG pipeline."""
#python.exe -m streamlit run "E:\Desktop\实习项目\RAG_摄影参数\scripts\front-end\streamlit_app.py"
from __future__ import annotations

from dataclasses import dataclass
from html import escape as html_escape
import json
import os
import requests
import sys
from pathlib import Path
from typing import Any

import streamlit as st


SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_ROOT = SCRIPT_DIR.parent
PROJECT_ROOT = SCRIPTS_ROOT.parent
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from photorrag.config import PhotoRAGConfig
from photorrag.constants import PARAMETER_CN_NAMES
from photorrag.image_utils import save_uploaded_image
from photorrag.pipeline import PhotoRAGPipeline
from photorrag.serialization import followup_result_from_dict, pipeline_result_from_dict
from photorrag.schemas import FollowupResult, PipelineResult


DEFAULT_QUESTION = "晚上街边拍人像，背景有霓虹灯，想要背景虚化和电影感，手持 50mm，怎么调参数？"
DEFAULT_BACKEND_URL = os.getenv("PHOTORAG_API_BASE_URL", "http://127.0.0.1:8000")


@dataclass(slots=True)
class FrontendRuntime:
    use_api: bool
    backend_base_url: str
    request_timeout: int
    local_config: PhotoRAGConfig


def main() -> None:
    st.set_page_config(
        page_title="PhotoRAG",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_style()

    init_session_state()
    runtime = render_sidebar()
    render_header()

    question, uploaded_file = render_input()

    run_clicked = st.button("生成参数建议", type="primary", use_container_width=True)
    if run_clicked:
        if not question.strip() and uploaded_file is None:
            st.session_state.last_error = "请输入摄影场景，或上传一张照片。"
            st.session_state.last_result = None
        else:
            with st.spinner("正在解析场景、读取 EXIF、分析图片并执行规则引擎..."):
                try:
                    if runtime.use_api:
                        response = api_analyze(runtime, question, uploaded_file)
                        st.session_state.last_result = pipeline_result_from_dict(response["result"])
                        st.session_state.last_session_id = response["session_id"]
                        st.session_state.last_image_path = response["result"].get("image_path", "")
                    else:
                        pipeline = PhotoRAGPipeline(runtime.local_config)
                        if uploaded_file is not None:
                            image_path = save_uploaded_image(uploaded_file, PROJECT_ROOT / "data" / "uploaded_images")
                            st.session_state.last_result = pipeline.run_multimodal(question, str(image_path))
                            st.session_state.last_image_path = str(image_path)
                            st.session_state.last_session_id = ""
                        else:
                            st.session_state.last_result = pipeline.run(question)
                            st.session_state.last_image_path = ""
                            st.session_state.last_session_id = ""
                    st.session_state.followup_messages = []
                    st.session_state.followup_error = ""
                    st.session_state.followup_question = ""
                    st.session_state.feedback_error = ""
                    st.session_state.feedback_success = ""
                    st.session_state.last_error = ""
                except Exception as exc:  # pragma: no cover - UI guard
                    st.session_state.last_result = None
                    st.session_state.last_error = f"{type(exc).__name__}: {exc}"

    if st.session_state.last_error:
        st.error(st.session_state.last_error)

    result = st.session_state.last_result
    if result:
        render_result(result, runtime)
    else:
        render_empty_state()


def init_session_state() -> None:
    defaults = {
        "last_result": None,
        "last_error": "",
        "last_session_id": "",
        "last_image_path": "",
        "followup_messages": [],
        "followup_error": "",
        "followup_question": "",
        "feedback_error": "",
        "feedback_success": "",
        "history_items": [],
        "history_error": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_sidebar() -> FrontendRuntime:
    config = PhotoRAGConfig()

    with st.sidebar:
        st.subheader("后端连接")
        use_api = st.checkbox("通过 FastAPI 后端运行", value=True)
        backend_base_url = st.text_input("API Base URL", value=DEFAULT_BACKEND_URL)
        request_timeout = st.slider("API 超时秒数", 30, 300, 180, 10)

        if use_api:
            render_history_sidebar(backend_base_url.strip(), request_timeout)
        else:
            st.divider()
            st.subheader("本地调试配置")

            llm_api_key = st.text_input("LLM API Key", value=config.llm_api_key, type="password")
            llm_base_url = st.text_input("LLM Base URL", value=config.llm_base_url)
            llm_model = st.text_input("LLM 模型", value=config.llm_model)

            st.divider()
            enable_vision = st.checkbox("启用视觉模型", value=config.enable_vision)
            vision_api_key = st.text_input("Vision API Key", value=config.vision_api_key, type="password")
            vision_base_url = st.text_input("Vision Base URL", value=config.vision_base_url)
            vision_model = st.text_input("Vision 模型", value=config.vision_model)

            st.divider()
            embedding_api_key = st.text_input("Embedding API Key", value=config.embedding_api_key, type="password")
            embedding_base_url = st.text_input("Embedding Base URL", value=config.embedding_base_url)
            embedding_model = st.text_input("Embedding 模型", value=config.embedding_model)

            st.divider()
            milvus_host = st.text_input("Milvus Host", value=config.milvus_host)
            milvus_port = st.text_input("Milvus Port", value=config.milvus_port)
            collection_name = st.text_input("Collection", value=config.collection_name)

            st.divider()
            top_k_per_query = st.slider("每条 Query 召回数量", 1, 20, config.top_k_per_query)
            final_top_k = st.slider("最终证据数量", 1, 20, config.final_top_k)
            min_evidence_score = st.slider("最低证据分数", 0.0, 1.0, config.min_evidence_score, 0.01)

            enable_bm25 = st.checkbox("启用 BM25 混合检索", value=config.enable_bm25)
            bm25_top_k_per_query = st.slider("BM25 每条 Query 召回数量", 1, 30, config.bm25_top_k_per_query)
            metadata_mode_options = {
                "soft": "软过滤：只影响排序",
                "hard": "硬过滤：检索前过滤",
                "off": "关闭 metadata 过滤",
            }
            metadata_filter_mode = st.selectbox(
                "Metadata Filter",
                options=list(metadata_mode_options.keys()),
                index=list(metadata_mode_options.keys()).index(config.metadata_filter_mode)
                if config.metadata_filter_mode in metadata_mode_options
                else 0,
                format_func=lambda value: metadata_mode_options[value],
            )
            search_core_only = st.checkbox("只检索 core 知识", value=config.search_core_only)
            allow_heuristic_fallback = st.checkbox("启用启发式兜底", value=config.allow_heuristic_fallback)
            allow_model_only_fallback = st.checkbox("无证据时允许模型保守回答", value=config.allow_model_only_fallback)

            config.llm_api_key = llm_api_key.strip()
            config.llm_base_url = llm_base_url.strip()
            config.llm_model = llm_model.strip()
            config.enable_vision = enable_vision
            config.vision_api_key = vision_api_key.strip()
            config.vision_base_url = vision_base_url.strip()
            config.vision_model = vision_model.strip()
            config.embedding_api_key = embedding_api_key.strip()
            config.embedding_base_url = embedding_base_url.strip()
            config.embedding_model = embedding_model.strip()
            config.milvus_host = milvus_host.strip()
            config.milvus_port = milvus_port.strip()
            config.collection_name = collection_name.strip()
            config.top_k_per_query = top_k_per_query
            config.final_top_k = final_top_k
            config.min_evidence_score = min_evidence_score
            config.enable_bm25 = enable_bm25
            config.bm25_top_k_per_query = bm25_top_k_per_query
            config.metadata_filter_mode = metadata_filter_mode
            config.search_core_only = search_core_only
            config.allow_heuristic_fallback = allow_heuristic_fallback
            config.allow_model_only_fallback = allow_model_only_fallback

    return FrontendRuntime(
        use_api=use_api,
        backend_base_url=backend_base_url.strip().rstrip("/"),
        request_timeout=request_timeout,
        local_config=config,
    )


def render_header() -> None:
    st.title("PhotoRAG 摄影参数调节")
    st.caption("FastAPI 后端 + SQLite 历史/反馈 + 文本/图片 Agentic RAG")


def render_input() -> tuple[str, Any | None]:
    if "question" not in st.session_state:
        st.session_state.question = ""

    examples = [
        "晚上街边拍人像，背景有霓虹灯，想要背景虚化和电影感，手持 50mm，怎么调参数？",
        "拍运动中的宠物总是糊，白天户外，应该怎么调？",
        "白天拍风景，希望前景和远处都清楚，参数怎么设置？",
        "室内演唱会拍人，灯光很暗但动作比较多，怎么调？",
    ]
    left, right = st.columns([2, 1])
    with left:
        cols = st.columns(2)
        for index, example in enumerate(examples):
            col = cols[index % 2]
            if col.button(shorten(example, 24), use_container_width=True):
                st.session_state.question = example

        question = st.text_area(
            "摄影问题 / 图片目标",
            key="question",
            height=130,
            placeholder="描述场景、光线、主体、目标效果、器材或当前问题。只上传图片也可以。",
        )

    with right:
        uploaded_file = st.file_uploader(
            "上传照片",
            type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
            accept_multiple_files=False,
        )
        if uploaded_file is not None:
            st.image(uploaded_file, caption="待分析照片", use_container_width=True)
        else:
            st.caption("可选：上传照片后会读取 EXIF，并在视觉模型可用时分析画面。")

    return question, uploaded_file


def render_history_sidebar(backend_base_url: str, request_timeout: int) -> None:
    st.divider()
    st.subheader("历史记录")
    if st.button("刷新历史", use_container_width=True):
        try:
            runtime = FrontendRuntime(
                use_api=True,
                backend_base_url=backend_base_url.rstrip("/"),
                request_timeout=request_timeout,
                local_config=PhotoRAGConfig(),
            )
            st.session_state.history_items = api_list_history(runtime)
            st.session_state.history_error = ""
        except Exception as exc:  # pragma: no cover - UI guard
            st.session_state.history_error = f"{type(exc).__name__}: {exc}"

    if st.session_state.history_error:
        st.warning(st.session_state.history_error)

    items = st.session_state.history_items
    if not items:
        st.caption("暂无已加载的历史记录。")
        return

    labels = [format_history_item(item) for item in items]
    selected_index = st.selectbox(
        "选择会话",
        list(range(len(items))),
        format_func=lambda index: labels[index],
    )
    selected_item = items[selected_index]
    load_col, delete_col = st.columns(2)
    if load_col.button("载入会话", use_container_width=True):
        try:
            runtime = FrontendRuntime(
                use_api=True,
                backend_base_url=backend_base_url.rstrip("/"),
                request_timeout=request_timeout,
                local_config=PhotoRAGConfig(),
            )
            detail = api_get_history_detail(runtime, selected_item["id"])
            st.session_state.last_result = pipeline_result_from_dict(detail["session"]["result"])
            st.session_state.last_session_id = detail["session"]["id"]
            st.session_state.followup_messages = [
                followup_result_from_dict(item["response"]) for item in detail.get("followups", [])
            ]
            st.session_state.last_error = ""
            rerun_app()
        except Exception as exc:  # pragma: no cover - UI guard
            st.session_state.history_error = f"{type(exc).__name__}: {exc}"

    confirm_delete = st.checkbox("确认删除选中会话")
    if delete_col.button("删除会话", use_container_width=True, disabled=not confirm_delete):
        try:
            runtime = FrontendRuntime(
                use_api=True,
                backend_base_url=backend_base_url.rstrip("/"),
                request_timeout=request_timeout,
                local_config=PhotoRAGConfig(),
            )
            api_delete_history(runtime, selected_item["id"])
            st.session_state.history_items = api_list_history(runtime)
            if st.session_state.get("last_session_id") == selected_item["id"]:
                st.session_state.last_result = None
                st.session_state.last_session_id = ""
                st.session_state.followup_messages = []
            st.session_state.history_error = ""
            rerun_app()
        except Exception as exc:  # pragma: no cover - UI guard
            st.session_state.history_error = f"{type(exc).__name__}: {exc}"


def api_analyze(runtime: FrontendRuntime, question: str, uploaded_file: Any | None) -> dict[str, Any]:
    if uploaded_file is None:
        return api_request(
            runtime,
            "POST",
            "/api/analyze/text",
            json_payload={"text": question},
        )

    files = {
        "image": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }
    return api_request(
        runtime,
        "POST",
        "/api/analyze/image",
        data={"user_goal": question},
        files=files,
    )


def api_followup(
    *,
    runtime: FrontendRuntime,
    question: str,
    session_id: str,
    previous_result: PipelineResult,
    followup_history: list[FollowupResult],
) -> dict[str, Any]:
    return api_request(
        runtime,
        "POST",
        "/api/followup",
        json_payload={
            "question": question,
            "session_id": session_id or None,
            "previous_result": previous_result.to_dict(),
            "followup_history": [item.to_dict() for item in followup_history],
        },
    )


def api_post_feedback(runtime: FrontendRuntime, session_id: str, rating: int, comment: str) -> dict[str, Any]:
    return api_request(
        runtime,
        "POST",
        "/api/feedback",
        json_payload={"session_id": session_id, "rating": rating, "comment": comment},
    )


def api_list_history(runtime: FrontendRuntime) -> list[dict[str, Any]]:
    data = api_request(runtime, "GET", "/api/history?limit=30")
    return data.get("items") or []


def api_get_history_detail(runtime: FrontendRuntime, session_id: str) -> dict[str, Any]:
    return api_request(runtime, "GET", f"/api/history/{session_id}")


def api_delete_history(runtime: FrontendRuntime, session_id: str) -> dict[str, Any]:
    return api_request(runtime, "DELETE", f"/api/history/{session_id}")


def api_request(
    runtime: FrontendRuntime,
    method: str,
    path: str,
    json_payload: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = runtime.backend_base_url.rstrip("/") + path
    response = requests.request(
        method,
        url,
        json=json_payload,
        data=data,
        files=files,
        timeout=runtime.request_timeout,
    )
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except Exception:
            detail = response.text
        raise RuntimeError(f"HTTP {response.status_code}: {detail}")
    return response.json()


def format_history_item(item: dict[str, Any]) -> str:
    question = shorten(str(item.get("user_input") or ""), 22)
    scene = item.get("scene_type") or "unknown"
    created_at = str(item.get("created_at") or "")[:19].replace("T", " ")
    return f"{created_at} | {scene} | {question}"


def render_empty_state() -> None:
    st.info("输入摄影场景或上传照片后生成结果。")


def render_result(result: PipelineResult, runtime: FrontendRuntime) -> None:
    data = result.to_dict()

    render_summary(result)
    tabs = st.tabs(["参数建议", "当前照片诊断", "EXIF 信息", "视觉分析", "规则引擎", "检索证据", "自检", "原始 JSON"])

    with tabs[0]:
        render_advice(result)
    with tabs[1]:
        render_image_diagnosis(data.get("image_diagnosis"), data.get("image_path", ""))
    with tabs[2]:
        render_exif_info(data.get("exif_info"))
    with tabs[3]:
        render_vision_analysis(data.get("vision_analysis"))
    with tabs[4]:
        render_rules(data.get("rule_recommendation", {}))
    with tabs[5]:
        render_evidences(data.get("evidences", []), result.evidence_context)
    with tabs[6]:
        render_self_check(data.get("self_check", {}))
    with tabs[7]:
        st.json(data, expanded=False)

    render_feedback_panel(runtime)
    render_followup_panel(result, runtime)


def render_summary(result: PipelineResult) -> None:
    scene = result.scene
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("场景", scene.scene_type)
    col2.metric("光线", scene.lighting)
    col3.metric("模式", _mode_label(result.input_mode))
    col4.metric("证据", str(len(result.evidences)))
    col5.metric("自检", "通过" if result.self_check.passed else "需检查")


def render_advice(result: PipelineResult) -> None:
    advice = result.advice
    if advice.scene_judgement:
        st.markdown(f"**场景判断：** {advice.scene_judgement}")

    if advice.assumptions:
        with st.expander("假设", expanded=False):
            for item in advice.assumptions:
                st.markdown(f"- {item}")

    parameter_rows = []
    for item in advice.recommended_parameters:
        parameter_rows.append(
            {
                "参数": PARAMETER_CN_NAMES.get(item.normalized_parameter, item.parameter),
                "建议": item.value,
                "原因": item.reason,
                "风险": item.risk or "-",
            }
        )
    if parameter_rows:
        st.table(parameter_rows)
    else:
        st.warning("未生成可靠参数表。")

    col1, col2 = st.columns(2)
    with col1:
        render_numbered_list("调参优先级", advice.priority)
    with col2:
        render_bullet_list("风险提醒", advice.risks)

    render_bullet_list("替代方案", advice.alternatives)

    with st.expander("完整 Markdown 输出", expanded=False):
        st.markdown(result.final_markdown)


def render_rules(rule: dict[str, Any]) -> None:
    recommended = rule.get("recommended_range") or {}
    hard_constraints = rule.get("hard_constraints") or {}
    conflicts = rule.get("conflicts") or []
    warnings = rule.get("warnings") or []
    applied_rules = rule.get("applied_rules") or []
    diagnosis = rule.get("diagnosis") or []

    if recommended:
        rows = [
            {"参数": PARAMETER_CN_NAMES.get(key, key), "推荐范围": value}
            for key, value in recommended.items()
        ]
        st.table(rows)

    if hard_constraints:
        render_key_value_list("硬约束", hard_constraints)
    render_bullet_list("冲突提醒", conflicts)
    render_bullet_list("规则风险", warnings)

    col1, col2 = st.columns(2)
    with col1:
        render_bullet_list("应用规则", applied_rules)
    with col2:
        render_bullet_list("诊断依据", diagnosis)


def render_image_diagnosis(diagnosis: dict[str, Any] | None, image_path: str = "") -> None:
    if image_path and Path(image_path).exists():
        st.image(image_path, caption="已分析照片", use_container_width=True)

    if not diagnosis:
        st.info("当前没有图片诊断结果。")
        return

    st.metric("诊断等级", diagnosis.get("severity", "unknown"))
    current_parameters = diagnosis.get("current_parameters") or {}
    if current_parameters:
        rows = [{"项目": key, "当前值": value} for key, value in current_parameters.items()]
        st.table(rows)
    elif not diagnosis.get("has_current_parameters"):
        st.info("未读取到可比较的 EXIF 当前参数。")

    render_bullet_list("视觉/画质问题", diagnosis.get("issues") or [])
    render_bullet_list("参数不匹配", diagnosis.get("parameter_mismatches") or [])
    render_bullet_list("建议修正", diagnosis.get("suggested_fixes") or [])
    render_bullet_list("诊断假设", diagnosis.get("assumptions") or [])


def render_exif_info(exif: dict[str, Any] | None) -> None:
    if not exif:
        st.info("未上传图片，因此没有 EXIF 信息。")
        return

    if exif.get("has_exif"):
        st.success("已读取 EXIF。")
    else:
        st.warning("未读取到 EXIF。")

    labels = {
        "camera_model": "相机",
        "lens_model": "镜头",
        "focal_length": "焦距",
        "focal_length_35mm": "等效焦距",
        "aperture": "光圈",
        "shutter_speed": "快门速度",
        "iso": "ISO",
        "exposure_compensation": "曝光补偿",
        "white_balance": "白平衡",
        "flash": "闪光灯",
        "metering_mode": "测光模式",
        "datetime_original": "拍摄时间",
        "image_width": "图片宽度",
        "image_height": "图片高度",
    }
    rows = [
        {"字段": label, "值": exif.get(key, "unknown")}
        for key, label in labels.items()
        if exif.get(key, "unknown") not in {"", None}
    ]
    st.table(rows)
    render_bullet_list("缺失字段", exif.get("missing_fields") or [])
    render_bullet_list("EXIF 提醒", exif.get("warnings") or [])


def render_vision_analysis(vision: dict[str, Any] | None) -> None:
    if not vision:
        st.info("未上传图片，因此没有视觉分析结果。")
        return
    if not vision.get("enabled", True):
        st.warning(vision.get("error") or "视觉分析未启用。")
        return
    if vision.get("error"):
        st.warning(vision["error"])
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("视觉场景", vision.get("scene_type", "unknown"))
    col2.metric("光线", vision.get("lighting", "unknown"))
    col3.metric("主体", vision.get("subject", "unknown"))
    col4.metric("置信度", f"{float(vision.get('confidence') or 0.0):.2f}")
    st.markdown(f"**运动状态：** {vision.get('subject_motion', 'unknown')}")
    st.markdown(f"**背景：** {vision.get('background', 'unknown')}")
    st.markdown(f"**曝光判断：** {vision.get('exposure_quality', 'unknown')}")
    st.markdown(f"**偏色判断：** {vision.get('color_cast', 'unknown')}")
    st.markdown(f"**模糊原因：** {vision.get('blur_reason', 'unknown')}")
    render_bullet_list("画质问题", vision.get("image_quality_issue") or [])
    render_bullet_list("推断目标", vision.get("inferred_effect") or [])


def render_evidences(evidences: list[dict[str, Any]], evidence_context: str) -> None:
    if not evidences:
        st.info("当前没有可展示的检索证据。")
        if evidence_context:
            st.code(evidence_context)
        return

    rows = []
    for index, item in enumerate(evidences, start=1):
        rows.append(
            {
                "编号": f"E{index}",
                "ID": item.get("id", ""),
                "分数": round(float(item.get("final_score") or 0.0), 4),
                "检索方式": ", ".join((item.get("metadata") or {}).get("retrieval_sources") or []),
                "场景": item.get("scene_type", ""),
                "参数": ", ".join(item.get("parameter_type") or []),
                "来源": item.get("source_name", ""),
            }
        )
    st.table(rows)

    with st.expander("证据上下文", expanded=False):
        st.code(evidence_context or "无", language="text")


def render_self_check(self_check: dict[str, Any]) -> None:
    passed = bool(self_check.get("passed"))
    if passed:
        st.success("自检通过。")
    else:
        st.warning("自检发现需要关注的项目。")

    render_bullet_list("参数与规则提醒", self_check.get("warnings") or [])
    render_bullet_list("缺失参数", self_check.get("missing_parameters") or [])
    render_bullet_list("证据提醒", self_check.get("evidence_warnings") or [])


def render_feedback_panel(runtime: FrontendRuntime) -> None:
    st.divider()
    st.subheader("用户反馈")
    session_id = st.session_state.get("last_session_id", "")
    if not runtime.use_api:
        st.caption("本地调试模式不会写入 SQLite。切换到 FastAPI 后端运行即可记录反馈。")
        return
    if not session_id:
        st.caption("当前结果还没有历史会话 ID，无法提交反馈。")
        return

    col1, col2 = st.columns([1, 3])
    with col1:
        rating = st.slider("评分", 1, 5, 5)
    with col2:
        comment = st.text_input("反馈备注", placeholder="例如：参数建议有帮助，但希望解释更多白平衡。")

    if st.button("提交反馈", type="secondary", use_container_width=True):
        try:
            api_post_feedback(runtime, session_id, rating, comment)
            st.session_state.feedback_success = "反馈已保存到本地 SQLite。"
            st.session_state.feedback_error = ""
        except Exception as exc:  # pragma: no cover - UI guard
            st.session_state.feedback_error = f"{type(exc).__name__}: {exc}"
            st.session_state.feedback_success = ""

    if st.session_state.feedback_success:
        st.success(st.session_state.feedback_success)
    if st.session_state.feedback_error:
        st.warning(st.session_state.feedback_error)


def render_followup_panel(result: PipelineResult, runtime: FrontendRuntime) -> None:
    st.divider()
    st.subheader("继续追问")
    st.caption("追问只输出相对上一次完整回答的更新部分，适合补充镜头、焦距、当前参数或进一步细化设置。")

    suggestions = result.followup_suggestions
    if suggestions:
        st.markdown("**可以继续问：**")
        cols = st.columns(min(3, len(suggestions)))
        for index, suggestion in enumerate(suggestions):
            col = cols[index % len(cols)]
            if col.button(suggestion, key=f"followup_suggestion_{index}", use_container_width=True):
                st.session_state.followup_question = suggestion

    messages: list[FollowupResult] = st.session_state.followup_messages
    for index, message in enumerate(messages, start=1):
        with st.expander(f"追问 {index}：{shorten(message.question, 36)}", expanded=index == len(messages)):
            render_inline_text("你", message.question)
            render_inline_text("PhotoRAG", message.answer)
            render_followup_update_details(message)

    followup_text = st.text_area(
        "追问框",
        key="followup_question",
        height=96,
        placeholder="例如：我用 50mm f/1.8，手持拍，能把参数范围再收窄一点吗？",
    )
    submit_followup = st.button("发送追问", type="secondary", use_container_width=True)
    if submit_followup:
        if not followup_text.strip():
            st.session_state.followup_error = "请输入追问内容。"
        else:
            with st.spinner("正在基于上一次回答生成增量更新..."):
                try:
                    if runtime.use_api:
                        response = api_followup(
                            runtime=runtime,
                            question=followup_text,
                            session_id=st.session_state.get("last_session_id", ""),
                            previous_result=result,
                            followup_history=messages,
                        )
                        followup_result = followup_result_from_dict(response["followup"])
                    else:
                        pipeline = PhotoRAGPipeline(runtime.local_config)
                        followup_result = pipeline.run_followup(
                            followup_input=followup_text,
                            previous_result=result,
                            followup_history=messages,
                        )
                    st.session_state.followup_messages = [*messages, followup_result]
                    st.session_state.followup_error = ""
                    rerun_app()
                except Exception as exc:  # pragma: no cover - UI guard
                    st.session_state.followup_error = f"{type(exc).__name__}: {exc}"

    if st.session_state.followup_error:
        st.warning(st.session_state.followup_error)


def render_followup_update_details(message: FollowupResult) -> None:
    if message.updated_parameters:
        rows = [
            {
                "参数": PARAMETER_CN_NAMES.get(item.normalized_parameter, item.parameter),
                "更新建议": item.value,
                "原因": item.reason,
                "风险": item.risk or "-",
            }
            for item in message.updated_parameters
        ]
        st.table(rows)

    col1, col2 = st.columns(2)
    with col1:
        render_bullet_list("追问假设", message.assumptions)
    with col2:
        render_bullet_list("追问提醒", message.warnings)

    if message.references:
        render_bullet_list("引用依据", message.references)
    st.caption(f"追问路径：{message.route}；是否触发重新检索：{'是' if message.needs_full_rerun else '否'}")


def render_inline_text(label: str, text: Any) -> None:
    """安全展示用户/模型文本，避免参数范围里的 ~ 被 Markdown 当成删除线。

    Streamlit 的 ``st.markdown`` 会解析 Markdown。摄影参数经常出现
    ``ISO 3200~12800``、``f/1.8~f/2.8`` 这样的范围写法，连续追问时一段文本里
    可能出现多个 ``~``，容易被误渲染成删除线。这里用 HTML 转义展示动态文本，
    只保留标签加粗，正文不再参与 Markdown 解析。
    """

    safe_label = html_escape(str(label))
    safe_text = html_escape(str(text))
    st.markdown(f"<p><strong>{safe_label}：</strong> {safe_text}</p>", unsafe_allow_html=True)


def render_bullet_list(title: str, items: list[Any]) -> None:
    st.markdown(f"**{title}**")
    if not items:
        st.caption("无")
        return
    for item in items:
        st.markdown(f"- {item}")


def render_numbered_list(title: str, items: list[Any]) -> None:
    st.markdown(f"**{title}**")
    if not items:
        st.caption("无")
        return
    for index, item in enumerate(items, start=1):
        st.markdown(f"{index}. {item}")


def render_key_value_list(title: str, items: dict[str, Any]) -> None:
    st.markdown(f"**{title}**")
    if not items:
        st.caption("无")
        return
    for key, value in items.items():
        st.markdown(f"- {PARAMETER_CN_NAMES.get(key, key)}：{value}")


def shorten(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max_chars - 1] + "..."


def _mode_label(mode: str) -> str:
    return {
        "text": "文本",
        "image": "图片",
        "multimodal": "图文",
    }.get(mode, mode or "unknown")


def inject_style() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }
        div[data-testid="stMetric"] {
            border: 1px solid #e6e8eb;
            border-radius: 8px;
            padding: 12px 14px;
            background: #fbfbfc;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.05rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 6px;
            padding: 8px 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def running_with_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except Exception:  # pragma: no cover - streamlit internal path differs by version
        try:
            from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
        except Exception:
            return False
    try:
        return get_script_run_ctx(suppress_warning=True) is not None
    except TypeError:  # pragma: no cover - older streamlit versions
        return get_script_run_ctx() is not None


def rerun_app() -> None:
    if hasattr(st, "rerun"):
        st.rerun()
    elif hasattr(st, "experimental_rerun"):  # pragma: no cover - old Streamlit
        st.experimental_rerun()


def print_launch_help() -> None:
    script_path = Path(__file__).resolve()
    print("这是一个 Streamlit 页面，不能用 python 直接运行。")
    print()
    print("请在项目根目录运行：")
    print(f"python -m streamlit run \"{script_path}\"")
    print()
    print("或者使用当前环境的 python：")
    print(f"E:/anaconda3/envs/learn1/python.exe -m streamlit run \"{script_path}\"")


if __name__ == "__main__":
    if running_with_streamlit():
        main()
    else:
        print_launch_help()

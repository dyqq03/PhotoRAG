#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LangGraph-based PhotoRAG orchestration.

这个文件是项目学习 LangGraph 的主入口。对外仍然保留原来的
``PhotoRAGPipeline.run()`` 和 ``PhotoRAGPipeline.run_multimodal()``，所以前端、
CLI 和测试不用改变；内部则从“手写线性调用”改成 LangGraph 的 StateGraph。
"""

from __future__ import annotations

from typing import Any, Literal

from .answer_generator import AnswerGenerator
from .config import PhotoRAGConfig
from .evidence_builder import EvidenceBuilder
from .exif_extractor import ExifExtractor
from .followup import DELTA_ONLY, FULL_RERUN, FollowupAssistant
from .image_diagnoser import ImageDiagnoser
from .llm_client import OpenAICompatibleClient
from .output_renderer import render_markdown
from .query_rewriter import QueryRewriter
from .retriever import MilvusRetriever
from .rule_engine import RuleEngine
from .scene_merger import SceneMerger
from .scene_parser import SceneParser
from .graph_state import PhotoRAGState
from .schemas import FollowupResult, PipelineResult
from .self_check import AnswerSelfChecker
from .vision_analyzer import VisionAnalyzer

try:
    from langgraph.graph import END, START, StateGraph
except ModuleNotFoundError as exc:  # pragma: no cover - depends on local environment
    raise ModuleNotFoundError(
        "当前 PhotoRAG 已经改为 LangGraph 编排。请先安装依赖：pip install -U langgraph"
    ) from exc


DEFAULT_IMAGE_ONLY_INPUT = "用户上传照片，希望基于当前照片获得拍摄参数改进建议。"


# 这些常量就是图里的节点名。统一放在这里，方便初学者对照 README 里的流程图。
VALIDATE_INPUT = "validate_input"
PARSE_TEXT_SCENE = "parse_text_scene"
PREPARE_MULTIMODAL_SCENE = "prepare_multimodal_scene"
REWRITE_QUERY = "rewrite_query"
RETRIEVE_EVIDENCE = "retrieve_evidence"
BUILD_EVIDENCE_CONTEXT = "build_evidence_context"
RUN_RULE_ENGINE = "run_rule_engine"
DIAGNOSE_IMAGE = "diagnose_image"
GENERATE_ANSWER = "generate_answer"
SELF_CHECK_ANSWER = "self_check_answer"
GENERATE_FOLLOWUP_SUGGESTIONS = "generate_followup_suggestions"
RENDER_OUTPUT = "render_output"

VALIDATE_FOLLOWUP = "validate_followup"
CLASSIFY_FOLLOWUP = "classify_followup"
PARSE_FOLLOWUP_SCENE = "parse_followup_scene"
REWRITE_FOLLOWUP_QUERY = "rewrite_followup_query"
RETRIEVE_FOLLOWUP_EVIDENCE = "retrieve_followup_evidence"
BUILD_FOLLOWUP_EVIDENCE_CONTEXT = "build_followup_evidence_context"
RUN_FOLLOWUP_RULE_ENGINE = "run_followup_rule_engine"
GENERATE_FOLLOWUP_ANSWER = "generate_followup_answer"


class PhotoRAGPipeline:
    def __init__(self, config: PhotoRAGConfig | None = None) -> None:
        self.config = config or PhotoRAGConfig()
        self.llm = OpenAICompatibleClient(self.config)
        self.scene_parser = SceneParser(self.llm, self.config)
        self.query_rewriter = QueryRewriter(self.llm, self.config)
        self.retriever = MilvusRetriever(self.llm, self.config)
        self.evidence_builder = EvidenceBuilder(max_chars=self.config.evidence_max_chars)
        self.answer_generator = AnswerGenerator(self.llm, self.config)
        self.rule_engine = RuleEngine()
        self.self_checker = AnswerSelfChecker()
        self.exif_extractor = ExifExtractor()
        self.vision_analyzer = VisionAnalyzer(self.llm, self.config)
        self.scene_merger = SceneMerger()
        self.image_diagnoser = ImageDiagnoser()
        self.followup_assistant = FollowupAssistant(self.llm, self.config)
        self.graph = self._build_graph()
        self.followup_graph = self._build_followup_graph()

    def run(self, user_input: str) -> PipelineResult:
        """运行纯文本 RAG。

        这里不再手动一步步调用各组件，而是把初始 state 交给 LangGraph。
        图执行结束后，最终节点会在 state["result"] 中放入 PipelineResult。
        """

        final_state = self.graph.invoke({"user_input": user_input, "image_path": ""})
        return self._require(final_state, "result")

    def run_multimodal(self, user_input: str = "", image_path: str = "") -> PipelineResult:
        user_input = (user_input or "").strip()
        image_path = (image_path or "").strip()
        if not image_path:
            return self.run(user_input)

        final_state = self.graph.invoke({"user_input": user_input, "image_path": image_path})
        return self._require(final_state, "result")

    def run_followup(
        self,
        followup_input: str,
        previous_result: PipelineResult,
        followup_history: list[FollowupResult] | None = None,
    ) -> FollowupResult:
        """基于上一次完整回答运行追问图，只返回增量回答。

        这个方法是前端追问框的后端入口。它不会返回完整 ``PipelineResult``，
        因为追问场景下用户最需要的是“相对上次回答哪里变了”。
        """

        final_state = self.followup_graph.invoke(
            {
                "followup_input": followup_input,
                "previous_result": previous_result,
                "followup_history": followup_history or [],
            }
        )
        return self._require(final_state, "followup_result")

    def graph_mermaid(self) -> str:
        """返回当前 LangGraph 的 Mermaid 文本。

        这个方法不是业务必需，但非常适合学习和调试：把返回值粘到 Mermaid
        在线编辑器里，就能看到完整节点和分支。
        """

        return self.graph.get_graph().draw_mermaid()

    def followup_graph_mermaid(self) -> str:
        """返回追问图的 Mermaid 文本，方便对照学习轻量分支。"""

        return self.followup_graph.get_graph().draw_mermaid()

    def _build_graph(self) -> Any:
        """创建并编译 LangGraph。

        LangGraph 写法可以拆成三步：
        1. ``StateGraph(PhotoRAGState)``：声明共享状态结构。
        2. ``add_node`` / ``add_edge``：注册节点并连接执行顺序。
        3. ``compile``：把“图定义”编译成可以 ``invoke`` 的运行对象。
        """

        builder = StateGraph(PhotoRAGState)

        # 每个节点都是一个普通 Python 函数/方法：输入 state，返回要更新的字段。
        builder.add_node(VALIDATE_INPUT, self._validate_input)
        builder.add_node(PARSE_TEXT_SCENE, self._parse_text_scene)
        builder.add_node(PREPARE_MULTIMODAL_SCENE, self._prepare_multimodal_scene)
        builder.add_node(REWRITE_QUERY, self._rewrite_query)
        builder.add_node(RETRIEVE_EVIDENCE, self._retrieve_evidence)
        builder.add_node(BUILD_EVIDENCE_CONTEXT, self._build_evidence_context)
        builder.add_node(RUN_RULE_ENGINE, self._run_rule_engine)
        builder.add_node(DIAGNOSE_IMAGE, self._diagnose_image)
        builder.add_node(GENERATE_ANSWER, self._generate_answer)
        builder.add_node(SELF_CHECK_ANSWER, self._self_check_answer)
        builder.add_node(GENERATE_FOLLOWUP_SUGGESTIONS, self._generate_followup_suggestions)
        builder.add_node(RENDER_OUTPUT, self._render_output)

        # START / END 是 LangGraph 预置的起点和终点。
        builder.add_edge(START, VALIDATE_INPUT)

        # 条件边：同一个入口根据 state["image_path"] 分流到文本或图片流程。
        builder.add_conditional_edges(
            VALIDATE_INPUT,
            self._route_input_mode,
            {
                "text": PARSE_TEXT_SCENE,
                "multimodal": PREPARE_MULTIMODAL_SCENE,
            },
        )

        # 两条分支最终都会回到同一条 RAG 主干。
        builder.add_edge(PARSE_TEXT_SCENE, REWRITE_QUERY)
        builder.add_edge(PREPARE_MULTIMODAL_SCENE, REWRITE_QUERY)
        builder.add_edge(REWRITE_QUERY, RETRIEVE_EVIDENCE)
        builder.add_edge(RETRIEVE_EVIDENCE, BUILD_EVIDENCE_CONTEXT)
        builder.add_edge(BUILD_EVIDENCE_CONTEXT, RUN_RULE_ENGINE)

        # 图片流程要先做 EXIF/视觉诊断，再把诊断结论放进回答 prompt。
        builder.add_conditional_edges(
            RUN_RULE_ENGINE,
            self._route_after_rules,
            {
                "diagnose_image": DIAGNOSE_IMAGE,
                "generate_answer": GENERATE_ANSWER,
            },
        )
        builder.add_edge(DIAGNOSE_IMAGE, GENERATE_ANSWER)
        builder.add_edge(GENERATE_ANSWER, SELF_CHECK_ANSWER)
        builder.add_edge(SELF_CHECK_ANSWER, GENERATE_FOLLOWUP_SUGGESTIONS)
        builder.add_edge(GENERATE_FOLLOWUP_SUGGESTIONS, RENDER_OUTPUT)
        builder.add_edge(RENDER_OUTPUT, END)

        return builder.compile()

    def _build_followup_graph(self) -> Any:
        """创建追问专用 LangGraph。

        追问图比首次回答图更轻：
        - 默认走 ``delta_only``：只读取上次回答摘要，生成更新部分。
        - 明显改变场景时走 ``full_rerun``：重新解析、检索和跑规则，但最终仍只输出增量。
        """

        builder = StateGraph(PhotoRAGState)
        builder.add_node(VALIDATE_FOLLOWUP, self._validate_followup)
        builder.add_node(CLASSIFY_FOLLOWUP, self._classify_followup)
        builder.add_node(PARSE_FOLLOWUP_SCENE, self._parse_followup_scene)
        builder.add_node(REWRITE_FOLLOWUP_QUERY, self._rewrite_followup_query)
        builder.add_node(RETRIEVE_FOLLOWUP_EVIDENCE, self._retrieve_followup_evidence)
        builder.add_node(BUILD_FOLLOWUP_EVIDENCE_CONTEXT, self._build_followup_evidence_context)
        builder.add_node(RUN_FOLLOWUP_RULE_ENGINE, self._run_followup_rule_engine)
        builder.add_node(GENERATE_FOLLOWUP_ANSWER, self._generate_followup_answer)

        builder.add_edge(START, VALIDATE_FOLLOWUP)
        builder.add_edge(VALIDATE_FOLLOWUP, CLASSIFY_FOLLOWUP)
        builder.add_conditional_edges(
            CLASSIFY_FOLLOWUP,
            self._route_followup,
            {
                DELTA_ONLY: GENERATE_FOLLOWUP_ANSWER,
                FULL_RERUN: PARSE_FOLLOWUP_SCENE,
            },
        )
        builder.add_edge(PARSE_FOLLOWUP_SCENE, REWRITE_FOLLOWUP_QUERY)
        builder.add_edge(REWRITE_FOLLOWUP_QUERY, RETRIEVE_FOLLOWUP_EVIDENCE)
        builder.add_edge(RETRIEVE_FOLLOWUP_EVIDENCE, BUILD_FOLLOWUP_EVIDENCE_CONTEXT)
        builder.add_edge(BUILD_FOLLOWUP_EVIDENCE_CONTEXT, RUN_FOLLOWUP_RULE_ENGINE)
        builder.add_edge(RUN_FOLLOWUP_RULE_ENGINE, GENERATE_FOLLOWUP_ANSWER)
        builder.add_edge(GENERATE_FOLLOWUP_ANSWER, END)
        return builder.compile()

    def _validate_input(self, state: PhotoRAGState) -> PhotoRAGState:
        """清洗输入，并写入后续节点统一使用的 display_input/input_mode。"""

        user_input = (state.get("user_input") or "").strip()
        image_path = (state.get("image_path") or "").strip()
        if not user_input and not image_path:
            raise ValueError("用户问题不能为空。")

        if image_path:
            display_input = user_input or DEFAULT_IMAGE_ONLY_INPUT
            input_mode = "multimodal" if user_input else "image"
        else:
            display_input = user_input
            input_mode = "text"

        return {
            "user_input": user_input,
            "display_input": display_input,
            "image_path": image_path,
            "input_mode": input_mode,
        }

    @staticmethod
    def _route_input_mode(state: PhotoRAGState) -> Literal["text", "multimodal"]:
        """LangGraph 条件边函数：返回值决定下一步走哪个节点。"""

        return "multimodal" if state.get("image_path") else "text"

    def _parse_text_scene(self, state: PhotoRAGState) -> PhotoRAGState:
        """文本路径：把用户自然语言问题解析成结构化摄影场景。"""

        user_input = self._require(state, "user_input")
        return {"scene": self.scene_parser.parse(user_input)}

    def _prepare_multimodal_scene(self, state: PhotoRAGState) -> PhotoRAGState:
        """图片路径：融合用户目标、EXIF 和视觉模型结果，得到统一 scene。"""

        user_input = self._require(state, "user_input")
        image_path = self._require(state, "image_path")

        # 这里保持原有优先级：用户文字目标优先；没有文字时只依赖图片信息。
        text_scene = self.scene_parser.parse(user_input) if user_input else None
        exif_info = self.exif_extractor.extract(image_path)
        vision_analysis = self.vision_analyzer.analyze(
            image_path=image_path,
            user_goal=user_input,
            exif_info=exif_info,
        )
        scene = self.scene_merger.merge(
            user_input=user_input,
            text_scene=text_scene,
            exif_info=exif_info,
            vision=vision_analysis,
        )
        return {
            "text_scene": text_scene,
            "exif_info": exif_info,
            "vision_analysis": vision_analysis,
            "scene": scene,
        }

    def _rewrite_query(self, state: PhotoRAGState) -> PhotoRAGState:
        """把结构化 scene 改写成多条检索 query 和 metadata 软过滤条件。"""

        scene = self._require(state, "scene")
        return {"query_plan": self.query_rewriter.rewrite(scene)}

    def _retrieve_evidence(self, state: PhotoRAGState) -> PhotoRAGState:
        """调用 embedding + Milvus 检索，得到可引用的摄影知识证据。"""

        scene = self._require(state, "scene")
        query_plan = self._require(state, "query_plan")
        return {"evidences": self.retriever.retrieve(query_plan, scene)}

    def _build_evidence_context(self, state: PhotoRAGState) -> PhotoRAGState:
        """把检索证据压缩成 LLM prompt 里可直接使用的上下文文本。"""

        evidences = self._require(state, "evidences")
        return {"evidence_context": self.evidence_builder.build_context(evidences)}

    def _run_rule_engine(self, state: PhotoRAGState) -> PhotoRAGState:
        """执行确定性摄影规则，补充快门、光圈、ISO 等硬约束。"""

        scene = self._require(state, "scene")
        return {"rule_recommendation": self.rule_engine.evaluate(scene)}

    @staticmethod
    def _route_after_rules(state: PhotoRAGState) -> Literal["diagnose_image", "generate_answer"]:
        """图片流程需要先诊断当前照片；纯文本流程可以直接生成答案。"""

        return "diagnose_image" if state.get("image_path") else "generate_answer"

    def _diagnose_image(self, state: PhotoRAGState) -> PhotoRAGState:
        """对比 EXIF 当前参数和规则结果，生成图片诊断上下文。"""

        exif_info = self._require(state, "exif_info")
        vision_analysis = self._require(state, "vision_analysis")
        scene = self._require(state, "scene")
        rule_recommendation = self._require(state, "rule_recommendation")
        image_diagnosis = self.image_diagnoser.diagnose(
            exif_info=exif_info,
            vision=vision_analysis,
            scene=scene,
            rule=rule_recommendation,
        )
        multimodal_context = {
            "priority_policy": "用户明确目标 > EXIF真实参数及规则诊断 > 视觉模型判断 > 默认场景preset",
            "exif": exif_info.to_dict(),
            "vision_analysis": vision_analysis.to_dict(),
            "image_diagnosis": image_diagnosis.to_dict(),
        }
        return {
            "image_diagnosis": image_diagnosis,
            "multimodal_context": multimodal_context,
        }

    def _generate_answer(self, state: PhotoRAGState) -> PhotoRAGState:
        """让 LLM 基于证据、规则和可选图片诊断生成最终参数建议。"""

        advice = self.answer_generator.generate(
            self._require(state, "display_input"),
            self._require(state, "scene"),
            self._require(state, "evidence_context"),
            self._require(state, "evidences"),
            rule_recommendation=self._require(state, "rule_recommendation"),
            multimodal_context=state.get("multimodal_context"),
        )
        return {"advice": advice}

    def _self_check_answer(self, state: PhotoRAGState) -> PhotoRAGState:
        """回答生成后再做一次确定性自检，避免漏参数或违反规则硬约束。"""

        self_check = self.self_checker.check(
            self._require(state, "advice"),
            self._require(state, "scene"),
            self._require(state, "evidences"),
            self._require(state, "rule_recommendation"),
        )
        return {"self_check": self_check}

    def _generate_followup_suggestions(self, state: PhotoRAGState) -> PhotoRAGState:
        """首次完整回答后，生成轻量追问建议。

        这里使用 ``FollowupAssistant.suggest`` 的确定性逻辑，不调用 LLM。
        这样不会因为“可能有追问”而额外消耗一次模型 token。
        """

        preview_result = PipelineResult(
            user_input=self._require(state, "display_input"),
            scene=self._require(state, "scene"),
            query_plan=self._require(state, "query_plan"),
            evidences=self._require(state, "evidences"),
            evidence_context=self._require(state, "evidence_context"),
            rule_recommendation=self._require(state, "rule_recommendation"),
            advice=self._require(state, "advice"),
            self_check=self._require(state, "self_check"),
            final_markdown="",
            exif_info=state.get("exif_info"),
            vision_analysis=state.get("vision_analysis"),
            image_diagnosis=state.get("image_diagnosis"),
            input_mode=self._require(state, "input_mode"),
            image_path=state.get("image_path", ""),
        )
        return {"followup_suggestions": self.followup_assistant.suggest(preview_result)}

    def _render_output(self, state: PhotoRAGState) -> PhotoRAGState:
        """渲染 Markdown，并组装成原项目对外返回的 PipelineResult。"""

        display_input = self._require(state, "display_input")
        scene = self._require(state, "scene")
        query_plan = self._require(state, "query_plan")
        evidences = self._require(state, "evidences")
        evidence_context = self._require(state, "evidence_context")
        rule_recommendation = self._require(state, "rule_recommendation")
        advice = self._require(state, "advice")
        self_check = self._require(state, "self_check")
        exif_info = state.get("exif_info")
        vision_analysis = state.get("vision_analysis")
        image_diagnosis = state.get("image_diagnosis")

        final_markdown = render_markdown(
            user_input=display_input,
            scene=scene,
            query_plan=query_plan,
            evidences=evidences,
            rule_recommendation=rule_recommendation,
            advice=advice,
            self_check=self_check,
            exif_info=exif_info,
            vision_analysis=vision_analysis,
            image_diagnosis=image_diagnosis,
        )
        result = PipelineResult(
            user_input=display_input,
            scene=scene,
            query_plan=query_plan,
            evidences=evidences,
            evidence_context=evidence_context,
            rule_recommendation=rule_recommendation,
            advice=advice,
            self_check=self_check,
            final_markdown=final_markdown,
            exif_info=exif_info,
            vision_analysis=vision_analysis,
            image_diagnosis=image_diagnosis,
            input_mode=self._require(state, "input_mode"),
            image_path=state.get("image_path", ""),
            followup_suggestions=state.get("followup_suggestions", []),
        )
        return {"final_markdown": final_markdown, "result": result}

    def _validate_followup(self, state: PhotoRAGState) -> PhotoRAGState:
        """清洗追问输入，确认存在上一轮完整结果。"""

        followup_input = (state.get("followup_input") or "").strip()
        if not followup_input:
            raise ValueError("追问不能为空。")
        self._require(state, "previous_result")
        return {
            "followup_input": followup_input,
            "followup_history": state.get("followup_history", []),
        }

    def _classify_followup(self, state: PhotoRAGState) -> PhotoRAGState:
        """判断追问是轻量增量回答，还是需要重新解析/检索。"""

        route = self.followup_assistant.classify(
            self._require(state, "followup_input"),
            self._require(state, "previous_result"),
        )
        return {"followup_route": route}

    @staticmethod
    def _route_followup(state: PhotoRAGState) -> Literal["delta_only", "full_rerun"]:
        """追问图的条件边：决定是否走完整 RAG 子流程。"""

        return FULL_RERUN if state.get("followup_route") == FULL_RERUN else DELTA_ONLY

    def _parse_followup_scene(self, state: PhotoRAGState) -> PhotoRAGState:
        """场景变化追问：把原问题和追问合并后重新解析 scene。"""

        previous_result = self._require(state, "previous_result")
        followup_input = self._require(state, "followup_input")
        combined_input = (
            f"上一轮问题：{previous_result.user_input}\n"
            f"用户追问/修正：{followup_input}\n"
            "请以后者为准，保留仍然适用的器材和约束。"
        )
        return {"followup_scene": self.scene_parser.parse(combined_input)}

    def _rewrite_followup_query(self, state: PhotoRAGState) -> PhotoRAGState:
        """场景变化追问：为新 scene 生成新的检索 query。"""

        scene = self._require(state, "followup_scene")
        return {"followup_query_plan": self.query_rewriter.rewrite(scene)}

    def _retrieve_followup_evidence(self, state: PhotoRAGState) -> PhotoRAGState:
        """场景变化追问：重新检索与新 scene 相关的证据。"""

        scene = self._require(state, "followup_scene")
        query_plan = self._require(state, "followup_query_plan")
        return {"followup_evidences": self.retriever.retrieve(query_plan, scene)}

    def _build_followup_evidence_context(self, state: PhotoRAGState) -> PhotoRAGState:
        """场景变化追问：把新证据压缩成追问 prompt 上下文。"""

        evidences = self._require(state, "followup_evidences")
        return {
            "followup_evidence_context": self.evidence_builder.build_context(evidences),
        }

    def _run_followup_rule_engine(self, state: PhotoRAGState) -> PhotoRAGState:
        """场景变化追问：为新 scene 重新计算规则约束。"""

        scene = self._require(state, "followup_scene")
        return {"followup_rule_recommendation": self.rule_engine.evaluate(scene)}

    def _generate_followup_answer(self, state: PhotoRAGState) -> PhotoRAGState:
        """生成追问增量回答。无论是否重新检索，输出都保持轻量。"""

        route = state.get("followup_route", DELTA_ONLY)
        followup_evidences = state.get("followup_evidences") or []
        result = self.followup_assistant.answer(
            followup_input=self._require(state, "followup_input"),
            previous_result=self._require(state, "previous_result"),
            followup_history=state.get("followup_history", []),
            route=route,
            scene=state.get("followup_scene"),
            rule_recommendation=state.get("followup_rule_recommendation"),
            evidence_context=state.get("followup_evidence_context", ""),
            evidence_ids=[item.id for item in followup_evidences],
        )
        return {"followup_result": result}

    @staticmethod
    def _require(state: dict[str, Any], key: str) -> Any:
        """从 state 读取必需字段，缺失时给出更适合调试的错误。"""

        value = state.get(key)
        if value is None:
            raise RuntimeError(f"LangGraph state 缺少必需字段：{key}")
        return value

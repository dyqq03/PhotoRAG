import argparse
import json
import os
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


DEFAULT_INPUT_FILE = Path("photography_knowledge_raw.jsonl")
DEFAULT_OUTPUT_FILE = Path("photography_knowledge_cleaned.jsonl")
DEFAULT_REJECT_FILE = Path("data/photography_knowledge_rejected.json")
DEFAULT_REPORT_FILE = Path("data/photography_knowledge_clean_report.json")
DEFAULT_MODEL = "qwen3.5-plus-2026-02-15"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

VALID_CATEGORIES = {"scene", "effect", "parameter", "troubleshooting", "equipment", "composition"}
VALID_DIFFICULTIES = {"beginner", "intermediate", "advanced"}
VALID_SUBJECT_MOTION = {"static", "slow_motion", "fast_motion", "unknown"}
VALID_PARAMETER_TYPES = {
    "aperture",
    "shutter_speed",
    "iso",
    "white_balance",
    "exposure_compensation",
    "focus",
    "metering",
    "flash",
    "focal_length",
    "dynamic_range",
    "film_simulation",
    "tripod",
}


CLEANING_SYSTEM_PROMPT = """
你是一名摄影知识库清洗助手。

你的任务不是从网页重抽规则，而是对已经生成的摄影规则做第二轮高质量清洗。
请严格围绕“是否适合进入摄影参数调节知识库”来判断和改写。

清洗目标：
1. 保留真正有助于拍摄决策的知识，例如场景判断、参数范围、对焦建议、测光建议、白平衡建议、风险提醒、虚化控制、运动冻结、夜景拍摄、闪光灯使用等。
2. 删除低价值条目，例如：
   - 纯宣传性描述
   - 纯产品卖点介绍
   - 过于笼统的常识废话
   - 与摄影参数调节关联很弱的功能说明
   - 几乎没有检索价值的重复表达
3. 修正字段，使其更适合结构化检索。
4. 对保留的规则进行精炼重写，使其表述更具体、更稳定、更像知识库条目。

输出要求：
1. 只输出 JSON，不要输出解释、前言、代码块标记。
2. 输出格式固定为：
{
  "results": [
    {
      "raw_id": "",
      "keep": true,
      "reason": "",
      "cleaned_rule": {
        "id": "",
        "category": "",
        "scene_type": "",
        "subject": "",
        "subject_motion": "",
        "lighting": "",
        "effect_type": [],
        "parameter_type": [],
        "difficulty": "",
        "content": "",
        "source_name": "",
        "source_title": "",
        "source_url": "",
        "source_level": ""
      }
    }
  ]
}
3. raw_id 必须与输入中的原始规则 id 完全一致。
4. keep 为 false 时，cleaned_rule 仍然输出完整对象，但字段可尽量沿用原值；content 可保留原内容。
5. cleaned_rule.id 不要改写，直接沿用输入中的 id。
6. 字段约束如下：
   - category: 只能是 scene / effect / parameter / troubleshooting / equipment / composition
   - scene_type: 英文 snake_case；不确定时用 general
   - subject: 英文 snake_case；不确定时用 general
   - subject_motion: static / slow_motion / fast_motion / unknown
   - lighting: 英文 snake_case；不确定时用 unknown
   - effect_type: 数组，可为空
   - parameter_type: 元素尽量从 aperture / shutter_speed / iso / white_balance / exposure_compensation / focus / metering / flash / focal_length / dynamic_range / film_simulation / tripod 中选择；不确定时可留空
   - difficulty: 只能是 beginner / intermediate / advanced
7. content 要求：
   - 使用中文完整句子
   - 保持信息准确，不要杜撰
   - 尽量一条规则只表达一个核心知识点
   - 比原文更适合检索和复用
   - 删除品牌宣传口吻
8. 如果规则明显重复或价值过低，应设置 keep=false，并在 reason 中说明原因，例如：
   - 内容过泛
   - 宣传性过强
   - 与参数调节关联弱
   - 与已有规则语义重复
   - 标签明显不可靠且原文支持不足
""".strip()


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数。

    本脚本用于对第一轮抽取得到的 `photography_knowledge_raw.jsonl`
    进行第二轮清洗，产出更适合最终入库的高质量规则文件。

    Returns:
        argparse.Namespace: 解析后的命令行参数对象。
    """
    parser = argparse.ArgumentParser(
        description="清洗摄影规则 JSONL，产出更高质量的知识库规则。"
    )
    parser.add_argument(
        "--input-file",
        default=str(DEFAULT_INPUT_FILE),
        help="原始规则 JSONL 文件路径。",
    )
    parser.add_argument(
        "--output-file",
        default=str(DEFAULT_OUTPUT_FILE),
        help="清洗后规则 JSONL 输出路径。",
    )
    parser.add_argument(
        "--reject-file",
        default=str(DEFAULT_REJECT_FILE),
        help="被拒绝规则的日志文件路径。",
    )
    parser.add_argument(
        "--report-file",
        default=str(DEFAULT_REPORT_FILE),
        help="清洗任务统计报告文件路径。",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="用于规则清洗的大模型名称。",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL),
        help="模型服务 Base URL。",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("OPENAI_API_KEY", os.getenv("LLM_API_KEY", "")),
        help="模型服务 API Key；默认优先读取环境变量 OPENAI_API_KEY 或 LLM_API_KEY。",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=3,
        help="每批送入模型清洗的规则条数。",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="模型采样温度，清洗任务建议较低。",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=1.5,
        help="批次之间的等待时间，单位为秒。",
    )
    parser.add_argument(
        "--request-timeout",
        type=int,
        default=180,
        help="接口请求超时时间，单位为秒。",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="单批次调用模型失败后的最大重试次数。",
    )
    parser.add_argument(
        "--retry-wait",
        type=float,
        default=4.0,
        help="重试等待时间，单位为秒。",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="是否覆盖已有清洗结果。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只运行清洗流程并打印统计报告，不写出结果文件。",
    )
    parser.add_argument(
        "--split-failed-batches",
        action="store_true",
        default=True,
        help="如果整批清洗失败，则先按单条重试，再决定是否拒绝。",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="最多处理多少条原始规则；0 表示处理全部。",
    )
    return parser.parse_args()


def load_jsonl_records(file_path: Path) -> list[dict[str, Any]]:
    """
    读取 JSONL 规则文件。

    Args:
        file_path (Path): 输入 JSONL 文件路径。

    Returns:
        list[dict[str, Any]]: 解析后的规则列表。
    """
    records: list[dict[str, Any]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            continue
        records.append(json.loads(stripped_line))
    return records


def load_processed_ids(output_file: Path, overwrite: bool) -> set[str]:
    """
    从已有清洗结果中恢复已经处理过的规则 id。

    该函数用于支持断点续跑。如果上一次任务中途停止，
    下一次运行时可以跳过已经写入 cleaned 文件的规则，
    避免重复调用模型和重复写入结果。

    Args:
        output_file (Path): 清洗后 JSONL 输出文件路径。
        overwrite (bool): 是否覆盖已有输出。

    Returns:
        set[str]: 已处理规则 id 集合。
    """
    if overwrite or not output_file.exists():
        return set()

    processed_ids: set[str] = set()
    for line in output_file.read_text(encoding="utf-8").splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            continue
        try:
            record = json.loads(stripped_line)
        except json.JSONDecodeError:
            continue
        record_id = str(record.get("id", "")).strip()
        if record_id:
            processed_ids.add(record_id)
    return processed_ids


def load_existing_rejections(reject_file: Path, overwrite: bool) -> list[dict[str, Any]]:
    """
    读取已有拒绝日志。

    该函数用于断点续跑时恢复已经完成判断的拒绝记录。
    如果用户指定覆盖模式，则忽略旧日志，从空列表开始。

    Args:
        reject_file (Path): 拒绝日志文件路径。
        overwrite (bool): 是否覆盖已有结果。

    Returns:
        list[dict[str, Any]]: 已有拒绝记录列表。
    """
    if overwrite or not reject_file.exists():
        return []

    try:
        payload = json.loads(reject_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return payload if isinstance(payload, list) else []


def is_retryable_rejection(record: dict[str, Any]) -> bool:
    """
    判断拒绝记录是否属于临时失败，后续运行时应允许重试。

    模型调用失败、批次失败、单条处理失败通常是网络或服务端临时问题，
    不应该被当成永久处理完成。其他由模型语义判断、本地校验、重复检测产生的
    拒绝记录，则可以视为已经处理过。

    Args:
        record (dict[str, Any]): 拒绝日志记录。

    Returns:
        bool: 如果该拒绝记录适合后续重试，则返回 True。
    """
    stage = str(record.get("stage", ""))
    reason = str(record.get("reason", ""))
    retry_stages = {"model_cleaning_single"}
    if stage in retry_stages:
        return True
    return "失败" in reason and stage.startswith("model_cleaning")


def load_processed_rejected_ids(reject_file: Path, overwrite: bool) -> set[str]:
    """
    从已有拒绝日志中恢复已经完成处理的 raw_id 集合。

    注意：临时模型调用失败类记录不会算作已完成，
    这样下次运行时这些规则仍会被重新尝试。

    Args:
        reject_file (Path): 拒绝日志文件路径。
        overwrite (bool): 是否覆盖已有结果。

    Returns:
        set[str]: 已经完成拒绝判断的规则 id 集合。
    """
    processed_ids: set[str] = set()
    for record in load_existing_rejections(reject_file, overwrite):
        if is_retryable_rejection(record):
            continue
        raw_id = str(record.get("raw_id", "")).strip()
        if raw_id:
            processed_ids.add(raw_id)
    return processed_ids


def load_existing_cleaned_records(output_file: Path, overwrite: bool) -> list[dict[str, Any]]:
    """
    读取已有 cleaned 规则，用于恢复累计统计和内容去重集合。

    Args:
        output_file (Path): cleaned JSONL 输出文件路径。
        overwrite (bool): 是否覆盖已有结果。

    Returns:
        list[dict[str, Any]]: 已有 cleaned 规则列表。
    """
    if overwrite or not output_file.exists():
        return []
    return load_jsonl_records(output_file)


def remove_existing_outputs(paths: list[Path]) -> None:
    """
    覆盖模式下删除旧输出文件。

    这一步只在用户显式传入 `--overwrite` 时执行，
    用于确保本次运行不会把新旧结果混在一起。

    Args:
        paths (list[Path]): 需要清理的输出文件路径列表。
    """
    for path in paths:
        if path.exists():
            path.unlink()


def build_session(api_key: str) -> requests.Session:
    """
    构建用于调用大模型接口的 HTTP Session。

    Args:
        api_key (str): 模型服务 API Key。

    Returns:
        requests.Session: 已配置认证信息的会话对象。
    """
    session = requests.Session()
    session.headers.update(
        {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "Connection": "close",
        }
    )
    return session


def normalize_text_for_dedup(text: str) -> str:
    """
    对文本做轻量标准化，用于本地重复检测。

    Args:
        text (str): 原始文本。

    Returns:
        str: 规范化后的文本。
    """
    normalized = str(text).strip().lower()
    normalized = re.sub(r"\s+", "", normalized)
    normalized = normalized.replace("，", ",").replace("。", ".")
    return normalized


def local_prefilter(
    records: list[dict[str, Any]],
    processed_ids: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    在调用大模型前做一轮本地预过滤。

    这一步只处理非常明确的低质量情况，例如：
    - 已经处理过
    - 缺少 id
    - content 为空
    - content 过短
    - 完全重复的文本

    这样能减少模型调用量，把模型预算留给更值得判断的规则。

    Args:
        records (list[dict[str, Any]]): 原始规则列表。
        processed_ids (set[str]): 已经写入 cleaned 文件的规则 id 集合。

    Returns:
        tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            - 需要继续送模型清洗的规则列表
            - 被本地直接拒绝的规则日志列表
    """
    kept_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    seen_contents: set[str] = set()

    for record in records:
        record_id = str(record.get("id", "")).strip()
        if not record_id:
            rejected_records.append(
                build_reject_record(record, reason="缺少 id，无法追踪清洗结果", stage="local_prefilter")
            )
            continue
        if record_id in processed_ids:
            continue

        content = str(record.get("content", "")).strip()
        if len(content) < 15:
            rejected_records.append(
                build_reject_record(record, reason="内容过短，缺少有效知识信息", stage="local_prefilter")
            )
            continue

        normalized_content = normalize_text_for_dedup(content)
        if normalized_content in seen_contents:
            rejected_records.append(
                build_reject_record(record, reason="与前序规则内容完全重复", stage="local_prefilter")
            )
            continue

        seen_contents.add(normalized_content)
        kept_records.append(record)

    return kept_records, rejected_records


def build_reject_record(
    record: dict[str, Any],
    reason: str,
    stage: str,
    model_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    构造被拒绝规则的日志记录。

    Args:
        record (dict[str, Any]): 原始规则对象。
        reason (str): 拒绝原因。
        stage (str): 拒绝阶段。
        model_result (dict[str, Any] | None): 模型返回的单条结果，可为空。

    Returns:
        dict[str, Any]: 拒绝日志对象。
    """
    return {
        "raw_id": record.get("id", ""),
        "reason": reason,
        "stage": stage,
        "content": record.get("content", ""),
        "source_url": record.get("source_url", ""),
        "page_file": record.get("page_file", ""),
        "record": record,
        "model_result": model_result or {},
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def chunk_records(records: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    """
    按指定大小切分规则列表。

    Args:
        records (list[dict[str, Any]]): 原始规则列表。
        batch_size (int): 每批大小。

    Returns:
        list[list[dict[str, Any]]]: 批次列表。
    """
    return [records[index:index + batch_size] for index in range(0, len(records), batch_size)]


def build_user_prompt(batch_records: list[dict[str, Any]]) -> str:
    """
    构造发送给模型的批量清洗提示词。

    Args:
        batch_records (list[dict[str, Any]]): 当前批次规则列表。

    Returns:
        str: 用户提示词。
    """
    payload = []
    for record in batch_records:
        payload.append(
            {
                "id": record.get("id", ""),
                "category": record.get("category", ""),
                "scene_type": record.get("scene_type", ""),
                "subject": record.get("subject", "general"),
                "subject_motion": record.get("subject_motion", "unknown"),
                "lighting": record.get("lighting", "unknown"),
                "effect_type": record.get("effect_type", []),
                "parameter_type": record.get("parameter_type", []),
                "difficulty": record.get("difficulty", "beginner"),
                "content": record.get("content", ""),
                "source_name": record.get("source_name", ""),
                "source_title": record.get("source_title", ""),
                "source_url": record.get("source_url", ""),
                "source_level": record.get("source_level", ""),
            }
        )

    return (
        "请对下面这批摄影规则进行第二轮高质量清洗，并返回清洗结果。\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def call_cleaning_model(
    session: requests.Session,
    base_url: str,
    model: str,
    user_prompt: str,
    temperature: float,
    timeout: int,
) -> str:
    """
    调用大模型接口执行规则清洗。

    Args:
        session (requests.Session): HTTP 会话对象。
        base_url (str): 模型服务地址。
        model (str): 模型名称。
        user_prompt (str): 用户提示词。
        temperature (float): 采样温度。
        timeout (int): 请求超时时间。

    Returns:
        str: 模型返回文本。
    """
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": CLEANING_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    response = session.post(endpoint, json=payload, timeout=(30, timeout))
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


def call_cleaning_model_with_retry(
    session: requests.Session,
    args: argparse.Namespace,
    user_prompt: str,
) -> str:
    """
    带重试地调用规则清洗模型。

    Args:
        session (requests.Session): HTTP 会话对象。
        args (argparse.Namespace): 脚本参数。
        user_prompt (str): 用户提示词。

    Returns:
        str: 模型返回文本。

    Raises:
        Exception: 所有重试失败时抛出最后一次异常。
    """
    last_error: Exception | None = None
    max_retries = max(1, int(args.max_retries))

    for attempt in range(1, max_retries + 1):
        try:
            return call_cleaning_model(
                session=session,
                base_url=args.base_url,
                model=args.model,
                user_prompt=user_prompt,
                temperature=args.temperature,
                timeout=args.request_timeout,
            )
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            print(f"批次清洗失败，准备重试 ({attempt}/{max_retries})，原因：{exc}")
            try:
                session.close()
            except Exception:
                pass
            session = build_session(args.api_key)
            if args.retry_wait > 0:
                time.sleep(args.retry_wait)

    if last_error is not None:
        raise last_error
    raise RuntimeError("模型调用失败，且未捕获到明确异常。")


def strip_code_fence(text: str) -> str:
    """
    去除模型输出中可能出现的 Markdown 代码块包裹。

    Args:
        text (str): 原始文本。

    Returns:
        str: 去除代码块后的文本。
    """
    stripped = text.strip()
    stripped = re.sub(r"^```json\s*", "", stripped)
    stripped = re.sub(r"^```\s*", "", stripped)
    stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def parse_cleaning_results(response_text: str) -> list[dict[str, Any]]:
    """
    解析模型返回的清洗结果。

    Args:
        response_text (str): 模型原始响应文本。

    Returns:
        list[dict[str, Any]]: 清洗结果列表。
    """
    parsed = json.loads(strip_code_fence(response_text))
    if not isinstance(parsed, dict) or not isinstance(parsed.get("results"), list):
        raise ValueError(f"模型返回结构不符合预期: {response_text}")
    return parsed["results"]


def normalize_slug(value: Any, default: str) -> str:
    """
    规范化 slug 字段。

    Args:
        value (Any): 原始值。
        default (str): 默认值。

    Returns:
        str: 规范化后的 slug。
    """
    text = str(value).strip().lower() if value is not None else default
    text = text.replace("-", "_")
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^a-z0-9_]", "", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or default


def normalize_string(value: Any, default: str = "") -> str:
    """
    规范化普通字符串字段。

    Args:
        value (Any): 原始值。
        default (str): 默认值。

    Returns:
        str: 清洗后的字符串。
    """
    if value is None:
        return default
    text = str(value).strip()
    return text or default


def normalize_string_list(value: Any) -> list[str]:
    """
    规范化字符串数组字段。

    Args:
        value (Any): 原始值。

    Returns:
        list[str]: 规范化后的字符串列表。
    """
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]

    results: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        results.append(text)
    return results


def normalize_cleaned_rule(raw_result: dict[str, Any], original_record: dict[str, Any]) -> dict[str, Any]:
    """
    对模型返回的单条清洗结果做本地规范化。

    Args:
        raw_result (dict[str, Any]): 模型返回的单条结果。
        original_record (dict[str, Any]): 对应的原始规则。

    Returns:
        dict[str, Any]: 规范化后的规则对象。
    """
    cleaned_rule = raw_result.get("cleaned_rule", {}) if isinstance(raw_result.get("cleaned_rule"), dict) else {}
    content = normalize_string(cleaned_rule.get("content"), default=original_record.get("content", ""))
    content = re.sub(r"\s+", " ", content)
    category = normalize_slug(cleaned_rule.get("category"), default="parameter")
    if category not in VALID_CATEGORIES:
        category = "parameter"

    subject_motion = normalize_slug(cleaned_rule.get("subject_motion"), default="unknown")
    if subject_motion not in VALID_SUBJECT_MOTION:
        subject_motion = "unknown"

    difficulty = normalize_slug(cleaned_rule.get("difficulty"), default="beginner")
    if difficulty not in VALID_DIFFICULTIES:
        difficulty = "beginner"

    parameter_type = [
        item for item in normalize_string_list(cleaned_rule.get("parameter_type"))
        if item in VALID_PARAMETER_TYPES
    ]

    return {
        "id": normalize_string(cleaned_rule.get("id"), default=original_record.get("id", "")),
        "category": category,
        "scene_type": normalize_slug(cleaned_rule.get("scene_type"), default="general"),
        "subject": normalize_slug(cleaned_rule.get("subject"), default="general"),
        "subject_motion": subject_motion,
        "lighting": normalize_slug(cleaned_rule.get("lighting"), default="unknown"),
        "effect_type": normalize_string_list(cleaned_rule.get("effect_type")),
        "parameter_type": parameter_type,
        "difficulty": difficulty,
        "content": content,
        "source_name": normalize_string(cleaned_rule.get("source_name"), default=original_record.get("source_name", "")),
        "source_title": normalize_string(cleaned_rule.get("source_title"), default=original_record.get("source_title", "")),
        "source_url": normalize_string(cleaned_rule.get("source_url"), default=original_record.get("source_url", "")),
        "source_level": normalize_string(cleaned_rule.get("source_level"), default=original_record.get("source_level", "")),
        "page_file": original_record.get("page_file", ""),
        "raw_id": original_record.get("id", ""),
        "cleaned_at": datetime.now().strftime("%Y-%m-%d"),
    }


def is_valid_cleaned_rule(rule: dict[str, Any]) -> bool:
    """
    判断清洗后的规则是否满足基本入库要求。

    Args:
        rule (dict[str, Any]): 清洗后的规则对象。

    Returns:
        bool: 满足要求则返回 True。
    """
    if not rule.get("id") or not rule.get("content"):
        return False
    if len(rule["content"]) < 18:
        return False
    if rule.get("category") not in VALID_CATEGORIES:
        return False
    if rule.get("difficulty") not in VALID_DIFFICULTIES:
        return False
    if rule.get("subject_motion") not in VALID_SUBJECT_MOTION:
        return False
    if not isinstance(rule.get("effect_type"), list):
        return False
    if not isinstance(rule.get("parameter_type"), list):
        return False
    return True


def write_jsonl(file_path: Path, records: list[dict[str, Any]], overwrite: bool) -> None:
    """
    将规则列表写入 JSONL 文件。

    Args:
        file_path (Path): 输出文件路径。
        records (list[dict[str, Any]]): 规则列表。
        overwrite (bool): 是否覆盖已有输出。
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite or not file_path.exists() else "a"
    with file_path.open(mode, encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(file_path: Path, payload: Any) -> None:
    """
    将对象写入 JSON 文件。

    Args:
        file_path (Path): 输出文件路径。
        payload (Any): 待写入对象。
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_record_index(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """
    基于原始规则 id 构建索引，便于匹配清洗结果。

    Args:
        records (list[dict[str, Any]]): 原始规则列表。

    Returns:
        dict[str, dict[str, Any]]: 以 raw id 为键的索引字典。
    """
    return {record.get("id", ""): record for record in records if record.get("id")}


def clean_batch(
    session: requests.Session,
    args: argparse.Namespace,
    batch: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    清洗单个批次，并返回保留规则与拒绝日志。

    该函数参考 atomic rule 标注脚本的处理方式，要求模型输出必须覆盖当前批次
    的每一条输入规则。如果模型漏掉某个 raw_id，则直接抛错交给上层重试或拆单。

    Args:
        session (requests.Session): HTTP 会话对象。
        args (argparse.Namespace): 脚本参数。
        batch (list[dict[str, Any]]): 当前批次原始规则。

    Returns:
        tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            - 清洗后保留的规则列表；
            - 被拒绝的规则日志列表。
    """
    batch_index = build_record_index(batch)
    user_prompt = build_user_prompt(batch)
    response_text = call_cleaning_model_with_retry(session, args, user_prompt)
    results = parse_cleaning_results(response_text)

    result_index: dict[str, dict[str, Any]] = {}
    for result in results:
        raw_id = normalize_string(result.get("raw_id"), default="")
        if raw_id and raw_id in batch_index:
            result_index[raw_id] = result

    missing_ids = [record_id for record_id in batch_index if record_id not in result_index]
    if missing_ids:
        raise ValueError(f"模型输出漏掉 raw_id: {missing_ids}")

    cleaned_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []

    for raw_id, original_record in batch_index.items():
        result = result_index[raw_id]
        keep = bool(result.get("keep", False))
        reason = normalize_string(result.get("reason"), default="")

        if not keep:
            rejected_records.append(
                build_reject_record(
                    original_record,
                    reason=reason or "模型判定不适合进入最终知识库",
                    stage="model_cleaning",
                    model_result=result,
                )
            )
            continue

        cleaned_rule = normalize_cleaned_rule(result, original_record)
        if not is_valid_cleaned_rule(cleaned_rule):
            rejected_records.append(
                build_reject_record(
                    original_record,
                    reason="清洗后规则未通过本地校验",
                    stage="post_clean_validation",
                    model_result=result,
                )
            )
            continue

        cleaned_records.append(cleaned_rule)

    return cleaned_records, rejected_records


def clean_batch_with_fallback(
    session: requests.Session,
    args: argparse.Namespace,
    batch: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    在批次清洗外层增加失败降级机制。

    正常情况下优先整批清洗，以减少模型调用次数。
    如果整批失败，并且允许拆分失败批次，则改为逐条清洗，
    尽量保留批次中可以成功处理的规则。

    Args:
        session (requests.Session): HTTP 会话对象。
        args (argparse.Namespace): 脚本参数。
        batch (list[dict[str, Any]]): 当前批次原始规则。

    Returns:
        tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            - 清洗后保留的规则列表；
            - 被拒绝的规则日志列表。
    """
    try:
        return clean_batch(session, args, batch)
    except Exception as exc:
        if len(batch) <= 1 or not args.split_failed_batches:
            rejected = [
                build_reject_record(record, f"批次清洗失败：{exc}", "model_cleaning")
                for record in batch
            ]
            return [], rejected

        print(f"批次清洗失败，改为单条重试。原因：{exc}")
        cleaned_all: list[dict[str, Any]] = []
        rejected_all: list[dict[str, Any]] = []
        for record in batch:
            try:
                cleaned, rejected = clean_batch(session, args, [record])
                cleaned_all.extend(cleaned)
                rejected_all.extend(rejected)
            except Exception as single_exc:
                rejected_all.append(
                    build_reject_record(record, f"单条清洗失败：{single_exc}", "model_cleaning_single")
                )
            if args.sleep > 0:
                time.sleep(args.sleep)
        return cleaned_all, rejected_all


def add_report_counter(counter: Counter, value: Any) -> None:
    """
    向统计计数器中写入一个值或一组值。

    Args:
        counter (Counter): 目标计数器。
        value (Any): 待统计的字段值。
    """
    if isinstance(value, list):
        for item in value:
            counter[str(item)] += 1
    else:
        counter[str(value)] += 1


def build_report(
    total_input: int,
    skipped_processed: int,
    local_rejected: list[dict[str, Any]],
    cleaned: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    构建清洗任务统计报告。

    报告用于快速检查本次清洗质量，包括保留数量、拒绝数量、
    字段分布、拒绝阶段分布等信息。

    Args:
        total_input (int): 输入规则总数。
        skipped_processed (int): 因断点续跑跳过的规则数量。
        local_rejected (list[dict[str, Any]]): 本地预过滤拒绝记录。
        cleaned (list[dict[str, Any]]): 最终保留的清洗规则。
        rejected (list[dict[str, Any]]): 最终拒绝记录。

    Returns:
        dict[str, Any]: 统计报告对象。
    """
    category_counter: Counter = Counter()
    scene_counter: Counter = Counter()
    parameter_counter: Counter = Counter()
    effect_counter: Counter = Counter()
    difficulty_counter: Counter = Counter()

    for rule in cleaned:
        add_report_counter(category_counter, rule.get("category", ""))
        add_report_counter(scene_counter, rule.get("scene_type", ""))
        add_report_counter(parameter_counter, rule.get("parameter_type", []))
        add_report_counter(effect_counter, rule.get("effect_type", []))
        add_report_counter(difficulty_counter, rule.get("difficulty", ""))

    reject_stage_counter = Counter(record.get("stage", "unknown") for record in rejected)

    return {
        "total_input": total_input,
        "skipped_already_processed": skipped_processed,
        "local_rejected": len(local_rejected),
        "cleaned": len(cleaned),
        "rejected_total": len(rejected),
        "category_distribution": dict(category_counter.most_common()),
        "scene_type_distribution": dict(scene_counter.most_common()),
        "parameter_type_distribution": dict(parameter_counter.most_common()),
        "effect_type_distribution": dict(effect_counter.most_common()),
        "difficulty_distribution": dict(difficulty_counter.most_common()),
        "reject_stage_distribution": dict(reject_stage_counter.most_common()),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def main() -> None:
    """
    脚本主入口。

    主流程分为：
    1. 读取 raw 规则
    2. 恢复已有 cleaned/rejected 状态用于断点续跑
    3. 本地预过滤
    4. 按批次调用大模型做第二轮清洗
    5. 每完成一批就立即写出 cleaned、rejected 和 report
    """
    args = parse_args()

    if not args.api_key:
        raise ValueError("未提供 API Key，请通过 --api-key 或环境变量 OPENAI_API_KEY 传入。")

    input_file = Path(args.input_file)
    output_file = Path(args.output_file)
    reject_file = Path(args.reject_file)
    report_file = Path(args.report_file)

    if args.overwrite and not args.dry_run:
        remove_existing_outputs([output_file, reject_file, report_file])

    raw_records = load_jsonl_records(input_file)
    if args.max_records > 0:
        raw_records = raw_records[:args.max_records]

    existing_cleaned_records = load_existing_cleaned_records(output_file, args.overwrite)
    existing_rejected_records = [
        record for record in load_existing_rejections(reject_file, args.overwrite)
        if not is_retryable_rejection(record)
    ]
    processed_ids = load_processed_ids(output_file, args.overwrite)
    processed_ids.update(load_processed_rejected_ids(reject_file, args.overwrite))
    skipped_processed = sum(1 for record in raw_records if str(record.get("id", "")).strip() in processed_ids)

    records_to_clean, local_rejected = local_prefilter(raw_records, processed_ids)
    batches = chunk_records(records_to_clean, max(1, args.batch_size))
    session = build_session(args.api_key)

    cleaned_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = list(existing_rejected_records)
    rejected_records.extend(local_rejected)
    seen_cleaned_contents: set[str] = {
        normalize_text_for_dedup(record.get("content", ""))
        for record in existing_cleaned_records
        if record.get("content")
    }

    total_batches = len(batches)

    if local_rejected and not args.dry_run:
        write_json(reject_file, rejected_records)
        interim_report = build_report(
            total_input=len(raw_records),
            skipped_processed=skipped_processed,
            local_rejected=local_rejected,
            cleaned=existing_cleaned_records,
            rejected=rejected_records,
        )
        write_json(report_file, interim_report)

    for index, batch in enumerate(batches, start=1):
        print(f"正在清洗批次 {index}/{total_batches}，包含规则 {len(batch)} 条")
        batch_cleaned, batch_rejected = clean_batch_with_fallback(session, args, batch)

        batch_cleaned_to_write: list[dict[str, Any]] = []
        for cleaned_rule in batch_cleaned:
            normalized_content = normalize_text_for_dedup(cleaned_rule.get("content", ""))
            if normalized_content in seen_cleaned_contents:
                rejected_records.append(
                    build_reject_record(
                        {"id": cleaned_rule.get("raw_id", ""), "content": cleaned_rule.get("content", "")},
                        reason="清洗后内容与已保留规则重复",
                        stage="post_clean_dedup",
                    )
                )
                continue

            seen_cleaned_contents.add(normalized_content)
            cleaned_records.append(cleaned_rule)
            batch_cleaned_to_write.append(cleaned_rule)

        rejected_records.extend(batch_rejected)

        if not args.dry_run:
            if batch_cleaned_to_write:
                write_jsonl(output_file, batch_cleaned_to_write, overwrite=False)
            write_json(reject_file, rejected_records)
            interim_report = build_report(
                total_input=len(raw_records),
                skipped_processed=skipped_processed,
                local_rejected=local_rejected,
                cleaned=existing_cleaned_records + cleaned_records,
                rejected=rejected_records,
            )
            write_json(report_file, interim_report)

        if args.sleep > 0:
            time.sleep(args.sleep)

    report = build_report(
        total_input=len(raw_records),
        skipped_processed=skipped_processed,
        local_rejected=local_rejected,
        cleaned=existing_cleaned_records + cleaned_records,
        rejected=rejected_records,
    )

    if args.dry_run:
        print("\n当前为 dry run 模式，未写出任何结果文件。")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    write_json(reject_file, rejected_records)
    write_json(report_file, report)

    print(f"\n清洗完成，本次新增保留规则 {len(cleaned_records)} 条，累计拒绝记录 {len(rejected_records)} 条。")
    print(f"清洗后文件：{output_file}")
    print(f"拒绝日志：{reject_file}")
    print(f"统计报告：{report_file}")


if __name__ == "__main__":
    main()

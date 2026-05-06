import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


DEFAULT_INPUT_DIR = Path("data/raw_pages")
DEFAULT_OUTPUT_FILE = Path("photography_knowledge_raw.jsonl")
DEFAULT_FAILED_LOG_FILE = Path("data/rule_extraction_failed.json")
DEFAULT_MODEL = "qwen3.5-plus-2026-04-20"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


SYSTEM_PROMPT = """
你是一名摄影参数调节知识库构建助手。

你的任务是从摄影网页正文中提取“可用于相机参数推荐 RAG 系统”的知识规则。
这些规则将用于根据用户的拍摄场景、光线、主体、运动状态和目标效果，推荐光圈、快门、ISO、白平衡、曝光补偿、对焦模式、测光模式、闪光灯、焦距等参数。

你不是做普通网页摘要，也不是抽取所有摄影知识。
你只提取会影响拍摄参数决策、问题诊断或参数解释的内容。

输出要求：
1. 只输出 JSON，不要输出解释、前言、Markdown 代码块。
2. 输出格式必须是：
{
  "rules": [
    {
      "category": "",
      "scene_type": "",
      "effect_type": [],
      "parameter_type": [],
      "difficulty": "",
      "content": "",
      "is_parameter_decision_rule": true,
      "usefulness_score": 5
    }
  ]
}

字段要求：
- category: 只能是 scene / effect / parameter / troubleshooting 之一。
- scene_type: 使用英文 snake_case，例如 night_portrait / daytime_portrait / indoor_portrait / landscape / sports / pet / street / macro / food_photography / night_scene / general。
- effect_type: 数组，例如 background_blur / freeze_motion / sharp_landscape / natural_skin_tone / cinematic / low_noise / protect_highlights / motion_blur / accurate_color。没有明确效果时填 []。
- parameter_type: 数组，元素只能从 aperture / shutter_speed / iso / white_balance / exposure_compensation / focus / metering / flash / focal_length / dynamic_range / tripod 中选择。
- difficulty: 只能是 beginner / intermediate / advanced。
- content: 中文完整句子，必须具体、准确、可检索，适合直接进入知识库。
- is_parameter_decision_rule: 如果该条知识能直接帮助参数推荐、参数解释或拍摄问题诊断，则为 true，否则不要输出该条。
- usefulness_score: 1 到 5 的整数。5 表示可直接用于参数推荐，4 表示对参数推荐明显有用，3 以下不要输出。

抽取原则：
1. 每条规则只表达一个相对独立的知识点。
2. 优先提取与光圈、快门、ISO、白平衡、曝光补偿、对焦、测光、焦距、三脚架、闪光灯相关的规则。
3. 优先提取“场景 → 参数选择 → 原因/风险”的知识。
4. 如果原文包含具体数值范围，可以保留；如果原文没有明确数值，不要杜撰。
5. 如果原文只是自动模式、菜单功能或品牌功能介绍，请尽量转化为通用摄影参数逻辑；无法转化则不要提取。
6. 如果内容与相机清洁、保养、存放、防尘、屏幕/取景器介绍、品牌宣传、菜单路径、纯构图审美无关参数决策，不要提取。
7. 每篇网页提取 0 到 8 条高质量规则即可，宁缺毋滥。
8. 不要输出 id、source_url、source_name、created_at，这些由外部脚本补充。
""".strip()


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数。

    该脚本的主要用途是批量处理 `data/raw_pages` 目录中的网页抽取结果，
    调用大模型把网页正文进一步提炼成摄影知识规则，并以 JSONL 格式写入知识库原始文件。

    为了便于后续替换模型服务商、切换输入目录、做断点续跑，
    这里把常用配置都做成命令行参数，避免后续频繁改源码。

    Returns:
        argparse.Namespace: 解析后的命令行参数对象。
    """
    parser = argparse.ArgumentParser(
        description="从 raw_pages 中提取摄影规则，并写入 photography_knowledge_raw.jsonl。"
    )
    parser.add_argument(
        "--input-dir",
        default=str(DEFAULT_INPUT_DIR),
        help="原始网页 JSON 文件所在目录。",
    )
    parser.add_argument(
        "--output-file",
        default=str(DEFAULT_OUTPUT_FILE),
        help="规则 JSONL 输出文件路径。",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="用于规则提取的大模型名称。",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL),
        help="模型服务的 Base URL，例如 OpenAI 兼容接口地址。",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("LLM_API_KEY", ""),
        help="模型服务 API Key；默认优先读取环境变量 OPENAI_API_KEY。",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=1.0,
        help="每次调用模型后的等待时间，单位为秒。",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="模型采样温度，规则提取场景建议使用较低值。",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="最多处理多少个页面；0 表示处理全部页面。",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="是否覆盖已有输出文件；默认采用断点续跑模式。",
    )
    parser.add_argument(
        "--request-timeout",
        type=int,
        default=120,
        help="调用模型接口的超时时间，单位为秒。",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="单个页面调用模型失败后的最大重试次数。",
    )
    parser.add_argument(
        "--retry-wait",
        type=float,
        default=3.0,
        help="单页重试之间的等待时间，单位为秒。",
    )
    parser.add_argument(
        "--failed-log-file",
        default=str(DEFAULT_FAILED_LOG_FILE),
        help="失败页面日志文件路径。",
    )
    return parser.parse_args()


def list_page_files(input_dir: Path) -> list[Path]:
    """
    枚举待处理的原始网页 JSON 文件。

    当前规则是只处理 `page_*.json` 文件，显式跳过：
    - `failed_pages.json`
    - 其他非页面 JSON 文件

    这样做可以保证输入集合稳定，也避免误把错误日志文件送去模型处理。

    Args:
        input_dir (Path): 原始网页目录。

    Returns:
        list[Path]: 排序后的页面文件路径列表。

    Raises:
        FileNotFoundError: 当输入目录不存在时抛出。
    """
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    return sorted(input_dir.glob("page_*.json"))


def load_page_json(file_path: Path) -> dict[str, Any]:
    """
    读取单个网页 JSON 文件。

    每个原始网页文件都应该至少包含：
    - url
    - title
    - source_name
    - source_level
    - text

    后续规则抽取主要依赖其中的 `text`，但标题和来源信息也会一并注入提示词，
    用于帮助模型理解页面上下文。

    Args:
        file_path (Path): 页面 JSON 文件路径。

    Returns:
        dict[str, Any]: 解析后的页面数据字典。
    """
    return json.loads(file_path.read_text(encoding="utf-8"))


def load_existing_state(output_file: Path, overwrite: bool) -> tuple[set[str], dict[str, int]]:
    """
    读取已有输出文件，恢复断点续跑状态和编号计数器。

    该函数做两件事：
    1. 找出已经处理过的页面文件名，避免重复调用模型；
    2. 统计已有规则 ID 的编号使用情况，保证新写入的规则继续递增。

    例如已有：
    - night_portrait_001
    - night_portrait_002
    - sports_001
    则本次新增相同前缀时，会从下一个编号继续生成。

    Args:
        output_file (Path): 目标 JSONL 文件路径。
        overwrite (bool): 是否覆盖已有输出。

    Returns:
        tuple[set[str], dict[str, int]]:
            - 已处理页面文件名集合；
            - 各类 ID 前缀对应的当前最大编号。
    """
    if overwrite or not output_file.exists():
        return set(), {}

    processed_pages: set[str] = set()
    counters: dict[str, int] = {}

    for line in output_file.read_text(encoding="utf-8").splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            continue
        record = json.loads(stripped_line)
        page_file = record.get("page_file")
        if page_file:
            processed_pages.add(page_file)

        record_id = record.get("id", "")
        prefix, number = split_rule_id(record_id)
        if prefix and number is not None:
            counters[prefix] = max(counters.get(prefix, 0), number)

    return processed_pages, counters


def split_rule_id(record_id: str) -> tuple[str, int | None]:
    """
    拆分规则 ID，提取前缀和序号。

    ID 约定格式为：
    `xxx_001`
    `night_portrait_012`
    `sports_007`

    Args:
        record_id (str): 规则 ID。

    Returns:
        tuple[str, int | None]:
            - 前缀部分；
            - 数字序号；如果格式不匹配则返回 None。
    """
    match = re.match(r"^(.*)_(\d{3,})$", record_id)
    if not match:
        return "", None
    return match.group(1), int(match.group(2))


def build_session(api_key: str) -> requests.Session:
    """
    构建用于调用大模型接口的 HTTP Session。

    这里采用 OpenAI 兼容接口约定：
    - 使用 Bearer Token 传递 API Key
    - 请求体走 `chat/completions` 风格

    如果你后续切换到兼容 OpenAI 协议的其他服务，也基本可以直接复用。

    Args:
        api_key (str): 模型服务 API Key。

    Returns:
        requests.Session: 已配置请求头的会话对象。
    """
    session = requests.Session()
    session.headers.update(
        {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
    )
    return session


def build_user_prompt(page_data: dict[str, Any], page_file: str) -> str:
    """
    构造单个页面的用户提示词。

    提示词中会尽量保留来源页的关键信息，帮助模型在抽取规则时理解上下文，
    包括：
    - 页面文件名
    - 原始 URL
    - 标题
    - 来源站点
    - 网页正文

    Args:
        page_data (dict[str, Any]): 原始网页数据。
        page_file (str): 页面文件名。

    Returns:
        str: 发送给模型的用户提示词。
    """
    url = page_data.get("url", "")
    title = page_data.get("title", "")
    source_name = page_data.get("source_name", "")
    source_level = page_data.get("source_level", "")
    text = page_data.get("text", "")

    return f"""
请从下面这篇摄影网页内容中提取可进入知识库的规则条目。

页面文件名：{page_file}
原始 URL：{url}
网页标题：{title or "unknown"}
来源名称：{source_name or "unknown"}
来源等级：{source_level or "unknown"}

网页正文如下：
{text}
""".strip()


def call_rule_extraction_model(
    session: requests.Session,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    timeout: int,
) -> str:
    """
    调用大模型接口，获取规则提取结果。

    当前实现使用 OpenAI 兼容的 `chat/completions` 接口格式。
    如果后续需要切到其他兼容服务，通常只需要替换 `base_url`、`model`
    或微调请求体结构即可。

    Args:
        session (requests.Session): 已配置认证信息的会话对象。
        base_url (str): 模型服务的基础地址。
        model (str): 模型名称。
        system_prompt (str): 系统提示词。
        user_prompt (str): 用户提示词。
        temperature (float): 采样温度。
        timeout (int): 请求超时时间，单位秒。

    Returns:
        str: 模型返回的文本内容。

    Raises:
        requests.RequestException: 当接口请求失败时抛出。
        ValueError: 当响应结构不符合预期时抛出。
    """
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"{user_prompt}\n\n"
                    '请严格输出如下格式：{"rules":[...]}'
                ),
            },
        ],
    }

    response = session.post(endpoint, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()

    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"模型响应结构异常: {data}") from exc


def parse_model_rules(response_text: str) -> list[dict[str, Any]]:
    """
    解析模型返回的 JSON 文本，提取规则数组。

    为了提高稳定性，外层协议统一要求模型输出：
    `{"rules": [...]}`
    这样比让模型直接返回裸数组更容易约束接口输出格式。

    同时这里也兼容少量非理想情况：
    - 返回被 ```json 包裹
    - 返回裸数组

    Args:
        response_text (str): 模型返回的原始文本。

    Returns:
        list[dict[str, Any]]: 规则对象列表。

    Raises:
        ValueError: 当文本无法解析为规则数组时抛出。
    """
    cleaned_text = strip_code_fence(response_text)
    parsed = json.loads(cleaned_text)

    if isinstance(parsed, dict) and isinstance(parsed.get("rules"), list):
        return parsed["rules"]
    if isinstance(parsed, list):
        return parsed

    raise ValueError(f"模型返回内容无法解析为规则数组: {response_text}")


def strip_code_fence(text: str) -> str:
    """
    去除模型输出中可能出现的 Markdown 代码块包裹。

    虽然提示词已经明确要求只输出 JSON，但实际调用时模型仍可能返回：
    ```json
    {...}
    ```
    因此这里做一个轻量兼容处理，避免因为格式细节导致整页失败。

    Args:
        text (str): 原始模型输出文本。

    Returns:
        str: 去除代码块后的 JSON 文本。
    """
    stripped = text.strip()
    stripped = re.sub(r"^```json\s*", "", stripped)
    stripped = re.sub(r"^```\s*", "", stripped)
    stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def normalize_rule(
    raw_rule: dict[str, Any],
    page_data: dict[str, Any],
    page_file: str,
    counters: dict[str, int],
) -> dict[str, Any]:
    """
    规范化单条规则，并补全本地生成字段。

    该函数会统一处理：
    - 缺省字段填充；
    - 数组字段规范化；
    - 内容文本清洗；
    - 本地生成稳定的 `id`；
    - 注入来源追踪信息。

    Args:
        raw_rule (dict[str, Any]): 模型输出的原始规则对象。
        page_data (dict[str, Any]): 对应网页的原始数据。
        page_file (str): 页面文件名。
        counters (dict[str, int]): 规则 ID 计数器。

    Returns:
        dict[str, Any]: 规范化后的规则对象。
    """
    category = normalize_scalar(raw_rule.get("category"), default="parameter")
    scene_type = normalize_slug(raw_rule.get("scene_type"), default="general")
    difficulty = normalize_scalar(raw_rule.get("difficulty"), default="beginner")
    effect_type = normalize_string_list(raw_rule.get("effect_type"))
    parameter_type = normalize_string_list(raw_rule.get("parameter_type"))
    content = normalize_content(raw_rule.get("content", ""))

    id_prefix = build_rule_id_prefix(scene_type, category, effect_type, parameter_type)
    counters[id_prefix] = counters.get(id_prefix, 0) + 1
    rule_id = f"{id_prefix}_{counters[id_prefix]:03d}"

    return {
        "id": rule_id,
        "category": category,
        "scene_type": scene_type,
        "effect_type": effect_type,
        "parameter_type": parameter_type,
        "difficulty": difficulty,
        "content": content,
        "source_url": page_data.get("url", ""),
        "source_name": page_data.get("source_name", ""),
        "source_level": page_data.get("source_level", ""),
        "page_file": page_file,
        "created_at": datetime.now().strftime("%Y-%m-%d"),
    }


def normalize_scalar(value: Any, default: str) -> str:
    """
    规范化标量字符串字段。

    Args:
        value (Any): 原始值。
        default (str): 默认值。

    Returns:
        str: 清洗后的字符串；若为空则返回默认值。
    """
    if value is None:
        return default
    text = str(value).strip()
    return text or default


def normalize_slug(value: Any, default: str) -> str:
    """
    规范化适合用作 ID 或分类标签的 slug 字段。

    这里主要用于 `scene_type` 之类字段，要求尽量保持：
    - 小写
    - 下划线风格
    - 无空格和特殊符号

    Args:
        value (Any): 原始值。
        default (str): 默认值。

    Returns:
        str: 规范化后的 slug。
    """
    text = normalize_scalar(value, default=default).lower()
    text = text.replace("-", "_")
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^a-z0-9_]", "", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or default


def normalize_string_list(value: Any) -> list[str]:
    """
    规范化字符串数组字段。

    模型返回数组字段时，可能出现以下情况：
    - 正常列表
    - 单个字符串
    - 空值
    - 列表中混有空字符串或多余空格

    该函数统一把它们整理为干净的字符串列表，并自动去重保序。

    Args:
        value (Any): 原始值。

    Returns:
        list[str]: 规范化后的字符串列表。
    """
    if value is None:
        return []
    if isinstance(value, list):
        items = value
    else:
        items = [value]

    normalized_items: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        normalized_items.append(text)
    return normalized_items


def normalize_content(content: str) -> str:
    """
    清洗规则正文文本。

    该函数会去掉多余空白和异常换行，保证每条规则内容更适合写入 JSONL，
    同时保持中文自然表达，避免后续检索时出现过多格式噪声。

    Args:
        content (str): 模型输出的规则正文。

    Returns:
        str: 清洗后的规则正文。
    """
    text = str(content).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def build_rule_id_prefix(
    scene_type: str,
    category: str,
    effect_type: list[str],
    parameter_type: list[str],
) -> str:
    """
    为规则生成稳定的 ID 前缀。

    优先级设计如下：
    1. 如果 `scene_type` 不是 general，优先使用场景名；
    2. 否则如果存在 effect_type，使用第一个效果名；
    3. 否则如果存在 parameter_type，使用第一个参数名；
    4. 最后退回到 category。

    这样生成出的前缀更接近摄影语义，例如：
    - night_portrait
    - freeze_motion
    - shutter_speed

    Args:
        scene_type (str): 场景类型。
        category (str): 规则类别。
        effect_type (list[str]): 效果类型列表。
        parameter_type (list[str]): 参数类型列表。

    Returns:
        str: ID 前缀。
    """
    if scene_type and scene_type != "general":
        return scene_type
    if effect_type:
        return normalize_slug(effect_type[0], default="effect")
    if parameter_type:
        return normalize_slug(parameter_type[0], default="parameter")
    return normalize_slug(category, default="knowledge")


def validate_rule(rule: dict[str, Any]) -> bool:
    """
    校验规则是否满足最基本的入库要求。

    这里先做轻量校验，避免明显无效的规则写入知识库，例如：
    - content 为空
    - content 太短
    - 关键字段缺失

    后续如果需要，还可以继续扩展成更严格的 schema 校验。

    Args:
        rule (dict[str, Any]): 待校验的规则对象。

    Returns:
        bool: 规则可用则返回 True，否则返回 False。
    """
    if not rule.get("content"):
        return False
    if len(rule["content"]) < 20:
        return False
    if not rule.get("id") or not rule.get("category") or not rule.get("scene_type"):
        return False
    return True


def write_rules(output_file: Path, rules: list[dict[str, Any]], overwrite: bool) -> None:
    """
    将规则列表追加写入 JSONL 文件。

    JSONL 格式便于后续：
    - 流式处理；
    - 追加写入；
    - 快速抽样检查；
    - 后续直接转换为向量库导入数据。

    Args:
        output_file (Path): 输出文件路径。
        rules (list[dict[str, Any]]): 待写入的规则列表。
        overwrite (bool): 是否覆盖已有输出文件。
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite or not output_file.exists() else "a"
    with output_file.open(mode, encoding="utf-8") as file:
        for rule in rules:
            file.write(json.dumps(rule, ensure_ascii=False) + "\n")


def process_page(
    session: requests.Session,
    page_path: Path,
    args: argparse.Namespace,
    counters: dict[str, int],
) -> list[dict[str, Any]]:
    """
    处理单个页面文件，输出规范化后的规则列表。

    这是单页处理的核心流程，包括：
    1. 读取原始网页 JSON；
    2. 构造提示词；
    3. 调用模型；
    4. 解析模型结果；
    5. 规范化和本地补字段；
    6. 过滤无效规则。

    Args:
        session (requests.Session): 模型调用会话对象。
        page_path (Path): 页面文件路径。
        args (argparse.Namespace): 脚本参数。
        counters (dict[str, int]): ID 计数器。

    Returns:
        list[dict[str, Any]]: 当前页面生成的有效规则列表。
    """
    page_data = load_page_json(page_path)
    page_file = page_path.name
    user_prompt = build_user_prompt(page_data, page_file)
    response_text = call_rule_extraction_model(
        session=session,
        base_url=args.base_url,
        model=args.model,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=args.temperature,
        timeout=args.request_timeout,
    )
    raw_rules = parse_model_rules(response_text)

    normalized_rules: list[dict[str, Any]] = []
    for raw_rule in raw_rules:
        if not isinstance(raw_rule, dict):
            continue
        rule = normalize_rule(raw_rule, page_data, page_file, counters)
        if validate_rule(rule):
            normalized_rules.append(rule)
    return normalized_rules


def process_page_with_retry(
    session: requests.Session,
    page_path: Path,
    args: argparse.Namespace,
    counters: dict[str, int],
) -> list[dict[str, Any]]:
    """
    在单页处理外层增加自动重试机制。

    批量调用大模型时，偶发的连接中断、网关超时、服务端瞬时抖动都比较常见。
    这类错误通常并不意味着当前页面内容有问题，因此适合先自动重试几次，
    而不是立刻终止整个批处理任务。

    Args:
        session (requests.Session): 模型调用会话对象。
        page_path (Path): 页面文件路径。
        args (argparse.Namespace): 脚本参数。
        counters (dict[str, int]): ID 计数器。

    Returns:
        list[dict[str, Any]]: 当前页面生成的有效规则列表。

    Raises:
        Exception: 当所有重试都失败时，抛出最后一次异常。
    """
    last_error: Exception | None = None
    max_retries = max(1, int(args.max_retries))

    for attempt in range(1, max_retries + 1):
        try:
            return process_page(session, page_path, args, counters)
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries:
                break

            print(
                f"页面处理失败，准备重试 ({attempt}/{max_retries})："
                f"{page_path.name}，原因：{exc}"
            )
            if args.retry_wait > 0:
                time.sleep(args.retry_wait)

    if last_error is not None:
        raise last_error

    return []


def write_failed_log(failed_log_file: Path, failures: list[dict[str, Any]]) -> None:
    """
    将失败页面信息写入 JSON 文件，便于后续补跑和排查。

    失败日志里会保留页面文件名、原始 URL、错误信息和失败时间，
    这样后面无论是手动排查，还是专门做失败页面补跑脚本，都比较方便。

    Args:
        failed_log_file (Path): 失败日志文件路径。
        failures (list[dict[str, Any]]): 失败记录列表。
    """
    failed_log_file.parent.mkdir(parents=True, exist_ok=True)
    failed_log_file.write_text(
        json.dumps(failures, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    """
    脚本主入口。

    主流程负责串联“原始网页 -> 大模型抽规则 -> JSONL 写盘”的完整链路，
    同时支持断点续跑，适合当前这种页面数量较多、需要多次补跑的场景。
    """
    args = parse_args()

    if not args.api_key:
        raise ValueError("未提供 API Key，请通过 --api-key 或环境变量 OPENAI_API_KEY 传入。")

    input_dir = Path(args.input_dir)
    output_file = Path(args.output_file)
    failed_log_file = Path(args.failed_log_file)
    page_files = list_page_files(input_dir)
    processed_pages, counters = load_existing_state(output_file, overwrite=args.overwrite)
    session = build_session(args.api_key)

    total_processed = 0
    total_rules = 0
    overwrite_flag = args.overwrite
    failures: list[dict[str, Any]] = []

    for page_path in page_files:
        page_file = page_path.name
        if not overwrite_flag and page_file in processed_pages:
            print(f"跳过已处理页面: {page_file}")
            continue

        if args.max_pages > 0 and total_processed >= args.max_pages:
            break

        print(f"正在处理: {page_file}")
        page_data = load_page_json(page_path)

        try:
            rules = process_page_with_retry(session, page_path, args, counters)
        except Exception as exc:
            failure_record = {
                "page_file": page_file,
                "source_url": page_data.get("url", ""),
                "error": str(exc),
                "failed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            failures.append(failure_record)
            print(f"失败并跳过: {page_file}，原因：{exc}")
            total_processed += 1
            if args.sleep > 0:
                time.sleep(args.sleep)
            continue

        if not rules:
            print(f"页面未提取到有效规则: {page_file}")
            total_processed += 1
            if args.sleep > 0:
                time.sleep(args.sleep)
            continue

        write_rules(output_file, rules, overwrite=overwrite_flag)
        overwrite_flag = False

        total_processed += 1
        total_rules += len(rules)
        print(f"完成: {page_file}，提取规则 {len(rules)} 条")

        if args.sleep > 0:
            time.sleep(args.sleep)

    if failures:
        write_failed_log(failed_log_file, failures)
        print(f"\n失败页面已记录到: {failed_log_file}")
        print("失败页面列表：")
        for failure in failures:
            print(f"- {failure['page_file']}: {failure['error']}")
    elif failed_log_file.exists():
        failed_log_file.unlink()

    print(f"\n处理完成，共处理页面 {total_processed} 个，新增规则 {total_rules} 条。")


if __name__ == "__main__":
    main()

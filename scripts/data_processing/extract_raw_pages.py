import argparse
import json
import re
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

try:
    import trafilatura
except ImportError:  # pragma: no cover - optional dependency
    trafilatura = None


DEFAULT_INPUT_FILE = "urls.md"
DEFAULT_OUTPUT_DIR = Path("data/raw_pages")
DEFAULT_READER_PREFIX = "https://r.jina.ai/"
# 使用接近真实浏览器的 User-Agent，降低被基础反爬策略拦截的概率。
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


SOURCE_HINTS = {
    "canon.com.cn": ("Canon", "official"),
    "canon.com": ("Canon", "official"),
    "sony.com": ("Sony", "official"),
    "sony.net": ("Sony", "official"),
    "fujifilm-dsc.com": ("Fujifilm", "official"),
    "fujifilm-x.com": ("Fujifilm", "official"),
    "nikonimglib.com": ("Nikon", "official"),
    "nikon.com": ("Nikon", "official"),
}


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数。

    该函数负责统一管理脚本运行时需要的外部参数，包括：
    1. 输入 URL 列表文件路径；
    2. 输出目录；
    3. 网络请求超时时间；
    4. 请求间隔时间；
    5. 预留的 API Key 参数。

    之所以单独封装，是为了让脚本在后续扩展时更容易维护，例如：
    - 切换输入文件；
    - 切换输出目录；
    - 接入额外的网页抽取服务。

    Returns:
        argparse.Namespace: 解析后的命令行参数对象。
    """
    parser = argparse.ArgumentParser(
        description="Extract webpage text from URLs and save each page as a JSON file."
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT_FILE,
        help="Path to a markdown/txt file containing one URL per line.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to save page_xxx.json files.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="HTTP request timeout in seconds.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=1.0,
        help="Delay between requests in seconds.",
    )
    parser.add_argument(
        "--api-key",
        default="",
        help="Reserved field for future API-based extraction. Leave empty if unused.",
    )
    parser.add_argument(
        "--reader-prefix",
        default=DEFAULT_READER_PREFIX,
        help="Fallback reader proxy prefix used when direct fetch is blocked.",
    )
    return parser.parse_args()


def read_urls(file_path: Path) -> list[str]:
    """
    从文本或 Markdown 文件中读取 URL 列表。

    当前约定是“一行一个 URL”，同时允许保留空行和注释行，
    因此函数会自动跳过：
    - 空白行；
    - 以 `#` 开头的注释行；
    - 不符合 `http://` 或 `https://` 格式的内容。

    这样设计的好处是，`urls_test.md` 既可以作为机器输入文件，
    也可以兼顾人工维护和备注说明。

    Args:
        file_path (Path): URL 列表文件路径。

    Returns:
        list[str]: 提取出的 URL 列表，保持原始顺序。

    Raises:
        FileNotFoundError: 当输入文件不存在时抛出。
    """
    if not file_path.exists():
        raise FileNotFoundError(f"URL file not found: {file_path}")

    urls: list[str] = []
    for raw_line in file_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        normalized_url = normalize_url(line)
        if normalized_url:
            urls.append(normalized_url)
    return urls


def normalize_url(raw_text: str) -> str:
    """
    清洗 URL 文本，移除 Markdown 转义和复制来源中的脏数据。

    在当前项目里，URL 来源既有手工整理内容，也有从 Markdown、
    聊天记录或网页中复制过来的内容，因此一行文本里可能混入：
    - Markdown 转义字符，如 `\\_`、`\\&`；
    - Markdown 链接包装，如 `[title](url)`；
    - 引号后的附加标题说明；
    - 聊天工具自动追加的 `utm_source=chatgpt.com` 等尾巴；
    - URL 后面额外拼接的描述文本。

    该函数的目标是尽量从一行原始文本中恢复出“真正应该请求的 URL”。

    Args:
        raw_text (str): 原始行文本。

    Returns:
        str: 清洗后的 URL；如果无法识别有效链接，则返回空字符串。
    """
    text = raw_text.strip()
    if not text:
        return ""

    markdown_match = re.search(r"\((https?://[^)]+)\)", text)
    if markdown_match:
        text = markdown_match.group(1).strip()

    direct_match = re.search(r"https?://\S+", text)
    if not direct_match:
        return ""
    text = direct_match.group(0)

    text = text.replace(r"\_", "_")
    text = text.replace(r"\&", "&")
    text = text.replace(r"\-", "-")
    text = text.replace(r"\(", "(")
    text = text.replace(r"\)", ")")

    for separator in [' "', " “", " +", " %22", "<", ">"]:
        separator_index = text.find(separator)
        if separator_index != -1:
            text = text[:separator_index]

    text = text.rstrip('",.;)]} ')
    return text


def build_session() -> requests.Session:
    """
    构建并返回统一配置的 HTTP Session。

    这里使用 `requests.Session()` 而不是每次单独调用 `requests.get()`，
    主要有两个目的：
    1. 复用 TCP 连接，减少重复建连带来的性能损耗；
    2. 统一注入请求头，保证抓取行为更稳定。

    请求头中使用了接近真实浏览器的 User-Agent，并补充了常见的
    `Accept` 和 `Accept-Language`，以降低部分站点返回异常页面、
    降级页面或直接拦截的概率。

    Returns:
        requests.Session: 已配置请求头的会话对象。
    """
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;q=0.9,"
                "image/avif,image/webp,*/*;q=0.8"
            ),
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
    )
    return session


def detect_source(url: str) -> tuple[str, str]:
    """
    根据 URL 域名识别来源站点名称和来源级别。

    该函数用于为每个网页补充基础 metadata，方便后续：
    - 区分 Canon、Sony、Fujifilm 等不同知识来源；
    - 标记 `official`、`unknown` 等来源等级；
    - 在构建知识库时作为过滤条件或质量权重参考。

    当前采用静态域名映射表的方式实现，适合第一阶段快速搭建。
    如果后续来源站点增多，可以继续扩展 `SOURCE_HINTS`。

    Args:
        url (str): 待识别的网页地址。

    Returns:
        tuple[str, str]:
            - 第一个值为来源名称，如 `Canon`；
            - 第二个值为来源等级，如 `official` 或 `unknown`。
    """
    hostname = (urlparse(url).hostname or "").lower()
    for domain, source in SOURCE_HINTS.items():
        if hostname == domain or hostname.endswith(f".{domain}"):
            return source
    if hostname:
        return hostname, "unknown"
    return "unknown", "unknown"


def fetch_html(
    session: requests.Session,
    url: str,
    timeout: int,
    reader_prefix: str,
) -> str:
    """
    发起网页请求并返回 HTML 文本。

    该函数负责最基础的网络抓取动作，包括：
    - 先尝试直接访问原始网页；
    - 如果遇到常见反爬拦截（如 403 / 401），自动退回到阅读器代理；
    - 检查 HTTP 状态码；
    - 处理网页编码问题；
    - 返回最终可供解析的 HTML 字符串。

    编码处理是这个函数里的关键步骤之一。很多中文站点的响应头
    编码声明并不准确，尤其会出现 `iso-8859-1` 这类通用默认值。
    因此这里会优先回退到 `apparent_encoding`，以提升中文正文解析质量。

    这里加入代理兜底，主要是因为部分官网文档页会对普通脚本请求直接返回 403，
    例如 Sony 支持站点。对这类页面，阅读器代理通常能返回可读文本，
    从而避免因为个别站点的反爬策略导致整个批次失败。

    Args:
        session (requests.Session): 已配置好的会话对象。
        url (str): 目标网页地址。
        timeout (int): 超时时间，单位为秒。
        reader_prefix (str): 阅读器代理前缀，当直连失败时用于构造备用请求地址。

    Returns:
        str: 解码后的 HTML 文本。

    Raises:
        requests.RequestException: 当网络请求失败或状态码异常时抛出。
    """
    try:
        response = session.get(url, timeout=timeout)
        response.raise_for_status()
    except requests.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else None
        if status_code not in {401, 403}:
            raise
        response = fetch_html_with_reader(session, url, timeout, reader_prefix)
        return normalize_response_text(response)
    return normalize_response_text(response)


def build_reader_url(url: str, reader_prefix: str) -> str:
    """
    根据原始网页地址构造阅读器代理地址。

    当前默认使用 `r.jina.ai` 作为免登录的阅读器代理，其格式要求为：
    `https://r.jina.ai/http://example.com/page`
    或
    `https://r.jina.ai/https://example.com/page`

    因此这里会把用户输入的原始 URL 规范拼接到代理前缀后面，
    便于在直连失败时快速发起第二次请求。

    Args:
        url (str): 原始网页地址。
        reader_prefix (str): 阅读器代理前缀。

    Returns:
        str: 拼接后的阅读器代理地址。
    """
    normalized_prefix = reader_prefix.rstrip("/")
    return f"{normalized_prefix}/{url.lstrip('/')}"


def fetch_html_with_reader(
    session: requests.Session,
    url: str,
    timeout: int,
    reader_prefix: str,
) -> requests.Response:
    """
    通过阅读器代理抓取网页内容。

    当原始网页因为 403、401 或其他网络层问题无法直接访问时，
    本函数作为兜底方案被调用。它不会返回解析后的正文，而是返回原始响应对象，
    交给统一的文本规范化函数处理。

    Args:
        session (requests.Session): 已配置好的会话对象。
        url (str): 原始网页地址。
        timeout (int): 超时时间，单位为秒。
        reader_prefix (str): 阅读器代理前缀。

    Returns:
        requests.Response: 阅读器代理返回的响应对象。

    Raises:
        requests.RequestException: 当代理请求本身也失败时抛出。
    """
    reader_url = build_reader_url(url, reader_prefix)
    response = session.get(reader_url, timeout=timeout)
    response.raise_for_status()
    return response


def normalize_response_text(response: requests.Response) -> str:
    """
    统一处理响应编码并返回文本内容。

    该函数既适用于原站直连返回的 HTML，也适用于阅读器代理返回的纯文本结果。
    对于中文页面，如果响应头编码不可靠，会尽量使用 `apparent_encoding` 修正，
    以减少乱码或正文缺失问题。

    Args:
        response (requests.Response): 网络响应对象。

    Returns:
        str: 解码后的文本内容。
    """
    # 有些站点会返回不准确的默认编码，对中文页面优先使用 apparent_encoding 更稳妥。
    if not response.encoding or response.encoding.lower() == "iso-8859-1":
        response.encoding = response.apparent_encoding or response.encoding
    return response.text


def looks_like_reader_text(text: str) -> bool:
    """
    判断返回内容是否更像阅读器代理输出的纯文本，而不是正常 HTML。

    阅读器代理通常会直接返回整理后的文本或 Markdown，
    这类内容可能包含 `Title:`、`URL Source:` 等标记，
    或者整体几乎不包含 HTML 标签。识别出这种情况后，
    应跳过 HTML 解析流程，直接按纯文本处理。

    Args:
        text (str): 待判断的响应文本。

    Returns:
        bool: 如果更像阅读器纯文本，则返回 True。
    """
    stripped_text = text.lstrip()
    if stripped_text.startswith("Title:") or "URL Source:" in stripped_text[:500]:
        return True

    if "<html" in stripped_text[:1000].lower() or "<body" in stripped_text[:1000].lower():
        return False

    return bool(stripped_text) and "<" not in stripped_text[:500]


def extract_from_reader_text(text: str) -> tuple[str, str]:
    """
    从阅读器代理返回的纯文本中提取标题和正文。

    阅读器代理的结果一般已经较为干净，因此这里不再走 `trafilatura`
    或 BeautifulSoup，而是直接按文本规则处理：
    1. 识别 `Title:` 行作为标题；
    2. 跳过 `URL Source:`、`Markdown Content:` 这类元信息行；
    3. 保留其余正文内容并做统一清洗。

    Args:
        text (str): 阅读器代理返回的纯文本。

    Returns:
        tuple[str, str]:
            - 第一个值为正文文本；
            - 第二个值为标题文本。
    """
    lines = [line.strip() for line in text.splitlines()]
    title = ""
    content_lines: list[str] = []
    skip_prefixes = ("URL Source:", "Published Time:", "Markdown Content:")

    for line in lines:
        if not line:
            content_lines.append("")
            continue
        if line.startswith("Title:") and not title:
            title = line.replace("Title:", "", 1).strip()
            continue
        if line.startswith(skip_prefixes):
            continue
        content_lines.append(line)

    content = clean_text("\n".join(content_lines))
    return content, clean_text(title)


def extract_with_trafilatura(html: str, url: str) -> tuple[Optional[str], Optional[str]]:
    """
    使用 trafilatura 提取网页标题和正文。

    `trafilatura` 是偏正文抽取场景的工具，对文章页、教程页、说明页
    往往比手写 HTML 规则更稳，能够更好地过滤导航、页脚等噪声内容。
    同时这里启用了表格保留选项，以便尽量留下摄影规则中常见的参数表述。

    由于该依赖在某些环境中可能未安装，因此函数内部先判断模块是否可用。
    如果不可用，直接返回 `(None, None)`，让主流程自动走 BeautifulSoup 兜底方案。

    Args:
        html (str): 原始 HTML 文本。
        url (str): 当前网页地址，用于帮助抽取器理解页面上下文。

    Returns:
        tuple[Optional[str], Optional[str]]:
            - 第一个值为清洗后的正文文本；
            - 第二个值为清洗后的标题文本；
            - 如果提取失败，则返回空值。
    """
    if trafilatura is None:
        return None, None

    # Trafilatura 通常能提取出更干净的正文内容，并尽量保留表格里的有效文本。
    downloaded = trafilatura.extract(
        html,
        url=url,
        output_format="json",
        include_comments=False,
        include_links=False,
        include_images=False,
        include_tables=True,
        favor_precision=False,
        favor_recall=True,
    )
    if not downloaded:
        return None, None

    try:
        data = json.loads(downloaded)
    except json.JSONDecodeError:
        return None, None

    title = data.get("title")
    text = data.get("text")
    return clean_text(text), clean_text(title)


def soup_text_cleanup(soup: BeautifulSoup) -> None:
    """
    对 BeautifulSoup 解析结果进行预清洗，移除明显噪声节点。

    在网页正文抽取场景中，`script`、`style`、`nav`、`footer` 等标签
    通常不属于真正需要保留的知识内容。如果不提前删除，这些区域可能会：
    - 污染正文文本；
    - 拉低后续规则抽取质量；
    - 让页面正文和菜单、按钮文案混在一起。

    该函数直接在传入的 `soup` 对象上原地修改，不返回新对象。

    Args:
        soup (BeautifulSoup): 已解析的 HTML 树对象。
    """
    for tag in soup(
        [
            "script",
            "style",
            "noscript",
            "svg",
            "canvas",
            "iframe",
            "footer",
            "header",
            "nav",
            "form",
            "aside",
        ]
    ):
        tag.decompose()


def choose_main_container(soup: BeautifulSoup):
    """
    选择最可能包含正文内容的主容器节点。

    不同站点的正文结构差异较大，因此这里采用“候选选择器列表 + 兜底”的策略：
    1. 先尝试 `main`、`article`、`.content`、`#main` 等常见正文容器；
    2. 一旦找到且包含有效文本，就直接使用；
    3. 如果全部匹配失败，则退回到 `body`，尽量保证脚本仍可输出结果。

    这种设计适合当前这种“来源站点较少，但结构不完全统一”的场景。

    Args:
        soup (BeautifulSoup): 已完成预清洗的 HTML 树对象。

    Returns:
        Tag | BeautifulSoup: 最适合作为正文抽取起点的节点对象。
    """
    selectors = [
        "main",
        "article",
        '[role="main"]',
        ".article",
        ".article-content",
        ".content",
        ".post-content",
        ".entry-content",
        ".main-content",
        ".support-article",
        ".manual_contents",
        "#main",
        "#content",
    ]

    for selector in selectors:
        node = soup.select_one(selector)
        if node and node.get_text(strip=True):
            return node
    return soup.body or soup


def extract_with_bs4(html: str) -> tuple[str, str]:
    """
    使用 BeautifulSoup 进行兜底式正文提取。

    当 `trafilatura` 不可用，或其抽取结果过短、过空时，
    本函数负责提供一个更可控的 HTML 规则提取方案。

    提取流程包括：
    1. 解析 HTML；
    2. 删除明显噪声节点；
    3. 选择主内容容器；
    4. 收集标题、段落、列表、表格相关文本；
    5. 做统一文本清洗。

    这里保留了 `h1/h2/h3/p/li/dt/dd/td/th/caption` 等节点内容，
    是因为摄影类规则知识常常以：
    - 标题 + 解释段落；
    - 列表说明；
    - 表格参数建议；
    的形式出现，保留这些内容有利于后续交给大模型改写成结构化规则。

    Args:
        html (str): 原始 HTML 文本。

    Returns:
        tuple[str, str]:
            - 第一个值为清洗后的正文文本；
            - 第二个值为页面标题。
    """
    soup = BeautifulSoup(html, "html.parser")
    soup_text_cleanup(soup)

    title = clean_text(soup.title.get_text(" ", strip=True) if soup.title else "")
    main_node = choose_main_container(soup)

    text_segments: list[str] = []
    # 保留标题、段落、列表和表格文本，尽量完整保存后续可改写成规则的知识片段。
    for node in main_node.find_all(
        ["h1", "h2", "h3", "p", "li", "dt", "dd", "td", "th", "caption"]
    ):
        segment = clean_text(node.get_text(" ", strip=True))
        if segment:
            text_segments.append(segment)

    text = clean_text("\n".join(text_segments))
    return text, title


def clean_text(text: Optional[str]) -> str:
    """
    统一清洗文本中的空白字符和换行格式。

    网页抓取到的文本常常包含：
    - 不可见空格；
    - 连续空格；
    - 混杂的 `\\r\\n` / `\\n`；
    - 过多空行。

    本函数的目标不是“压成一行”，而是在尽量保留段落边界的前提下，
    输出更加规整、适合后续做知识改写和切分处理的文本。

    Args:
        text (Optional[str]): 待清洗的原始文本。

    Returns:
        str: 清洗后的文本；如果输入为空，则返回空字符串。
    """
    if not text:
        return ""
    # 统一空白字符格式，同时保留段落间隔，方便后续做规则改写。
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_page_content(html: str, url: str) -> tuple[str, str]:
    """
    综合使用多种策略提取网页内容。

    该函数是正文提取的统一入口，采用“两级提取策略”：
    1. 优先使用 `trafilatura` 这类专门的正文提取器；
    2. 如果提取结果为空或内容过短，再退回到 BeautifulSoup 规则提取。

    之所以加入“长度阈值”判断，是因为部分页面虽然能被提取器解析，
    但实际只抽取出很少的文字，这种情况下直接使用结果会影响数据质量。
    因此这里把“正文长度至少 200 字符”作为一个简单但实用的判断标准。

    Args:
        html (str): 原始 HTML 文本。
        url (str): 当前网页地址。

    Returns:
        tuple[str, str]:
            - 第一个值为最终选定的正文文本；
            - 第二个值为最终选定的标题文本。
    """
    if looks_like_reader_text(html):
        return extract_from_reader_text(html)

    text, title = extract_with_trafilatura(html, url)
    if text and len(text) >= 200:
        return text, title or ""

    fallback_text, fallback_title = extract_with_bs4(html)
    if len(fallback_text) > len(text or ""):
        return fallback_text, fallback_title
    return text or fallback_text, title or fallback_title


def save_page_json(
    output_dir: Path,
    index: int,
    url: str,
    title: str,
    source_name: str,
    source_level: str,
    text: str,
) -> Path:
    """
    将单个网页的提取结果保存为 JSON 文件。

    输出文件命名采用 `page_001.json`、`page_002.json` 这类顺序编号格式，
    主要考虑以下几点：
    - 方便后续批处理；
    - 方便人工抽查；
    - 方便和 URL 列表顺序一一对应；
    - 避免直接使用 URL 作为文件名带来的转义和兼容性问题。

    当前输出 JSON 结构保持尽量稳定和简洁，只保留后续阶段最核心的字段：
    - `url`
    - `title`
    - `source_name`
    - `source_level`
    - `text`

    Args:
        output_dir (Path): 输出目录。
        index (int): 当前网页的顺序编号。
        url (str): 原始网页地址。
        title (str): 提取出的网页标题。
        source_name (str): 来源名称，如 Canon、Sony。
        source_level (str): 来源等级，如 official。
        text (str): 清洗后的正文内容。

    Returns:
        Path: 实际写入的 JSON 文件路径。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"page_{index:03d}.json"
    payload = {
        "url": url,
        "title": title,
        "source_name": source_name,
        "source_level": source_level,
        "text": text,
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def main() -> None:
    """
    脚本主流程入口。

    主流程负责串联整个网页抽取任务，执行顺序如下：
    1. 解析命令行参数；
    2. 读取 URL 列表；
    3. 初始化网络会话；
    4. 逐个抓取网页；
    5. 提取标题和正文；
    6. 保存为 JSON 文件；
    7. 记录失败页面，便于后续重试或排查。

    这里对失败页面采用“记录但不中断”的策略，原因是批量抓取时
    某一个页面失败不应该影响整个批次的处理结果。后续如果需要，
    可以基于 `failed_pages.json` 单独做重试脚本。
    """
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    urls = read_urls(input_path)

    if not urls:
        raise ValueError(f"No valid URLs found in {input_path}")

    session = build_session()
    failures: list[dict[str, str]] = []

    for index, url in enumerate(urls, start=1):
        source_name, source_level = detect_source(url)
        print(f"[{index}/{len(urls)}] Fetching: {url}")

        try:
            html = fetch_html(
                session,
                url,
                timeout=args.timeout,
                reader_prefix=args.reader_prefix,
            )
            text, title = extract_page_content(html, url)

            if not text:
                raise ValueError("Extracted text is empty.")

            # 使用固定顺序编号保存文件，后续做索引和追踪来源会更方便。
            output_path = save_page_json(
                output_dir=output_dir,
                index=index,
                url=url,
                title=title,
                source_name=source_name,
                source_level=source_level,
                text=text,
            )
            print(f"Saved: {output_path}")
        except Exception as exc:  # pragma: no cover - network/runtime dependent
            failures.append({"url": url, "error": str(exc)})
            print(f"Failed: {url}\n  Reason: {exc}")

        if index < len(urls) and args.sleep > 0:
            # 增加一个短暂间隔，避免对文档站点发起过密请求。
            time.sleep(args.sleep)

    if failures:
        failure_path = output_dir / "failed_pages.json"
        failure_path.write_text(
            json.dumps(failures, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nCompleted with {len(failures)} failure(s). See: {failure_path}")
    else:
        print("\nCompleted successfully.")


if __name__ == "__main__":
    main()

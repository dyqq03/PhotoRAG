"""PhotoRAG text RAG package.

这里故意不在包初始化时直接导入 ``PhotoRAGPipeline``。

原因：项目的规则引擎、schema 等模块可以单独测试；而 pipeline 现在依赖
LangGraph。如果用户只是运行规则测试，没安装 LangGraph 也不应该影响这些模块。
真正需要 pipeline 时，下面的 ``__getattr__`` 会按需导入。
"""

from .config import PhotoRAGConfig

__all__ = ["PhotoRAGConfig", "PhotoRAGPipeline"]


def __getattr__(name: str):
    if name == "PhotoRAGPipeline":
        from .pipeline import PhotoRAGPipeline

        return PhotoRAGPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

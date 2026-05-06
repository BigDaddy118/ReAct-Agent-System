# tools.py
# Agent 可用的多种工具定义

from langchain_core.tools import tool
import math


def setup_knowledge_tool(vectorstore):
    """
    基于向量库创建一个知识库检索工具。
    这里不用 create_retriever_tool，而是自己用 @tool 包装，避免导入问题。
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    @tool
    def search_knowledge_base(query: str) -> str:
        """在内部知识库中检索文档。当你需要查找事实、技术细节、背景知识时使用。输入是一个明确的问题或关键词。"""
        docs = retriever.invoke(query)
        if not docs:
            return "未找到相关文档。"
        # 将检索到的文档内容拼接返回
        return "\n\n".join(doc.page_content for doc in docs)

    # 手动设置工具名称（可选）
    search_knowledge_base.name = "search_knowledge_base"
    return search_knowledge_base


@tool
def calculator(expression: str) -> str:
    """计算一个数学表达式，例如 '2+3*4'。返回计算结果。"""
    try:
        allowed = {"abs": abs, "round": round, "min": min, "max": max, "pow": pow, "sqrt": math.sqrt}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"计算结果：{result}"
    except Exception as e:
        return f"计算错误：{str(e)}"


@tool
def web_search(query: str) -> str:
    """模拟网络搜索。当你需要获取互联网上的最新信息时使用。输入为搜索关键词。"""
    return (
        f"网络搜索结果（模拟）：关于 '{query}' 的摘要信息... "
        "该领域正在快速发展，最新进展包括更高效的工具调度和自动纠错机制。"
    )


@tool
def text_processor(action: str, text: str) -> str:
    """对文本进行处理：支持 'count_words' (统计字数) 和 'summarize' (简单摘要)。"""
    if action == "count_words":
        return f"文本长度：{len(text)} 字符"
    elif action == "summarize":
        return f"自动摘要：{text[:200]}..."
    else:
        return f"不支持的操作：{action}。请使用 'count_words' 或 'summarize'。"
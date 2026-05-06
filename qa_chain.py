# qa_chain.py
# 构建 ReAct Agent（带自我验证与闭环修正）

import os
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from tools import setup_knowledge_tool, calculator, web_search, text_processor
from validator import validate_answer
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings  # 或 OpenAIEmbeddings，取决于你的向量库配置


def setup_agent(vectorstore):
    if not vectorstore:
        return None

    # --- 1. 初始化 DeepSeek 模型 ---
    llm = ChatOpenAI(
        model="deepseek-chat",          # ← 改回经典模型，避免思考模式报错
        temperature=0.2,
        openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
        openai_api_base="https://api.deepseek.com"
    )

    # --- 2. 装配工具 ---
    retriever_tool = setup_knowledge_tool(vectorstore)
    tools = [retriever_tool, calculator, web_search, text_processor]

    # --- 3. 系统提示词（强化自修正意识）---
    system_prompt = """你是一个智能任务助手，能够使用多种工具来完成复杂任务。
请遵循 ReAct 范式：思考 -> 行动 -> 观察 -> 再思考，直到完成任务。
- 对于事实性问题，优先使用 search_knowledge_base 工具从内部知识库检索；
- 当需要数学计算时，使用 calculator 工具；
- 当内部知识不足时，使用 web_search 获取外部信息；
- 可以对工具返回的文本进行统计或摘要处理。
禁止编造信息，如果所有工具都无法提供答案，请如实说"我无法找到相关信息"。
所有回答请用中文。"""

    # --- 4. 创建基础 Agent ---
    base_agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt
    )

    # --- 5. 包装自进化逻辑 ---
    class SelfEvolvingAgent:
        def __init__(self, agent, max_corrections=2):
            self.agent = agent
            self.max_corrections = max_corrections
            self.longterm_memory = Chroma(
                persist_directory="./chroma_db",  # 与主向量库共用存储，但我们用不同 collection
                embedding_function=vectorstore._embedding_function,
                collection_name="successful_experiences"
            )

        def invoke(self, user_input: str, chat_history: list = None):
            if chat_history is None:
                chat_history = []

            # 初次尝试
            messages = self._prepare_messages(user_input, chat_history)
            result = self.agent.invoke({"messages": messages})
            answer = result["messages"][-1].content

            correction_count = 0
            while correction_count < self.max_corrections:
                passed, feedback = validate_answer(user_input, answer)
                if passed:
                    # 记录成功经验
                    self._store_experience(user_input, answer, feedback)
                    return answer
                
                # 未通过：构造修正提示
                correction_prompt = (
                    f"你的上一个回答没有通过审核，具体问题：{feedback}\n"
                    "请根据反馈修正你的回答。如果需要补充信息，请使用相关工具重新查询。"
                )
                # 将修正请求追加到对话历史
                chat_history.append(("user", user_input))
                chat_history.append(("assistant", answer))
                chat_history.append(("user", correction_prompt))
                messages = self._prepare_messages(user_input, chat_history)
                # 重新调用 Agent
                result = self.agent.invoke({"messages": messages})
                answer = result["messages"][-1].content
                correction_count += 1

            # 达到最大修正次数，返回当前答案
            return answer

        def _prepare_messages(self, user_input, chat_history):
            messages = []
            for role, content in chat_history:
                messages.append({"role": role, "content": content})
            messages.append({"role": "user", "content": user_input})
            return messages

        def _store_experience(self, question, answer, feedback):
            """将成功回答存入长期记忆（Chroma）"""
            experience_text = f"问题：{question}\n成功回答：{answer}\n（验证反馈：{feedback if feedback else '通过'}）"
            self.longterm_memory.add_texts(
                texts=[experience_text],
                metadatas=[{"type": "successful_experience"}]
            )

    agent_executor = SelfEvolvingAgent(base_agent)
    print("自进化多工具 ReAct Agent 已启动（自我验证 + 闭环修正 + 长期记忆）。")
    return agent_executor
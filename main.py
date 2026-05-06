# main.py
from dotenv import load_dotenv
load_dotenv()

from document_loader import load_and_split_docs
from vectorstore import create_vectorstore
from qa_chain import setup_agent       # 改为 setup_agent
from gradio_ui import create_ui

qa_chain = None

if __name__ == "__main__":
    print("=" * 50)
    print("开始初始化多工具 ReAct Agent 系统...")
    print("=" * 50)

    print("\n[1/4] 正在加载文档...")
    docs = load_and_split_docs()
    if not docs:
        print("程序终止。")
        exit()

    print("\n[2/4] 正在创建向量数据库...")
    vectorstore = create_vectorstore(docs)

    print("\n[3/4] 正在启动 Agent 引擎...")
    qa_chain = setup_agent(vectorstore)    # 返回的是 AgentExecutor

    print("\n[4/4] 正在启动聊天界面...")
    create_ui(qa_chain)
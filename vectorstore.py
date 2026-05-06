# vectorstore.py
# 使用智谱 AI Embedding API（兼容 OpenAI 格式，分批处理避免单次请求过大）

import os
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

PERSIST_DIR = "./chroma_db"
BATCH_SIZE = 64  # 智谱 API 单次最大 64 条输入

def create_vectorstore(documents):
    if not documents:
        print("No documents provided, cannot create vectorstore.")
        return None

    # 使用 OpenAIEmbeddings，指向智谱的接口
    embeddings = OpenAIEmbeddings(
        model="embedding-2",
        openai_api_key=os.getenv("ZHIPUAI_API_KEY"),
        openai_api_base="https://open.bigmodel.cn/api/paas/v4"
    )

    # 如果已有持久化的向量库，直接加载
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        print(f"加载已有向量数据库：{PERSIST_DIR}")
        vectorstore = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings
        )
        return vectorstore

    # 否则新建向量库，并分批添加文档
    print(f"创建新向量数据库（文档总数：{len(documents)}，每批 {BATCH_SIZE} 条）...")
    
    # 先创建空的 Chroma 实例，以便后续持久化
    vectorstore = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings
    )
    
    total_batches = (len(documents) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, len(documents), BATCH_SIZE):
        batch = documents[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        print(f"正在处理第 {batch_num}/{total_batches} 批（{len(batch)} 个文档块）...")
        vectorstore.add_documents(batch)
    
    # 持久化保存（add_documents 会自动更新存储，但这里确保一下）
    # Chroma.from_documents 不支持分批，所以使用上面的手动方式
    print(f"向量数据库已保存至：{PERSIST_DIR}")
    return vectorstore
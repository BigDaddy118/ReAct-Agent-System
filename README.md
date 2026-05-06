# ReAct-Agent-System

# 自进化任务 Agent 系统（Self-Evolving Task Agent）

一个基于 **ReAct 范式** 的多工具智能 Agent，能够自主规划、调用多种工具完成复杂任务，并具备 **自我验证、闭环修正与长期记忆积累** 的自进化能力。

## ✨ 核心特性

- **ReAct 推理循环**：遵循“思考→行动→观察→再思考”的闭环，多步推理解决复杂问题
- **多工具调用**：集成知识库检索、数学计算、网络搜索（模拟）、文本处理四种工具，Agent 可自主选择与组合
- **自我验证与修正**：每次作答后由内置验证器评估质量，不合格时自动注入反馈并重新规划修正，最多两轮
- **长期记忆积累**：成功修正的案例自动存入 Chroma 向量库，后续相似任务可检索历史经验，实现跨任务进化
- **全中文交互**：底层模型使用 DeepSeek Chat API，回答全部以中文呈现
- **可视化对话**：提供 Gradio Web 界面，实时查看 Agent 的推理与工具调用过程

## 🧠 系统架构

```
用户提问
  ↓
Gradio 界面
  ↓
Self-Evolving Agent (ReAct 循环)
  ├→ 工具库
  │   ├── search_knowledge_base (向量库检索，调用智谱 Embedding API)
  │   ├── calculator (安全数学计算)
  │   ├── web_search (模拟网页搜索)
  │   └── text_processor (文本统计/摘要)
  ↓
生成回答 → 验证器 (基于 DeepSeek API)
  ↓ 不通过
反馈修正 → 重新规划 → 再次回答
  ↓ 通过
输出最终答案 & 存入成功经验库 (Chroma)
```

## 🚀 快速开始

### 1. 环境准备

- Python 3.10+
- 建议使用虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
# 或
.venv\Scripts\activate      # Windows
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

若需从零安装，核心依赖包括：

```bash
pip install langchain langchain-community langchain-openai langchain-chroma chromadb sentence-transformers gradio python-dotenv langgraph pypdf
```

### 3. 配置 API Key

在项目根目录创建 `.env` 文件，写入以下内容（请替换为您的真实密钥）：

```env
DEEPSEEK_API_KEY=sk-your-deepseek-api-key
ZHIPUAI_API_KEY=your-zhipuai-api-key
```

> **说明**：  
> - `DEEPSEEK_API_KEY`：用于调用 DeepSeek 对话模型（`deepseek-chat`），负责 Agent 的推理与生成。  
> - `ZHIPUAI_API_KEY`：用于调用智谱 AI 的 Embedding 模型（`embedding-2`），将文档向量化存入 Chroma。  
> 您也可以替换为 OpenAI Embedding API，只需在 `vectorstore.py` 中调整相应配置。

### 4. 准备文档

将您需要检索的 PDF 或 TXT 文件放入项目根目录下的 `./docs` 文件夹（可在 `document_loader.py` 中修改路径与文件类型）。当前示例包含两本明代历史的 PDF，您可随时替换为自己的知识文档。

### 5. 启动系统

```bash
python main.py
```

启动后，终端会显示本地运行地址（默认 `http://127.0.0.1:7860`）。在浏览器中打开该地址，即可与 Agent 对话。

## 💬 使用示例

您可以在对话框中自由提问，Agent 会根据问题自动选择合适的工具。

### 知识库检索
> **用户**：明朝军制的演变经历了哪几个阶段？  
> **Agent**：（调用 `search_knowledge_base` 检索您提供的文档）……给出分阶段详细回答……

### 数学计算
> **用户**：请用计算器计算 123 * 456 + 789  
> **Agent**：（调用 `calculator` 工具）计算结果为 56877。

### 文本处理
> **用户**：统计上一段回答的字数  
> **Agent**：（调用 `text_processor`，动作 `count_words`）该段回答共 125 字符。

### 自进化闭环测试
> **用户**：明朝万历年间每年的军费是多少？（文档中可能无精确数字）  
> **Agent**：（首次回答可能不够准确）→ 验证器检测不通过 → 自动注入反馈：“请查阅更多资料，给出具体数字或明确说明无数据” → Agent 重新搜索知识库或调用 `web_search` → 修正回答：“根据现存文献，无法获得精确年军费数字，但可提供卫所制下的粮饷估算……”

> 该成功修正案例会被存入长期记忆，下次遇到类似“军费”问题，Agent 会优先检索该经验。

## 📁 项目结构

```
.
├── main.py                 # 入口，串联各模块
├── qa_chain.py             # 自进化 Agent 核心（ReAct 循环 + 验证修正）
├── tools.py                # 工具定义（检索、计算、搜索、文本处理）
├── validator.py            # 回答质量验证器
├── vectorstore.py          # 向量数据库创建与加载（Chroma + 智谱 Embedding）
├── document_loader.py      # 文档加载与分割
├── gradio_ui.py            # Gradio 聊天界面
├── .env                    # 环境变量（API Key，需自行创建）
├── requirements.txt        # Python 依赖清单
└── chroma_db/              # 持久化向量库（自动生成，勿手动修改）
└── docs/                   # 存放待检索的文档（PDF/TXT）
```

## 🛠 技术栈

| 组件 | 技术选型 |
|------|----------|
| **LLM（推理与生成）** | DeepSeek Chat API（`deepseek-chat`） |
| **文本嵌入** | 智谱 AI Embedding API（`embedding-2`），兼容 OpenAI 格式 |
| **向量数据库** | Chroma（持久化存储，支持余弦相似度检索） |
| **Agent 框架** | LangGraph（`create_react_agent`） + LangChain |
| **前端界面** | Gradio ChatInterface |
| **文档解析** | PyPDF (pypdf), LangChain TextLoader |
| **环境管理** | python-dotenv |

## 🔧 已知问题与解决方案

- **`Unpack` 错误（Gradio 版本差异）**：如果遇到 `ValueError: too many values to unpack`，说明您使用的 Gradio 版本 `history` 格式不同。请使用 `gradio_ui.py` 中提供的健壮版本，自动兼容字典与列表格式。
- **`reasoning_content` 报错**：DeepSeek `v4-pro` 模型默认开启思考模式，要求回传 `reasoning_content`。如遇到 `The reasoning_content...must be passed back` 错误，请将 `qa_chain.py` 中的模型名临时改为 `deepseek-chat`，待系统稳定后再按需适配新模型。
- **首次启动下载模型**：若使用本地 HuggingFace Embedding 模型，首次运行需从网络下载，可能因网络问题失败。本项目已改用云端 API（智谱），无需下载任何本地模型。
- **公网分享链接缺失**：Gradio 默认尝试生成公网链接但可能缺少 frpc 组件，这**不影响本地访问**。如有需求，可手动下载 `frpc_windows_amd64_v0.3` 放入缓存目录。

## 📈 后续计划

- [ ] 接入真实搜索引擎 API（如 SerpAPI 或 Tavily）
- [ ] 增加更丰富的工具（文件读写、数据库查询）
- [ ] 验证器规则细化，支持多项评分指标
- [ ] 将积累的修正数据用于 RL 训练，实现更深度的自演进（见项目规划文档）
- [ ] 完善日志与监控面板，可视化进化过程

## 📄 许可

本项目仅用于学习与研究目的，您可以自由使用、修改和分发。文档内容版权归原作者所有。
该readme完全由deepseek生成
---

**让 Agent 在试错中持续进化，从被动问答走向主动任务执行。**

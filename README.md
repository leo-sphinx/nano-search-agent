# 🔍 Nano-Search Agent

> 一个基于 **多模态视觉重排序 (Visual Re-ranking)** 的端侧 AI 搜索智能体。
> 运行环境：RTX 4060 Laptop (8GB VRAM) | WSL2

![Running Demo](image.png)

## 💡 项目简介 (Introduction)

传统的 RAG (检索增强生成) 系统通常只能处理文本。**Nano-Search Agent** 旨在解决“图文混合检索”的难题。

它不仅仅是根据关键词搜索，还能**“看懂”**搜索结果中的图片。通过引入 SOTA 视觉编码器 **SigLIP**，它能对互联网上的图片进行语义重排序，精准找到与用户意图最匹配的可视化图表，并结合本地大模型生成图文并茂的回答。

## ✨ 核心特性 (Key Features)

- **👁️ 视觉重排序 (Visual Re-ranking)**: 集成 Google **SigLIP** 模型，对 Top-K 图片进行语义打分，过滤无关配图。
- **🧠 本地多模态大脑**: 基于 **Ollama** 运行 **LLaVA/Phi-3**，在本地显卡上实现多模态问答。
- **🤖 Agent 编排**: 使用 **LangGraph** 构建 ReAct 工作流 (Search -> Filter -> Rerank -> Synthesize)。
- **🚀 消费级显卡优化**: 针对 8GB 显存环境进行异构部署 (Visual on GPU, LLM on GPU, Embedding on CPU)，实现极致性能榨取。

## 🛠️ 技术栈 (Tech Stack)

- **Core**: Python 3.10, LangGraph, LangChain
- **Models**:
    - Vision Encoder: `google/siglip-so400m-patch14-384`
    - LLM: `llava-phi3` (via Ollama)
    - Embedding: `all-MiniLM-L6-v2`
- **Infrastructure**: Docker (Qdrant Vector DB), Asyncio (Concurrency)
- **UI**: Chainlit

## 🚀 快速开始 (Quick Start)

### 1. 环境准备
确保已安装 Docker 和 Ollama。

```bash
# 启动 Qdrant 向量数据库
docker-compose up -d

# 准备本地大模型
ollama pull llava-phi3

### 2. 安装依赖
pip install -r requirements.txt

### 3. 配置API
你需要一个 Tavily API Key 用于联网搜索。
export TAVILY_API_KEY="tvly-xxxxxxxxxxxx"

### 4. 运行应用
chainlit run app.py -w

## 📂 项目结构
.
├── src/
│   ├── agent_graph.py    # LangGraph 智能体编排
│   ├── visual_reranker.py# SigLIP 视觉重排序核心
│   ├── local_llm.py      # Ollama 接口封装
│   └── vector_store.py   # Qdrant 数据库接口
├── app.py                # Chainlit 前端入口
├── docker-compose.yml    # 向量库配置
└── requirements.txt      # 依赖清单

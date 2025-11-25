import os
from typing import TypedDict, List, Annotated
import operator
from langgraph.graph import StateGraph, END

# 引入我们要好的三个零件
from src.visual_reranker import VisualReranker
from src.local_llm import LocalLLM
from src.vector_store import VectorDB

# 引入 Tavily 搜索工具
from tavily import TavilyClient

# --- 1. 定义 Agent 的状态 (State) ---
# 这个字典就像 Agent 的"短期记忆"，在各个步骤间传递数据
class AgentState(TypedDict):
    query: str                # 用户问题
    web_results_text: List[str] # 原始搜索到的文本
    web_results_images: List[str] # 原始搜索到的图片 URL
    
    top_text_chunks: List[str]  # 经过 Qdrant 筛选后的高质量文本
    top_image_url: str          # 经过 SigLIP 筛选后的最佳图片
    
    final_answer: str           # 最终生成的回答

# --- 2. 初始化各个组件 (单例模式) ---
# 这样避免每次运行节点都重新加载模型
print("--- [System] Initializing Agent Components ---")
# 视觉组件 (GPU)
visual_reranker = VisualReranker() 
# 大脑组件 (GPU/Ollama) - 确保 Ollama 已经运行
llm_engine = LocalLLM(model_name="llava-phi3") 
# 记忆组件 (CPU/Qdrant)
vector_db = VectorDB(collection_name="current_search_session") 
# 搜索组件
tavily = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))
print("--- [System] Agent Components Ready ---")


# --- 3. 定义节点 (Nodes) - Agent 的动作 ---

def node_web_search(state: AgentState):
    """
    动作：联网搜索
    """
    query = state["query"]
    print(f"\n🤖 [Agent]: Searching web for '{query}'...")
    
    # 调用 Tavily，要求返回图片
    response = tavily.search(query=query, search_depth="basic", include_images=True, max_results=5)
    
    texts = [res["content"] for res in response["results"]]
    images = response.get("images", [])
    
    return {
        "web_results_text": texts,
        "web_results_images": images
    }

def node_filter_text(state: AgentState):
    """
    动作：文本清洗 (使用 Qdrant)
    原理：Web 搜索结果很杂，先存入向量库，再用 Query 搜出最相关的 Top-3
    """
    query = state["query"]
    texts = state["web_results_text"]
    
    print(f"🤖 [Agent]: Filtering {len(texts)} text chunks using VectorDB...")
    
    # 1. 存入临时记忆 (Qdrant)
    # 实际工程中这里可以给每个 Request 建一个临时 Collection，或者清空旧数据
    # 这里为了演示，我们直接追加，利用相似度检索自动过滤旧数据
    vector_db.add_documents(texts)
    
    # 2. 检索最相关的 3 段话
    results = vector_db.search(query, top_k=3)
    top_chunks = [doc.page_content for doc, score in results]
    
    return {"top_text_chunks": top_chunks}

def node_filter_image(state: AgentState):
    """
    动作：视觉重排序 (使用 SigLIP)
    原理：从一堆网图中，找到真正跟 Query 匹配的那张
    """
    query = state["query"]
    images = state["web_results_images"]
    
    if not images:
        print("🤖 [Agent]: No images found to rerank.")
        return {"top_image_url": None}
        
    print(f"🤖 [Agent]: Reranking {len(images)} images using SigLIP (GPU)...")
    
    # 调用我们的 VisualReranker
    reranked = visual_reranker.rerank(query, images, top_k=1)
    
    best_image = None
    if reranked and reranked[0]["score"] > 0.1: # 设定一个置信度阈值
        best_image = reranked[0]["url"]
        print(f"    -> Found best image (Score: {reranked[0]['score']:.4f})")
    else:
        print("    -> No image passed the relevance threshold.")
        
    return {"top_image_url": best_image}

def node_generate(state: AgentState):
    """
    动作：最终生成
    原理：结合 Top 文本 + Top 图片 -> LLaVA -> 回答
    """
    query = state["query"]
    texts = state["top_text_chunks"]
    image_url = state["top_image_url"]
    
    print("🤖 [Agent]: Synthesizing final answer...")
    
    # 构建 Prompt
    context_text = "\n".join([f"- {t}" for t in texts])
    prompt = f"""
    Based on the following search results, answer the user's question.
    
    Search Results:
    {context_text}
    
    User Question: {query}
    """
    
    if image_url:
        # 如果有图，进行多模态生成 (遗憾的是 LocalLLM 目前只支持本地路径，
        # 为了演示简单，我们这里只进行文本生成，并附上图片链接。
        # 真正的高阶玩法是下载这张图传给 LLaVA，但那需要更多处理代码)
        
        # 这里我们做一个工程上的妥协：
        # 让 LLM 根据文本回答，最后我们在 UI 上展示图片。
        response = llm_engine.chat(prompt)
        final_output = response + f"\n\n[Reference Image]: {image_url}"
    else:
        response = llm_engine.chat(prompt)
        final_output = response
        
    return {"final_answer": final_output}


# --- 4. 构建图 (Graph Construction) ---
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("web_search", node_web_search)
workflow.add_node("filter_text", node_filter_text)
workflow.add_node("filter_image", node_filter_image)
workflow.add_node("generate", node_generate)

# 定义边 (Edges) - 纯线性结构
# Start -> Web Search
workflow.set_entry_point("web_search")

# Web Search -> 并行处理 (在 LangGraph 中可以通过添加多条边实现分
workflow.add_edge("web_search", "filter_text")
workflow.add_edge("filter_text", "filter_image")
workflow.add_edge("filter_image", "generate")

# End
workflow.add_edge("generate", END)

# 编译图
app = workflow.compile()

# --- 5. 运行入口 ---
if __name__ == "__main__":
    import sys
    
    # 获取用户输入
    user_query = "What does the architecture of Transformer look like?"
    if len(sys.argv) > 1:
        user_query = sys.argv[1]
        
    print(f"\n🚀 Starting Nano-Search Agent for: '{user_query}'\n")
    
    # 运行图
    inputs = {"query": user_query}
    result = app.invoke(inputs)
    
    print("\n" + "="*50)
    print("FINAL ANSWER")
    print("="*50)
    print(result["final_answer"])
    print("="*50)
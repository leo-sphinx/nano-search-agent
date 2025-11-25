from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http import models
from typing import List

class VectorDB:
    def __init__(self, collection_name: str = "web_search_cache"):
        print(f"--- [System] Initializing Vector DB ({collection_name}) ---")
        self.collection_name = collection_name
        
        # 1. 初始化 Embedding 模型
        # 使用 all-MiniLM-L6-v2，这是目前性价比最高的 CPU 嵌入模型
        # device="cpu" 显式指定用 CPU，把显存留给你的 VLM 和 SigLIP
        print("Loading Embedding Model (CPU)...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        # 2. 连接本地 Qdrant 容器
        self.url = "http://localhost:6333"
        self.client = QdrantClient(url=self.url)
        
        # 3. 检查并创建集合 (Collection)
        # 如果集合不存在，我们必须手动定义它的向量维度 (384维)
        if not self.client.collection_exists(self.collection_name):
            print(f"Creating new collection: {self.collection_name}")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=384, # all-MiniLM-L6-v2 的固定维度
                    distance=models.Distance.COSINE
                )
            )
            
        # 4. 初始化 LangChain 的 Qdrant 包装器
        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            embedding=self.embeddings,
        )
        print("--- [System] Vector DB Ready ---")

    def add_documents(self, texts: List[str], metadatas: List[dict] = None):
        """
        将文本列表存入数据库
        """
        docs = []
        for i, text in enumerate(texts):
            meta = metadatas[i] if metadatas else {}
            docs.append(Document(page_content=text, metadata=meta))
            
        self.vector_store.add_documents(docs)
        print(f"Stored {len(docs)} documents to Qdrant.")

    def search(self, query: str, top_k: int = 3):
        """
        执行语义搜索
        """
        # similarity_search_with_score 返回 (Document, score) 元组
        # score 越高越相关
        results = self.vector_store.similarity_search_with_score(query, k=top_k)
        return results

# --- 单元测试 ---
if __name__ == "__main__":
    # 1. 初始化
    db = VectorDB()
    
    # 2. 准备测试数据 (模拟一些网页片段)
    sample_texts = [
        "Python is a popular programming language for AI.",
        "Qdrant is a high-performance vector search engine used in RAG.",
        "The NVIDIA RTX 4060 is a great GPU for laptop deep learning.",
        "Pizza is a savory dish of Italian origin."
    ]
    
    # 3. 存入数据
    print("\nIndexing sample data...")
    db.add_documents(sample_texts)
    
    # 4. 执行搜索
    query = "What hardware is good for deep learning?"
    print(f"\nSearching for: '{query}'")
    
    results = db.search(query)
    
    print("-" * 30)
    for doc, score in results:
        print(f"Score: {score:.4f}")
        print(f"Content: {doc.page_content}")
        print("-" * 30)
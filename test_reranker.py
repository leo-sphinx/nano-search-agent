from src.visual_reranker import VisualReranker
import time

# 1. 初始化 (这里会下载模型，第一次运行会比较慢)
reranker = VisualReranker()

# 2. 准备测试数据
# 假设用户搜 "Cute Cat"，我们给一些猫的图，混入一张狗的图
query = "a photo of a cute cat"
test_urls = [
    "https://images.unsplash.com/photo-1529778873920-4da4926a7071?w=500", # 猫
    "https://images.unsplash.com/photo-1543466835-00a7907e9de1?w=500", # 狗
    "https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?w=500", # 猫
    "https://broken-link-test.com/image.jpg" # 测试坏链接
]

print(f"\nUser Query: {query}")
print("Downloading and Reranking...")

start_time = time.time()
results = reranker.rerank(query, test_urls, top_k=3)
end_time = time.time()

print(f"\nDone in {end_time - start_time:.2f} seconds!")
print("-" * 30)
for res in results:
    print(f"Score: {res['score']:.4f} | URL: {res['url']}")
import torch
import httpx
import asyncio
from PIL import Image
from io import BytesIO
from transformers import AutoProcessor, AutoModel
from typing import List, Dict, Union

class VisualReranker:
    def __init__(self, model_name: str = "google/siglip-so400m-patch14-384"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading Visual Reranker model ({model_name}) to {self.device}...")
        
        # 加载预处理和模型
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        
        # 开启评估模式，冻结参数，节省显存
        self.model.eval()
        print("Visual Reranker ready.")

    async def _download_single_image(self, client: httpx.AsyncClient, url: str) -> Union[Image.Image, None]:
        """下载单张图片的辅助函数"""
        try:
            resp = await client.get(url, timeout=5.0)
            resp.raise_for_status()
            # 转换为 RGB 防止 PNG 透明通道报错
            img = Image.open(BytesIO(resp.content)).convert("RGB")
            return img
        except Exception as e:
            # 实际工程中这里可以打 log
            return None

    async def download_images(self, urls: List[str]) -> List[Union[Image.Image, None]]:
        """并发下载图片"""
        async with httpx.AsyncClient() as client:
            tasks = [self._download_single_image(client, url) for url in urls]
            return await asyncio.gather(*tasks)

    def rerank(self, query_text: str, image_urls: List[str], top_k: int = 3) -> List[Dict]:
        """
        核心功能：根据文本对图片进行重排序
        """
        # 1. 异步下载图片 (在同步函数中运行异步循环)
        images_with_none = asyncio.run(self.download_images(image_urls))
        
        # 2. 过滤下载失败的图片，保留原始索引
        valid_images = []
        valid_indices = []
        for idx, img in enumerate(images_with_none):
            if img is not None:
                valid_images.append(img)
                valid_indices.append(idx)
        
        if not valid_images:
            return []

        # 3. 预处理输入
        # SigLIP 同时处理文本和图片
        inputs = self.processor(
            text=[query_text], 
            images=valid_images, 
            padding="max_length", 
            truncation=True,
            return_tensors="pt"
        ).to(self.device)

        # 4. 推理 (Inference)
        with torch.no_grad():
            outputs = self.model(**inputs)
            
            # 获取 logits_per_text: [1, num_images]
            # 这是 Query 文本和每张图片的相似度分数
            logits = outputs.logits_per_text
            
            # Sigmoid 归一化处理 (SigLIP 特性)
            probs = torch.sigmoid(logits).squeeze().cpu().numpy() 
            
            # 如果只有一张图，probs 是一个标量，需要转为数组处理
            if probs.shape == ():
                probs = [probs]

        # 5. 排序并构建结果
        # 将分数和原始 URL 对应起来
        results = []
        for i, score in enumerate(probs):
            original_idx = valid_indices[i]
            results.append({
                "url": image_urls[original_idx],
                "score": float(score),
                "index": original_idx
            })
            
        # 按分数降序排列
        results.sort(key=lambda x: x["score"], reverse=True)
        
        return results[:top_k]
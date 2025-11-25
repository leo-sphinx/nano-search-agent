from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage
import base64
from io import BytesIO
from PIL import Image

class LocalLLM:
    def __init__(self, model_name="llava-phi3", temperature=0):
        """
        初始化本地大模型接口
        """
        print(f"--- [System] Connecting to Local LLM ({model_name})... ---")
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            # 保持上下文窗口适中，防止显存爆炸
            num_ctx=4096 
        )
        print(f"--- [System] LLM Ready ---")

    def chat(self, prompt: str):
        """纯文本对话"""
        response = self.llm.invoke(prompt)
        return response.content

    def chat_with_image(self, prompt: str, image_path: str):
        """
        图文对话
        :param image_path: 本地图片路径 (我们后续会处理 URL 图片转本地)
        """
        # 1. 读取图片并转为 Base64
        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')

        # 2. 构建多模态消息 (LangChain 标准格式)
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                },
            ]
        )
        
        # 3. 推理
        response = self.llm.invoke([message])
        return response.content

# 简单的自测代码
if __name__ == "__main__":
    # 确保你有一张测试图片，或者你可以暂时注释掉 chat_with_image 的调用
    bot = LocalLLM()
    print("Testing Text Chat:")
    print(bot.chat("Hello! Who are you?"))
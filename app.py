import chainlit as cl
from src.agent_graph import app as agent_app
import os
import httpx # <--- 新增：用于后端下载图片

# 确保 API Key 存在
if not os.environ.get("TAVILY_API_KEY"):
    # 这里为了防呆，保留这个检查，虽然你已经在 bashrc 里设好了
    pass 

@cl.on_chat_start
async def start():
    await cl.Message(content="👋 欢迎使用 Nano-Search Agent! \n请输入你想搜索的内容（例如：Transformer 架构图...）").send()

@cl.on_message
async def main(message: cl.Message):
    user_query = message.content
    
    async with cl.Step(name="Nano-Search Agent") as step:
        step.input = user_query
        
        # 1. 调用 Agent
        inputs = {"query": user_query}
        # 这里的 invoke 是同步的，为了不阻塞 UI，建议放到线程池里，但为了代码简单先这样
        result = await cl.make_async(agent_app.invoke)(inputs)
        
        final_text = result["final_answer"]
        top_image_url = result.get("top_image_url")
        
        step.output = "搜索完成"

    elements = []
    if top_image_url:
        # --- 修复核心：后端代理下载图片 ---
        try:
            async with httpx.AsyncClient() as client:
                # 伪装 User-Agent，防止被拦截
                headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
                resp = await client.get(top_image_url, headers=headers, timeout=5.0)
                
                if resp.status_code == 200:
                    # 使用 content (二进制) 而不是 url
                    image_content = resp.content
                    elements.append(
                        cl.Image(
                            name="ref_image", 
                            content=image_content, # <--- 关键修改：直接传二进制数据
                            display="inline"
                        )
                    )
                else:
                    # 如果下载失败，回退到 URL 模式（虽然可能还是挂）
                    elements.append(cl.Image(name="ref_image", url=top_image_url, display="inline"))
        except Exception as e:
            print(f"图片代理下载失败: {e}")
            # 出错也尝试回退到 URL
            elements.append(cl.Image(name="ref_image", url=top_image_url, display="inline"))
    
    # 2. 发送消息
    await cl.Message(content=final_text, elements=elements).send()
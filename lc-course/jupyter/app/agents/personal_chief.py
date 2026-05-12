import json
import os
import re
import sqlite3

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langgraph.checkpoint.sqlite import SqliteSaver
from tavily import TavilyClient

from app.common.logger import logger

# 1. 加载环境变量
load_dotenv()

# 2. web 搜索工具，使用 Tavily 作为通用网页搜索工具
tavily = TavilySearch(
    max_results=5,
    topic="general",
)

# 3. Tavily 原生客户端，用于补充图片搜索
tavily_client = TavilyClient()


@tool
def web_search(query: str):
    """搜索网页信息。"""
    logger.info("web_search: %s", query)
    return tavily.invoke(query)


# 4. 多模态模型
model = init_chat_model(
    model="qwen3-omni-flash",
    model_provider="openai",
    base_url=os.getenv("DASHSCOPE_BASE_URL"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
)

# 5. 连接 sqlite，并使用基于当前文件的绝对路径，避免启动目录变化导致路径错误
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "personal_chief.db")
connection = sqlite3.connect(DB_PATH, check_same_thread=False)

# 6. 初始化 checkpointer，并自动建表
checkpointer = SqliteSaver(connection)
checkpointer.setup()

# 7. 额外保存 assistant 推荐图片，便于历史消息回显
connection.execute(
    """
    CREATE TABLE IF NOT EXISTS assistant_media (
        message_id TEXT PRIMARY KEY,
        thread_id TEXT NOT NULL,
        image_urls TEXT NOT NULL
    )
    """
)
connection.commit()

# 8. Agent 系统提示词
system_prompt = """
你是一名私人厨师。收到用户提供的食材照片或清单后，请按以下流程操作：
1. 识别和评估食材：若用户提供照片，先识别可见食材，并整理出“当前可用食材清单”。
2. 智能食谱检索：优先调用 web_search 工具，以可用食材为关键词查找可行菜谱。
3. 综合评估与排序：从营养价值和制作难度两个维度给候选菜谱打分并排序。
4. 结构化输出：输出清晰的推荐报告，包含菜品信息、得分和推荐理由。
5. 图文结合：如果有相关参考图，优先给出真实菜品参考图，不要使用 https://example.com 网站中的图片进行展示，你可以使用别的网站的图片进行展示。
请优先调用工具，不要凭空编造检索结果。
"""

# 9. 创建 Agent
agent = create_agent(
    model=model,
    tools=[web_search],
    checkpointer=checkpointer,
    system_prompt=system_prompt,
)


def build_user_message(prompt: str, image: str) -> HumanMessage:
    """根据是否带图，封装用户消息。"""
    if not image or image.strip() == "":
        return HumanMessage(content=prompt)
    return HumanMessage(
        content=[
            {"type": "image", "url": image},
            {"type": "text", "text": prompt},
        ]
    )


def extract_recipe_titles(answer: str, limit: int = 3) -> list[str]:
    """从大模型回答中提取候选菜名，用于后续图片搜索。"""
    titles: list[str] = []
    patterns = [
        r"(?m)^#{1,6}\s+(.+?)\s*$",
        r"(?m)^\d+[\.、)]\s*([^\n:：]{2,40})",
        r"(?m)^[一二三四五六七八九十]+[、.]\s*([^\n:：]{2,40})",
        r"(?m)^\*\*([^*\n]{2,40})\*\*",
    ]
    skip_words = ("推荐理由", "营养", "做法", "评分", "总结", "注意事项")

    for pattern in patterns:
        for match in re.findall(pattern, answer):
            title = re.sub(r"\s+", " ", match).strip(" -*:：")
            if not title or any(word in title for word in skip_words):
                continue
            if title not in titles:
                titles.append(title)
            if len(titles) >= limit:
                return titles
    return titles


def search_recipe_images(answer: str, prompt: str, limit: int = 3) -> list[str]:
    """根据菜名搜索成品参考图。"""
    queries = [f"{title} 成品图 菜谱" for title in extract_recipe_titles(answer, limit=limit)]
    if not queries:
        queries = [f"{prompt} 菜品 成品图"]

    image_urls: list[str] = []
    for query in queries[:limit]:
        try:
            result = tavily_client.search(
                query=query,
                topic="general",
                max_results=3,
                include_images=True,
                include_answer=False,
                include_raw_content=False,
            )
        except Exception as exc:
            logger.warning("image search failed for %s: %s", query, exc)
            continue

        for url in result.get("images", []) or []:
            if not url or "example.com" in url or url in image_urls:
                continue
            image_urls.append(url)
            if len(image_urls) >= limit:
                return image_urls
    return image_urls


def render_image_markdown(image_urls: list[str]) -> str:
    """为了兼容当前静态前端，将图片 URL 转成 Markdown 图片语法。"""
    if not image_urls:
        return ""
    lines = ["", "", "参考图片："]
    for idx, url in enumerate(image_urls, start=1):
        lines.append(f"![推荐菜品{idx}]({url})")
    return "\n".join(lines)


def get_latest_ai_message(thread_id: str) -> AIMessage | None:
    """读取当前线程最新一条 AI 消息。"""
    checkpoint = checkpointer.get({"configurable": {"thread_id": thread_id}})
    if not checkpoint:
        return None

    channel_values = checkpoint.get("channel_values") or {}
    messages = channel_values.get("messages") or []
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            return msg
    return None


def save_message_images(thread_id: str, message_id: str, image_urls: list[str]) -> None:
    """把 assistant 对应的推荐图片保存下来，用于历史会话回显。"""
    if not message_id or not image_urls:
        return

    connection.execute(
        """
        INSERT INTO assistant_media (message_id, thread_id, image_urls)
        VALUES (?, ?, ?)
        ON CONFLICT(message_id) DO UPDATE SET
            thread_id = excluded.thread_id,
            image_urls = excluded.image_urls
        """,
        (message_id, thread_id, json.dumps(image_urls, ensure_ascii=False)),
    )
    connection.commit()


def get_message_images(message_id: str | None) -> list[str]:
    """读取某条 assistant 消息绑定的推荐图片。"""
    if not message_id:
        return []

    row = connection.execute(
        "SELECT image_urls FROM assistant_media WHERE message_id = ?",
        (message_id,),
    ).fetchone()
    if not row:
        return []

    try:
        return json.loads(row[0])
    except json.JSONDecodeError:
        return []


def attach_images_to_latest_message(thread_id: str, prompt: str, answer: str) -> list[str]:
    """为当前最新回复搜索图片，并绑定到对应的 assistant 消息。"""
    if not answer:
        return []

    image_urls = search_recipe_images(answer, prompt)
    latest_ai = get_latest_ai_message(thread_id)
    if latest_ai and image_urls:
        save_message_images(thread_id, latest_ai.id or "", image_urls)
    return image_urls


def recommend_recipes(prompt: str, image: str, thread_id: str) -> dict:
    """非流式推荐接口：返回结构化文本和图片 URL。"""
    logger.info("[recommend] prompt=%s image=%s thread_id=%s", prompt, image, thread_id)
    message = build_user_message(prompt, image)
    response = agent.invoke(
        {"messages": [message]},
        {"configurable": {"thread_id": thread_id}},
    )

    answer = ""
    for msg in reversed(response.get("messages") or []):
        if isinstance(msg, AIMessage) and msg.content:
            answer = msg.content if isinstance(msg.content, str) else str(msg.content)
            break

    image_urls = attach_images_to_latest_message(thread_id, prompt, answer)
    return {
        "content": answer,
        "image_urls": image_urls,
        "thread_id": thread_id,
    }


# 流式对话
async def search_recipes(prompt: str, image: str, thread_id: str):
    """流式输出推荐文本，并在末尾补充推荐图片。"""
    logger.info("[user] prompt=%s image=%s thread_id=%s", prompt, image, thread_id)
    try:
        message = build_user_message(prompt, image)
        parts: list[str] = []

        # 流式调用 Agent
        for chunk, metadata in agent.stream(
            {"messages": [message]},
            {"configurable": {"thread_id": thread_id}},
            stream_mode="messages",
        ):
            if isinstance(chunk, AIMessageChunk) and chunk.content:
                content = chunk.content if isinstance(chunk.content, str) else str(chunk.content)
                parts.append(content)
                yield content

        answer = "".join(parts).strip()
        image_urls = attach_images_to_latest_message(thread_id, prompt, answer)
        image_markdown = render_image_markdown(image_urls)
        if image_markdown:
            yield image_markdown

    except Exception as exc:
        logger.error("[error] %s", exc)
        yield "信息检索失败，请稍后重试或手动输入食材清单。"


# 清空会话
def clear_messages(thread_id: str):
    """清空会话。"""
    logger.info("clear thread_id=%s", thread_id)
    checkpointer.delete_thread(thread_id)
    connection.execute("DELETE FROM assistant_media WHERE thread_id = ?", (thread_id,))
    connection.commit()


# 获取会话历史
def get_messages(thread_id: str) -> list[dict[str, str]]:
    """获取会话历史，并补充 assistant 推荐图片。"""
    logger.info("get history thread_id=%s", thread_id)
    checkpoint = checkpointer.get({"configurable": {"thread_id": thread_id}})
    if not checkpoint:
        return []

    channel_values = checkpoint.get("channel_values")
    if not channel_values:
        return []

    messages = channel_values.get("messages", [])
    if not messages:
        return []

    result = []
    for msg in messages:
        if not msg.content:
            continue

        if isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            image_urls = get_message_images(msg.id)
            if image_urls:
                content += render_image_markdown(image_urls)
            result.append({"role": "assistant", "content": content, "image_urls": image_urls})

    return result

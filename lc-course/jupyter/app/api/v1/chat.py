from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.agents.personal_chief import clear_messages, get_messages, recommend_recipes, search_recipes
from app.models.schemas import ChatRequest

router = APIRouter()

# 导入在 personal_chief.py 中定义的对话相关函数


@router.post("/chat/stream")
async def chat_endpoint(request: ChatRequest):
    """流式对话。"""
    return StreamingResponse(
        search_recipes(request.message, request.image_url, request.thread_id),
        media_type="text/event-stream",
    )


@router.post("/chat/recommend")
async def recommend_endpoint(request: ChatRequest):
    """结构化推荐结果，包含文本和图片 URL。"""
    return recommend_recipes(request.message, request.image_url, request.thread_id)


@router.get("/chat/messages")
async def get_chat_messages(thread_id: str):
    """获取历史消息。"""
    return {"messages": get_messages(thread_id)}


@router.delete("/chat/messages")
async def clear_chat_messages(thread_id: str):
    """清空历史消息。"""
    clear_messages(thread_id)
    return {"success": True}

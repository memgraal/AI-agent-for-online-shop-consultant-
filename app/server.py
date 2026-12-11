import uvicorn

from app.config import settings


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        ws="websockets",
        ws_max_size=settings.api_max_message_bytes,
        ws_max_queue=settings.api_websocket_max_queue,
    )

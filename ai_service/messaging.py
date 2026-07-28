# -*- coding: utf-8 -*-
"""
ai_service/messaging.py
-----------------------
Module xử lý giao tiếp với RabbitMQ.

Vai trò của AI Service với RabbitMQ:
  1. CONSUMER (Lắng nghe):
     - Queue 'session.commands': Nhận lệnh start/stop session từ API Gateway
  2. PUBLISHER (Phát):
     - Queue 'tsii.results': Đẩy kết quả JSON điểm TSII sau mỗi chu kỳ xử lý
"""

import asyncio
import json
import logging
import os
from typing import Optional

import aio_pika

logger = logging.getLogger("ai_service.messaging")

# ---------------------------------------------------------------------------
# Cấu hình kết nối RabbitMQ
# ---------------------------------------------------------------------------
RABBITMQ_URL = os.environ.get("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/")

# Tên các Queue
QUEUE_COMMANDS = "session.commands"  # Lệnh start/stop từ API Gateway → AI Service
QUEUE_RESULTS  = "tsii.results"      # Kết quả TSII từ AI Service → API Gateway / DB


# ---------------------------------------------------------------------------
# Publisher: Gửi kết quả TSII vào Queue
# ---------------------------------------------------------------------------

async def publish_tsii_result(channel: aio_pika.Channel, result: dict):
    """
    Gửi kết quả JSON của TSII vào queue 'tsii.results'.
    API Gateway hoặc Consumer khác (DB Writer) sẽ đọc và xử lý.
    """
    await channel.default_exchange.publish(
        aio_pika.Message(
            body=json.dumps(result, ensure_ascii=False).encode(),
            content_type="application/json",
        ),
        routing_key=QUEUE_RESULTS,
    )


# ---------------------------------------------------------------------------
# Consumer: Lắng nghe lệnh start/stop từ Queue
# ---------------------------------------------------------------------------

async def start_command_consumer(registry):
    """
    Kết nối RabbitMQ và bắt đầu lắng nghe queue 'session.commands'.
    Mỗi lệnh nhận được sẽ được xử lý (start hoặc stop session).

    Tham số:
        registry: SessionRegistry instance từ ai_service/main.py
    """
    try:
        connection = await aio_pika.connect_robust(RABBITMQ_URL)
        async with connection:
            channel = await connection.channel()

            # Khai báo Queue (idempotent — nếu đã tồn tại thì không tạo lại)
            commands_queue = await channel.declare_queue(QUEUE_COMMANDS, durable=True)
            await channel.declare_queue(QUEUE_RESULTS, durable=True)

            logger.info(f"[MQ] Đang lắng nghe queue: '{QUEUE_COMMANDS}'")

            async with commands_queue.iterator() as queue_iter:
                async for message in queue_iter:
                    async with message.process():
                        await _handle_command(message, channel, registry)

    except Exception as e:
        logger.error(f"[MQ] Lỗi kết nối RabbitMQ: {e}")


async def _handle_command(
    message: aio_pika.IncomingMessage,
    channel: aio_pika.Channel,
    registry,
):
    """Phân tích và thực thi lệnh nhận được từ Queue."""
    try:
        payload = json.loads(message.body)
        action = payload.get("action")
        session_id = payload.get("session_id")

        if action == "start":
            rtsp_url    = payload.get("rtsp_url", "")
            d_threshold = payload.get("d_threshold", 3.5)
            beta        = payload.get("beta", 0.7)
            alpha       = payload.get("alpha", 2.0)

            from core.config import DEFAULT_RTSP
            rtsp = rtsp_url or DEFAULT_RTSP

            session = registry.create_session(
                rtsp_url=rtsp,
                d_threshold=d_threshold,
                beta=beta,
                alpha=alpha,
                session_id=session_id,
            )
            logger.info(f"[MQ] ✅ Đã start session '{session.session_id}' (rtsp: {rtsp})")

            # Phát xác nhận ngược lại để API Gateway biết đã xử lý xong
            ack_payload = {
                "event": "session_started",
                "session_id": session.session_id,
                "rtsp_url": session.rtsp_url,
                "is_running": session.is_running,
            }
            await publish_tsii_result(channel, ack_payload)

        elif action == "stop":
            stopped = registry.stop_session(session_id)
            logger.info(f"[MQ] 🛑 Stop session '{session_id}': {'OK' if stopped else 'Không tìm thấy'}")

        else:
            logger.warning(f"[MQ] ⚠️ Lệnh không xác định: {action}")

    except Exception as e:
        logger.error(f"[MQ] ❌ Lỗi xử lý lệnh: {e}")

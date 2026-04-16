"""
telegram_notifier.py
---------------------
ส่งการแจ้งเตือนผ่าน Telegram Bot เมื่อพบบุคคลตามหมายจับ
"""

import logging
import asyncio
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests

from wanted_db_manager import WantedPerson

logger = logging.getLogger(__name__)


class TelegramNotifier:
    """
    ส่งข้อความและรูปภาพแจ้งเตือนผ่าน Telegram Bot API

    Args:
        bot_token: Token ของ Telegram Bot (รับจาก @BotFather)
        chat_id: Chat ID ที่ต้องการส่งข้อความ
        timeout: timeout สำหรับ HTTP request (วินาที)
    """

    BASE_URL = "https://api.telegram.org/bot{token}"

    def __init__(self, bot_token: str, chat_id: str, timeout: int = 15):
        if not bot_token or not chat_id:
            raise ValueError("TELEGRAM_BOT_TOKEN และ TELEGRAM_CHAT_ID ต้องไม่ว่างเปล่า")

        self.bot_token = bot_token
        self.chat_id = str(chat_id)
        self.timeout = timeout
        self._base = self.BASE_URL.format(token=bot_token)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def notify_match(
        self,
        person: WantedPerson,
        similarity: float,
        evidence_image_path: Optional[str] = None,
    ) -> bool:
        """
        ส่งการแจ้งเตือนเมื่อพบบุคคลตามหมายจับ

        Args:
            person: ข้อมูลบุคคลตามหมายจับ
            similarity: ค่าความคล้ายคลึง (0.0–1.0)
            evidence_image_path: path รูปภาพหลักฐาน (ถ้ามี)

        Returns:
            True หากส่งสำเร็จ
        """
        message = self._build_message(person, similarity)
        success = False

        if evidence_image_path and Path(evidence_image_path).exists():
            success = self._send_photo(evidence_image_path, caption=message)
        else:
            success = self._send_message(message)

        if success:
            logger.info("ส่งแจ้งเตือน Telegram สำเร็จ: %s", person.name)
        else:
            logger.error("ส่งแจ้งเตือน Telegram ล้มเหลว: %s", person.name)

        return success

    def notify_system_start(self, db_count: int, threshold: float) -> bool:
        """แจ้งเตือนเมื่อระบบเริ่มทำงาน"""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        message = (
            "✅ *ระบบตรวจจับใบหน้าเริ่มทำงานแล้ว*\n\n"
            f"🕐 เวลา: {ts}\n"
            f"📋 ฐานข้อมูลหมายจับ: *{db_count}* คน\n"
            f"🎯 ค่า Threshold: *{threshold * 100:.0f}%*\n\n"
            "_ระบบกำลังตรวจสอบใบหน้าอยู่..._"
        )
        return self._send_message(message)

    def notify_system_stop(self) -> bool:
        """แจ้งเตือนเมื่อระบบหยุดทำงาน"""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        message = (
            "🛑 *ระบบตรวจจับใบหน้าหยุดทำงานแล้ว*\n\n"
            f"🕐 เวลา: {ts}"
        )
        return self._send_message(message)

    def test_connection(self) -> bool:
        """ทดสอบการเชื่อมต่อกับ Telegram Bot"""
        try:
            resp = requests.get(
                f"{self._base}/getMe",
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                bot_info = resp.json().get("result", {})
                logger.info(
                    "เชื่อมต่อ Telegram Bot สำเร็จ: @%s",
                    bot_info.get("username", "unknown"),
                )
                return True
            else:
                logger.error("ทดสอบ Telegram ล้มเหลว: %s", resp.text)
                return False
        except Exception as e:
            logger.error("ไม่สามารถเชื่อมต่อ Telegram: %s", e)
            return False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_message(self, person: WantedPerson, similarity: float) -> str:
        """สร้างข้อความแจ้งเตือน"""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        similarity_pct = similarity * 100
        bar = self._similarity_bar(similarity)

        return (
            "🚨 *พบบุคคลคล้ายตามหมายจับ!*\n"
            "━━━━━━━━━━━━━━━━━\n"
            f"👤 *ชื่อ:* {person.name}\n"
            f"📁 *หมายเลขคดี:* {person.case_id}\n"
            f"📝 *รายละเอียด:* {person.description}\n"
            "━━━━━━━━━━━━━━━━━\n"
            f"🎯 *ความคล้ายคลึง:* {similarity_pct:.1f}%\n"
            f"{bar}\n"
            "━━━━━━━━━━━━━━━━━\n"
            f"🕐 *เวลาที่พบ:* {ts}\n\n"
            "⚠️ _กรุณาตรวจสอบและดำเนินการตามขั้นตอน_"
        )

    def _similarity_bar(self, similarity: float) -> str:
        """สร้าง progress bar แสดงความคล้ายคลึง"""
        filled = int(similarity * 10)
        empty = 10 - filled
        return f"[{'█' * filled}{'░' * empty}] {similarity * 100:.1f}%"

    def _send_message(self, text: str) -> bool:
        """ส่งข้อความ Markdown ผ่าน Telegram"""
        try:
            resp = requests.post(
                f"{self._base}/sendMessage",
                json={
                    "chat_id": self.chat_id,
                    "text": text,
                    "parse_mode": "Markdown",
                },
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                return True
            else:
                logger.error("sendMessage ล้มเหลว [%d]: %s", resp.status_code, resp.text)
                return False
        except requests.exceptions.Timeout:
            logger.error("sendMessage timeout")
            return False
        except Exception as e:
            logger.error("sendMessage exception: %s", e)
            return False

    def _send_photo(self, image_path: str, caption: str = "") -> bool:
        """ส่งรูปภาพพร้อม caption ผ่าน Telegram"""
        try:
            with open(image_path, "rb") as photo:
                resp = requests.post(
                    f"{self._base}/sendPhoto",
                    data={
                        "chat_id": self.chat_id,
                        "caption": caption,
                        "parse_mode": "Markdown",
                    },
                    files={"photo": photo},
                    timeout=self.timeout,
                )
            if resp.status_code == 200:
                return True
            else:
                # หากส่งรูปไม่ได้ ลองส่งแค่ข้อความ
                logger.warning("sendPhoto ล้มเหลว [%d] — ส่งแค่ข้อความแทน", resp.status_code)
                return self._send_message(caption)
        except Exception as e:
            logger.error("sendPhoto exception: %s — ส่งแค่ข้อความแทน", e)
            return self._send_message(caption)

    def send_async(
        self,
        person: WantedPerson,
        similarity: float,
        evidence_image_path: Optional[str] = None,
    ):
        """ส่งการแจ้งเตือนใน background thread (ไม่บล็อก main loop)"""
        t = threading.Thread(
            target=self.notify_match,
            args=(person, similarity, evidence_image_path),
            daemon=True,
        )
        t.start()

"""
telegram_notifier.py
--------------------
ส่งการแจ้งเตือนผ่าน Telegram Bot API เมื่อพบบุคคลตามหมายจับ

ฟีเจอร์:
  - ส่งข้อความ Markdown พร้อมรูปภาพหลักฐาน
  - Retry อัตโนมัติ 3 รอบกรณีเครือข่ายขัดข้อง (exponential backoff)
  - send_async() ส่งใน background thread ไม่บล็อก video loop
"""

import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests

from wanted_db_manager import WantedPerson

logger = logging.getLogger(__name__)

_TELEGRAM_BASE = "https://api.telegram.org/bot{token}"
_MAX_RETRIES   = 3
_RETRY_BASE_SEC = 2      # 2 → 4 → 8 วินาที (exponential backoff)


class TelegramNotifier:
    """
    ส่งข้อความและรูปภาพแจ้งเตือนผ่าน Telegram Bot API

    Args:
        bot_token : Token ของ Telegram Bot (รับจาก @BotFather)
        chat_id   : Chat ID ที่ต้องการส่ง (ใส่ได้ทั้ง user ID และ group ID)
        timeout   : timeout สำหรับแต่ละ HTTP request (วินาที)
    """

    def __init__(self, bot_token: str, chat_id: str, timeout: int = 15):
        if not bot_token or not chat_id:
            raise ValueError("TELEGRAM_BOT_TOKEN และ TELEGRAM_CHAT_ID ต้องไม่ว่าง")
        self.bot_token = bot_token
        self.chat_id = str(chat_id)
        self.timeout = timeout
        self._base = _TELEGRAM_BASE.format(token=bot_token)

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def notify_match(
        self,
        person: WantedPerson,
        similarity: float,
        evidence_image_path: Optional[str] = None,
    ) -> bool:
        """
        ส่งการแจ้งเตือนเมื่อพบบุคคลตามหมายจับ

        Args:
            person              : ข้อมูลบุคคลตามหมายจับ
            similarity          : ค่าความคล้ายคลึง (0.0–1.0)
            evidence_image_path : path รูปภาพหลักฐาน (ถ้ามี)

        Returns:
            True ถ้าส่งสำเร็จ
        """
        message = _build_alert_message(person, similarity)

        if evidence_image_path and Path(evidence_image_path).exists():
            success = self._send_photo_with_retry(evidence_image_path, caption=message)
        else:
            success = self._send_message_with_retry(message)

        if success:
            logger.info("ส่งแจ้งเตือน Telegram สำเร็จ: %s", person.name)
        else:
            logger.error("ส่งแจ้งเตือน Telegram ล้มเหลวหลังลองซ้ำ: %s", person.name)

        return success

    def notify_system_start(self, db_count: int, threshold: float) -> bool:
        """แจ้งเตือนผ่าน Telegram เมื่อระบบเริ่มทำงาน"""
        ts = _escape_md(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        msg = (
            "✅ *ระบบตรวจจับใบหน้าเริ่มทำงานแล้ว*\n\n"
            f"🕐 เวลา: {ts}\n"
            f"📋 ฐานข้อมูลหมายจับ: *{db_count}* คน\n"
            f"🎯 ค่า Threshold: *{threshold * 100:.0f}%*\n\n"
            "_ระบบกำลังตรวจสอบใบหน้าอยู่_"
        )
        return self._send_message_with_retry(msg)

    def notify_system_stop(self) -> bool:
        """แจ้งเตือนผ่าน Telegram เมื่อระบบหยุดทำงาน"""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        msg = (
            "🛑 *ระบบตรวจจับใบหน้าหยุดทำงานแล้ว*\n\n"
            f"🕐 เวลา: {ts}"
        )
        return self._send_message_with_retry(msg)

    def test_connection(self) -> bool:
        """ทดสอบการเชื่อมต่อ Telegram Bot"""
        try:
            resp = requests.get(f"{self._base}/getMe", timeout=self.timeout)
            if resp.status_code == 200:
                bot_info = resp.json().get("result", {})
                logger.info(
                    "เชื่อมต่อ Telegram Bot สำเร็จ: @%s",
                    bot_info.get("username", "unknown"),
                )
                return True
            logger.error("getMe ล้มเหลว [%d]: %s", resp.status_code, resp.text[:200])
            return False
        except Exception as e:
            logger.error("ไม่สามารถเชื่อมต่อ Telegram: %s", e)
            return False

    def send_async(
        self,
        person: WantedPerson,
        similarity: float,
        evidence_image_path: Optional[str] = None,
    ) -> None:
        """ส่งการแจ้งเตือนใน background thread (ไม่บล็อก video loop)"""
        t = threading.Thread(
            target=self.notify_match,
            args=(person, similarity, evidence_image_path),
            daemon=True,
            name=f"tg-alert-{person.id}",
        )
        t.start()

    # -----------------------------------------------------------------------
    # Private: HTTP with retry
    # -----------------------------------------------------------------------

    def _send_message_with_retry(self, text: str) -> bool:
        """ส่งข้อความ พร้อม retry 3 รอบ (exponential backoff)"""
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                resp = requests.post(
                    f"{self._base}/sendMessage",
                    json={
                        "chat_id": self.chat_id,
                        "text": text,
                        "parse_mode": "MarkdownV2",
                    },
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    return True
                logger.warning(
                    "sendMessage ล้มเหลว [%d] รอบที่ %d: %s",
                    resp.status_code, attempt, resp.text[:200],
                )
            except requests.exceptions.Timeout:
                logger.warning("sendMessage timeout รอบที่ %d", attempt)
            except requests.exceptions.RequestException as e:
                logger.warning("sendMessage exception รอบที่ %d: %s", attempt, e)

            if attempt < _MAX_RETRIES:
                time.sleep(_RETRY_BASE_SEC ** attempt)

        return False

    def _send_photo_with_retry(self, image_path: str, caption: str = "") -> bool:
        """ส่งรูปภาพ + caption พร้อม retry; fallback เป็นข้อความถ้าส่งรูปไม่ได้"""
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                with open(image_path, "rb") as photo:
                    resp = requests.post(
                        f"{self._base}/sendPhoto",
                        data={
                            "chat_id": self.chat_id,
                            "caption": caption,
                            "parse_mode": "MarkdownV2",
                        },
                        files={"photo": photo},
                        timeout=self.timeout,
                    )
                if resp.status_code == 200:
                    return True
                logger.warning(
                    "sendPhoto ล้มเหลว [%d] รอบที่ %d",
                    resp.status_code, attempt,
                )
            except requests.exceptions.Timeout:
                logger.warning("sendPhoto timeout รอบที่ %d", attempt)
            except requests.exceptions.RequestException as e:
                logger.warning("sendPhoto exception รอบที่ %d: %s", attempt, e)

            if attempt < _MAX_RETRIES:
                time.sleep(_RETRY_BASE_SEC ** attempt)

        # fallback: ส่งแค่ข้อความ
        logger.info("fallback: ส่งแค่ข้อความแทน sendPhoto")
        return self._send_message_with_retry(caption)


# ---------------------------------------------------------------------------
# Helper: สร้างข้อความแจ้งเตือน
# ---------------------------------------------------------------------------

def _escape_md(text: str) -> str:
    """Escape อักขระพิเศษ Markdown ที่อาจทำให้ Telegram parse_mode ผิดพลาด"""
    special = r"_*[]()~`>#+-=|{}.!"
    return "".join(f"\\{c}" if c in special else c for c in str(text))


def _similarity_bar(similarity: float, width: int = 10) -> str:
    """สร้าง progress bar แสดงระดับความคล้ายคลึง"""
    filled = round(similarity * width)
    return f"[{'█' * filled}{'░' * (width - filled)}] {similarity * 100:.1f}%"


def _build_alert_message(person: WantedPerson, similarity: float) -> str:
    """สร้างข้อความ Markdown แจ้งเตือนเมื่อพบบุคคลตามหมายจับ"""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bar = _similarity_bar(similarity)

    return (
        "🚨 *พบบุคคลคล้ายตามหมายจับ\\!*\n"
        "━━━━━━━━━━━━━━━━━\n"
        f"👤 *ชื่อ:* {_escape_md(person.name)}\n"
        f"📁 *หมายเลขคดี:* {_escape_md(person.case_id)}\n"
        f"📝 *รายละเอียด:* {_escape_md(person.description)}\n"
        "━━━━━━━━━━━━━━━━━\n"
        f"🎯 *ความคล้ายคลึง:* {similarity * 100:.1f}%\n"
        f"`{bar}`\n"
        "━━━━━━━━━━━━━━━━━\n"
        f"🕐 *เวลาที่พบ:* {_escape_md(ts)}\n\n"
        "⚠️ _กรุณาตรวจสอบและดำเนินการตามขั้นตอน_"
    )

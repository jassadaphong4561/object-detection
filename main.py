"""
main.py
-------
จุดเริ่มต้นของระบบตรวจจับใบหน้าและเปรียบเทียบกับฐานข้อมูลหมายจับ

การใช้งาน:
  python main.py                          # ใช้ webcam (ค่า default)
  python main.py --source 0               # ระบุ webcam index
  python main.py --source video.mp4       # ใช้ไฟล์วิดีโอ
  python main.py --source video.mp4 --no-window  # ไม่แสดงหน้าต่าง
  python main.py --test-image face.jpg    # ทดสอบด้วยรูปภาพ
  python main.py --test-telegram          # ทดสอบการส่ง Telegram
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np

# โหลด .env ก่อน import โมดูลอื่น
from dotenv import load_dotenv
load_dotenv()

from wanted_db_manager import WantedDatabase, WantedPerson
from face_detector import FaceDetector
from telegram_notifier import TelegramNotifier

# ------------------------------------------------------------------
# Logging setup
# ------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("detection.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
def get_config() -> dict:
    return {
        "bot_token": os.getenv("TELEGRAM_BOT_TOKEN", ""),
        "chat_id": os.getenv("TELEGRAM_CHAT_ID", ""),
        "threshold": float(os.getenv("FACE_MATCH_THRESHOLD", "0.80")),
        "camera_source": os.getenv("CAMERA_SOURCE", "0"),
        "wanted_db_path": os.getenv("WANTED_DB_PATH", "wanted_db"),
        "evidence_path": os.getenv("EVIDENCE_PATH", "evidence"),
    }


# ------------------------------------------------------------------
# Main logic
# ------------------------------------------------------------------
def build_on_match_callback(notifier: TelegramNotifier):
    """สร้าง callback ที่จะถูกเรียกเมื่อพบใบหน้าตรงกับหมายจับ"""
    def on_match(
        person: WantedPerson,
        similarity: float,
        frame: np.ndarray,
        face_location: tuple,
        evidence_file: str,
    ):
        # ส่ง Telegram แบบ async เพื่อไม่บล็อก video loop
        notifier.send_async(person, similarity, evidence_file)

    return on_match


def parse_source(source_str: str):
    """แปลง source string เป็น int (webcam index) หรือ string (video path)"""
    try:
        return int(source_str)
    except ValueError:
        return source_str


def cmd_run(args, config: dict):
    """เรียกใช้งานระบบตรวจจับใบหน้าแบบ real-time"""
    # โหลดฐานข้อมูลหมายจับ
    db = WantedDatabase(config["wanted_db_path"])
    count = db.load()
    if count == 0:
        logger.error(
            "ฐานข้อมูลหมายจับว่างเปล่า — กรุณาเพิ่มข้อมูลใน '%s'",
            config["wanted_db_path"],
        )
        sys.exit(1)

    logger.info("โหลดฐานข้อมูลสำเร็จ: %d บุคคล", count)

    # ตั้งค่า Telegram
    notifier = _build_notifier(config)

    # แจ้งเตือนเริ่มระบบ
    if notifier:
        notifier.notify_system_start(count, config["threshold"])

    # สร้าง detector
    detector = FaceDetector(
        wanted_db=db,
        match_threshold=config["threshold"],
        on_match=build_on_match_callback(notifier) if notifier else None,
        evidence_path=config["evidence_path"],
        process_every_n_frames=3,
        alert_cooldown_sec=60,
    )

    source = parse_source(getattr(args, "source", config["camera_source"]))
    show_window = not getattr(args, "no_window", False)

    logger.info("เริ่มระบบ | source=%s | threshold=%.0f%%", source, config["threshold"] * 100)

    try:
        detector.run(source=source, show_window=show_window)
    finally:
        if notifier:
            notifier.notify_system_stop()


def cmd_test_image(args, config: dict):
    """ทดสอบด้วยไฟล์รูปภาพ"""
    db = WantedDatabase(config["wanted_db_path"])
    db.load()

    notifier = _build_notifier(config)

    detector = FaceDetector(
        wanted_db=db,
        match_threshold=config["threshold"],
        on_match=build_on_match_callback(notifier) if notifier else None,
        evidence_path=config["evidence_path"],
    )

    results = detector.process_image(args.test_image)
    print(f"\nผลลัพธ์: พบ {len(results)} ใบหน้า")
    for i, (person, similarity) in enumerate(results, 1):
        if person:
            print(f"  ใบหน้า {i}: {person.name} (คดี: {person.case_id}) — {similarity * 100:.1f}%")
        else:
            print(f"  ใบหน้า {i}: ไม่พบในหมายจับ ({similarity * 100:.1f}%)")


def cmd_test_telegram(config: dict):
    """ทดสอบการส่ง Telegram"""
    notifier = _build_notifier(config)
    if not notifier:
        print("ERROR: กรุณาตั้งค่า TELEGRAM_BOT_TOKEN และ TELEGRAM_CHAT_ID ใน .env")
        sys.exit(1)

    print("ทดสอบเชื่อมต่อ Telegram...")
    if not notifier.test_connection():
        sys.exit(1)

    # ส่งข้อความทดสอบ
    from datetime import datetime
    test_person = WantedPerson(
        id="TEST-001",
        name="ทดสอบระบบ",
        case_id="CASE-TEST-2024",
        description="นี่คือข้อความทดสอบระบบแจ้งเตือน",
        image_path="",
    )
    success = notifier.notify_match(test_person, 0.95, evidence_image_path=None)
    if success:
        print("ส่งข้อความทดสอบสำเร็จ! กรุณาตรวจสอบ Telegram ของคุณ")
    else:
        print("ส่งข้อความทดสอบล้มเหลว")
        sys.exit(1)


def _build_notifier(config: dict):
    """สร้าง TelegramNotifier หรือ None หากไม่ได้ตั้งค่า"""
    token = config["bot_token"]
    chat_id = config["chat_id"]
    if not token or not chat_id:
        logger.warning(
            "ไม่ได้ตั้งค่า TELEGRAM_BOT_TOKEN หรือ TELEGRAM_CHAT_ID — ปิดการแจ้งเตือน Telegram"
        )
        return None
    try:
        return TelegramNotifier(token, chat_id)
    except Exception as e:
        logger.error("สร้าง TelegramNotifier ล้มเหลว: %s", e)
        return None


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="ระบบตรวจจับใบหน้าและเปรียบเทียบกับฐานข้อมูลหมายจับ",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "--source",
        default=None,
        help="Camera index (0,1,...) หรือ path ของไฟล์วิดีโอ\n(default: ค่าจาก CAMERA_SOURCE ใน .env)",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="ไม่แสดงหน้าต่างแสดงผล (headless mode)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="ค่า threshold สำหรับการจับคู่ (0.0–1.0, default: 0.80 = 80%%)",
    )
    parser.add_argument(
        "--test-image",
        metavar="IMAGE_PATH",
        help="ทดสอบด้วยไฟล์รูปภาพแทนกล้อง",
    )
    parser.add_argument(
        "--test-telegram",
        action="store_true",
        help="ทดสอบการส่งข้อความ Telegram",
    )

    args = parser.parse_args()
    config = get_config()

    # Override config จาก argument
    if args.threshold is not None:
        config["threshold"] = args.threshold
    if args.source is not None:
        config["camera_source"] = args.source

    logger.info("=== ระบบตรวจจับใบหน้า — หมายจับ ===")
    logger.info("Threshold: %.0f%%", config["threshold"] * 100)

    if args.test_telegram:
        cmd_test_telegram(config)
    elif args.test_image:
        cmd_test_image(args, config)
    else:
        cmd_run(args, config)


if __name__ == "__main__":
    main()

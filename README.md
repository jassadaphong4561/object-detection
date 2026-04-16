# Face Detection — Wanted Person Matching

ระบบตรวจจับใบหน้าและเปรียบเทียบกับฐานข้อมูลหมายจับ พร้อมแจ้งเตือนผ่าน Telegram เมื่อพบบุคคลที่มีความคล้ายคลึงตั้งแต่ 80% ขึ้นไป

## สถาปัตยกรรมระบบ

```
กล้อง/วิดีโอ
     │
     ▼
┌─────────────────┐
│  FaceDetector   │  ← ตรวจจับใบหน้า + เข้ารหัส (face_recognition/dlib)
└────────┬────────┘
         │ face encoding
         ▼
┌─────────────────┐
│  WantedDatabase │  ← เปรียบเทียบกับฐานข้อมูลหมายจับ
└────────┬────────┘
         │ similarity ≥ 80%
         ▼
┌─────────────────┐
│TelegramNotifier │  ← ส่งแจ้งเตือน + ภาพหลักฐาน
└─────────────────┘
```

## การติดตั้ง

### 1. ติดตั้ง dependencies

```bash
# สำหรับ Ubuntu/Debian
sudo apt-get install -y cmake libboost-all-dev libopenblas-dev

pip install -r requirements.txt
```

### 2. ตั้งค่า Environment Variables

```bash
cp .env.example .env
```

แก้ไขไฟล์ `.env`:

```env
TELEGRAM_BOT_TOKEN=1234567890:ABCdefGHIjklMNOpqrSTUvwxYZ
TELEGRAM_CHAT_ID=your_chat_id
FACE_MATCH_THRESHOLD=0.80
CAMERA_SOURCE=0
```

**วิธีหา Chat ID:** ส่งข้อความหา bot ของคุณ แล้วเปิด `https://api.telegram.org/bot<TOKEN>/getUpdates`

### 3. เตรียมฐานข้อมูลหมายจับ

วางรูปภาพใน `wanted_db/images/` และแก้ไข `wanted_db/persons.json`:

```json
[
  {
    "id": "WANTED-001",
    "name": "ชื่อ-นามสกุล",
    "case_id": "หมายเลขคดี",
    "description": "รายละเอียดคดี",
    "image_file": "wanted_001.jpg"
  }
]
```

## การใช้งาน

```bash
# ใช้ webcam (ค่า default)
python main.py

# ใช้ไฟล์วิดีโอ
python main.py --source video.mp4

# Headless mode (ไม่แสดงหน้าต่าง)
python main.py --no-window

# ทดสอบด้วยรูปภาพ
python main.py --test-image test.jpg

# ทดสอบการส่ง Telegram
python main.py --test-telegram

# ปรับ threshold
python main.py --threshold 0.85
```

## โครงสร้างไฟล์

```
object-detection/
├── main.py                  ← จุดเริ่มต้น
├── face_detector.py         ← ตรวจจับและเปรียบเทียบใบหน้า
├── wanted_db_manager.py     ← จัดการฐานข้อมูลหมายจับ
├── telegram_notifier.py     ← ส่งแจ้งเตือน Telegram
├── requirements.txt
├── .env.example
├── wanted_db/
│   ├── persons.json
│   └── images/              ← วางรูปภาพบุคคลตามหมายจับที่นี่
└── evidence/                ← ภาพหลักฐานที่บันทึกอัตโนมัติ
```

## ตัวอย่างข้อความแจ้งเตือน Telegram

```
🚨 พบบุคคลคล้ายตามหมายจับ!
━━━━━━━━━━━━━━━━━
👤 ชื่อ: นายทดสอบ ระบบหนึ่ง
📁 หมายเลขคดี: CASE-2024-001
📝 รายละเอียด: ต้องสงสัยคดีลักทรัพย์
━━━━━━━━━━━━━━━━━
🎯 ความคล้ายคลึง: 87.3%
[████████░░] 87.3%
━━━━━━━━━━━━━━━━━
🕐 เวลาที่พบ: 2024-01-15 14:30:22

⚠️ กรุณาตรวจสอบและดำเนินการตามขั้นตอน
```

## หมายเหตุ

- ระบบบันทึกภาพหลักฐานลงโฟลเดอร์ `evidence/` อัตโนมัติ
- การแจ้งเตือนมี cooldown 60 วินาที/คน เพื่อป้องกัน spam
- log ทั้งหมดบันทึกลงไฟล์ `detection.log`

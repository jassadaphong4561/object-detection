"""
face_detector.py
----------------
ตรวจจับใบหน้าจากกล้อง/วิดีโอ แล้วเปรียบเทียบกับฐานข้อมูลหมายจับ

Pipeline:
  Frame → Resize (1/4) → HOG Face Detection → Face Encoding
        → Compare with WantedDatabase → on_match callback → Telegram Alert
"""

import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import cv2
import face_recognition
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wanted_db_manager import WantedDatabase, WantedPerson

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Thai-capable font loader
# ใช้ FreeSerif ที่รองรับ Unicode / ภาษาไทย ถ้าไม่มีให้ fallback เป็น default
# --------------------------------------------------------------------------
_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/opentype/tlwg/Garuda.otf",
    "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",   # macOS
    "C:/Windows/Fonts/tahoma.ttf",                            # Windows
]


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


# Pre-cache สองขนาดที่ใช้บ่อย (โหลดครั้งเดียวตอน import)
_FONT_NORMAL = _load_font(18)
_FONT_SMALL = _load_font(14)

# สีใน RGB สำหรับ PIL (OpenCV ใช้ BGR)
_RED_RGB   = (220,  50,  50)
_RED_BG    = (140,   0,   0)
_GREEN_RGB = ( 50, 220,  50)
_GREEN_BG  = (  0, 120,   0)
_YELLOW    = (255, 230,   0)
_WHITE     = (255, 255, 255)
_GRAY      = (200, 200, 200)

# สีกรอบใบหน้า BGR (สำหรับ cv2.rectangle ซึ่งเร็วกว่า PIL)
_BOX_MATCH   = (0,   0, 255)   # แดง = พบในหมายจับ
_BOX_UNKNOWN = (0, 200,   0)   # เขียว = ไม่พบในหมายจับ


class FaceDetector:
    """
    ตรวจจับใบหน้าจากกล้องและเปรียบเทียบกับฐานข้อมูลหมายจับ

    Args:
        wanted_db           : ฐานข้อมูลหมายจับ (WantedDatabase)
        match_threshold     : ค่าขั้นต่ำความคล้ายคลึง 0.0–1.0 (default 0.80 = 80%)
        on_match            : callback(person, similarity, frame, face_location, evidence_file)
        evidence_path       : โฟลเดอร์บันทึกภาพหลักฐาน
        process_every_n_frames : ประมวลผลทุก N เฟรม (ลด CPU load)
        alert_cooldown_sec  : รอกี่วินาทีก่อนแจ้งเตือนซ้ำสำหรับบุคคลเดิม
    """

    def __init__(
        self,
        wanted_db: WantedDatabase,
        match_threshold: float = 0.80,
        on_match: Optional[Callable] = None,
        evidence_path: str = "evidence",
        process_every_n_frames: int = 3,
        alert_cooldown_sec: int = 60,
    ):
        self.wanted_db = wanted_db
        self.match_threshold = match_threshold
        self.on_match = on_match
        self.evidence_path = Path(evidence_path)
        self.evidence_path.mkdir(parents=True, exist_ok=True)
        self.process_every_n_frames = process_every_n_frames
        self.alert_cooldown_sec = alert_cooldown_sec

        # cooldown ต่อบุคคล: {person_id: timestamp ที่แจ้งเตือนล่าสุด}
        self._last_alert: dict[str, float] = {}

    # -----------------------------------------------------------------------
    # Public methods
    # -----------------------------------------------------------------------

    def run(self, source=0, show_window: bool = True) -> None:
        """
        เริ่มตรวจจับใบหน้า Real-time จาก Webcam หรือไฟล์วิดีโอ

        Args:
            source      : 0 = webcam, หรือ path ของไฟล์วิดีโอ / IP Camera URL
            show_window : แสดงหน้าต่างแสดงผลหรือไม่
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"ไม่สามารถเปิด source: {source}")

        logger.info("เริ่มตรวจจับใบหน้า (กด 'q' เพื่อออก) | source=%s", source)

        frame_count = 0
        fps_counter = _FPSCounter()

        # cache ผลการจดจำจาก frame ก่อนหน้า (ให้ display ลื่นขึ้นเมื่อ skip frame)
        cached_locations: list = []
        cached_results: list[tuple[Optional[WantedPerson], float]] = []

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.info("อ่านเฟรมไม่ได้ — หยุดการทำงาน")
                    break

                frame_count += 1
                fps_counter.tick()

                # ประมวลผลทุก N เฟรมเพื่อลด CPU load
                if frame_count % self.process_every_n_frames == 0:
                    cached_locations, cached_results = self._process_frame(frame)

                # วาดกรอบ + ข้อความรองรับภาษาไทยบนเฟรม
                annotated = self._annotate_frame(
                    frame.copy(), cached_locations, cached_results, fps_counter.fps
                )

                if show_window:
                    cv2.imshow("Face Detection — Wanted Matching", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("ผู้ใช้กด 'q' — หยุดระบบ")
                        break

        finally:
            cap.release()
            if show_window:
                cv2.destroyAllWindows()

    def process_image(self, image_path: str) -> list[tuple[Optional[WantedPerson], float]]:
        """
        ตรวจจับและเปรียบเทียบใบหน้าจากไฟล์รูปภาพ (สำหรับทดสอบ)

        Returns:
            list ของ (WantedPerson | None, similarity_score)
        """
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"โหลดรูปภาพไม่ได้: {image_path}")

        locations, results = self._process_frame(frame)
        annotated = self._annotate_frame(frame.copy(), locations, results, fps=None)

        output_path = self.evidence_path / f"test_{Path(image_path).stem}.jpg"
        cv2.imwrite(str(output_path), annotated)
        logger.info("บันทึกภาพผลลัพธ์: %s", output_path)
        return results

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _process_frame(
        self, frame: np.ndarray
    ) -> tuple[list, list[tuple[Optional[WantedPerson], float]]]:
        """
        ขั้นตอน Deep Learning Pipeline ต่อ 1 เฟรม:
          1. Resize ลง 1/4 เพื่อเพิ่มความเร็ว
          2. ตรวจจับตำแหน่งใบหน้าด้วย HOG (face_locations)
          3. แปลงใบหน้าเป็น 128-dim encoding vector (face_encodings)
          4. เปรียบเทียบ encoding กับฐานข้อมูลหมายจับ
        """
        # --- Step 1: Resize ---
        small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        # --- Step 2: Detect face locations using HOG ---
        locations_small = face_recognition.face_locations(rgb_small, model="hog")

        # --- Step 3: Compute 128-dim face encodings (dlib ResNet) ---
        encodings = face_recognition.face_encodings(rgb_small, locations_small)

        # ขยายตำแหน่งกลับเป็นขนาดเต็มรูป (คูณ 4)
        locations_full = [
            (top * 4, right * 4, bottom * 4, left * 4)
            for top, right, bottom, left in locations_small
        ]

        # --- Step 4: Compare each encoding with wanted database ---
        results: list[tuple[Optional[WantedPerson], float]] = []
        for enc, loc in zip(encodings, locations_full):
            person, similarity = self.wanted_db.find_match(enc, self.match_threshold)
            results.append((person, similarity))

            if person is not None:
                self._handle_match(person, similarity, frame, loc)

        return locations_full, results

    def _handle_match(
        self,
        person: WantedPerson,
        similarity: float,
        frame: np.ndarray,
        face_location: tuple,
    ) -> None:
        """จัดการเมื่อพบใบหน้าตรงกับหมายจับ (บันทึกหลักฐาน + ส่ง Telegram)"""
        now = time.time()
        remaining_cooldown = self.alert_cooldown_sec - (now - self._last_alert.get(person.id, 0))

        if remaining_cooldown > 0:
            logger.debug(
                "cooldown: ข้ามการแจ้งเตือนซ้ำของ %s (เหลือ %.0fs)",
                person.name, remaining_cooldown,
            )
            return

        self._last_alert[person.id] = now

        evidence_file = self._save_evidence(frame, face_location, person, similarity)
        logger.warning(
            "!!! พบบุคคลตามหมายจับ: %s | ความคล้าย: %.1f%% | หลักฐาน: %s",
            person.name, similarity * 100, evidence_file,
        )

        if self.on_match:
            try:
                self.on_match(person, similarity, frame, face_location, evidence_file)
            except Exception as e:
                logger.error("on_match callback ล้มเหลว: %s", e)

    def _save_evidence(
        self,
        frame: np.ndarray,
        face_location: tuple,
        person: WantedPerson,
        similarity: float,
    ) -> str:
        """บันทึกภาพหลักฐานพร้อม bounding box และ timestamp"""
        top, right, bottom, left = face_location
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = self.evidence_path / f"evidence_{person.id}_{timestamp}.jpg"

        evidence_frame = frame.copy()
        cv2.rectangle(evidence_frame, (left, top), (right, bottom), _BOX_MATCH, 3)

        # ใช้ PIL วาดป้ายชื่อภาษาไทยบนภาพหลักฐาน
        label = f"{person.name}  {similarity * 100:.1f}%"
        evidence_frame = _draw_label(evidence_frame, label, (left, top - 28), _FONT_NORMAL)

        cv2.imwrite(str(filepath), evidence_frame)
        logger.info("บันทึกหลักฐาน: %s", filepath)
        return str(filepath)

    def _annotate_frame(
        self,
        frame: np.ndarray,
        locations: list,
        results: list[tuple[Optional[WantedPerson], float]],
        fps: Optional[float],
    ) -> np.ndarray:
        """
        วาดกรอบใบหน้าและข้อความบนเฟรม
        - กรอบ: ใช้ cv2.rectangle (เร็ว)
        - ข้อความ: แปลงเป็น PIL ครั้งเดียวต่อเฟรมเพื่อรองรับภาษาไทย
        """
        # วาดกรอบด้วย OpenCV (ก่อน PIL conversion)
        for (top, right, bottom, left), (person, _) in zip(locations, results):
            color = _BOX_MATCH if person else _BOX_UNKNOWN
            thickness = 3 if person else 2
            cv2.rectangle(frame, (left, top), (right, bottom), color, thickness)

        # แปลงทั้งเฟรมเป็น PIL ครั้งเดียว จากนั้นวาดข้อความทั้งหมด
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        # ป้ายชื่อแต่ละใบหน้า
        for (top, right, bottom, left), (person, similarity) in zip(locations, results):
            if person is not None:
                label       = f"\u26a0 {person.name}  {similarity * 100:.1f}%"
                text_color  = _RED_RGB
                bg_color    = _RED_BG
            else:
                label       = "Unknown"
                text_color  = _GREEN_RGB
                bg_color    = _GREEN_BG

            _pil_text_with_bg(draw, label, (left, bottom + 2), _FONT_NORMAL, text_color, bg_color)

        # Status bar บนซ้าย
        db_info = f"DB: {self.wanted_db.count()} คน  |  Threshold: {self.match_threshold * 100:.0f}%"
        _pil_text_with_bg(draw, db_info, (8, 8), _FONT_NORMAL, _YELLOW)

        # FPS counter
        if fps is not None:
            _pil_text_with_bg(draw, f"FPS: {fps:.1f}", (8, 34), _FONT_SMALL, _GRAY)

        # Timestamp
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _pil_text_with_bg(draw, ts, (8, 54), _FONT_SMALL, _GRAY)

        # แปลงกลับเป็น OpenCV BGR
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _pil_text_with_bg(
    draw: ImageDraw.ImageDraw,
    text: str,
    pos: tuple[int, int],
    font: ImageFont.FreeTypeFont,
    text_color: tuple[int, int, int],
    bg_color: Optional[tuple[int, int, int]] = None,
    padding: int = 3,
) -> None:
    """วาดข้อความพร้อม background สี่เหลี่ยมบน PIL ImageDraw"""
    x, y = pos
    if bg_color:
        bbox = draw.textbbox((x, y), text, font=font)
        draw.rectangle(
            [bbox[0] - padding, bbox[1] - padding,
             bbox[2] + padding, bbox[3] + padding],
            fill=bg_color,
        )
    draw.text((x, y), text, font=font, fill=text_color)


def _draw_label(
    frame: np.ndarray,
    text: str,
    pos: tuple[int, int],
    font: ImageFont.FreeTypeFont,
) -> np.ndarray:
    """วาดป้ายชื่อบน OpenCV frame ผ่าน PIL (สำหรับภาพนิ่ง / evidence)"""
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    _pil_text_with_bg(draw, text, pos, font, _RED_RGB, _RED_BG)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


class _FPSCounter:
    """คำนวณ FPS แบบ rolling window 30 เฟรม"""

    def __init__(self, window: int = 30):
        self._window = window
        self._times: list[float] = []

    def tick(self) -> None:
        self._times.append(time.time())
        if len(self._times) > self._window:
            self._times.pop(0)

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0

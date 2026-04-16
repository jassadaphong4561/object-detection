"""
face_detector.py
----------------
ตรวจจับใบหน้าจากกล้อง/วิดีโอ แล้วเปรียบเทียบกับฐานข้อมูลหมายจับ
ใช้ face_recognition library (dlib) สำหรับการตรวจจับและเข้ารหัสใบหน้า
"""

import cv2
import time
import logging
import numpy as np
import face_recognition
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from wanted_db_manager import WantedDatabase, WantedPerson

logger = logging.getLogger(__name__)


class FaceDetector:
    """
    ตรวจจับใบหน้าจากกล้องและเปรียบเทียบกับฐานข้อมูลหมายจับ

    Args:
        wanted_db: ฐานข้อมูลหมายจับ
        match_threshold: ค่าขั้นต่ำของความคล้ายคลึง (default=0.80 = 80%)
        on_match: callback function ที่จะถูกเรียกเมื่อพบใบหน้าตรงกัน
                  signature: on_match(person, similarity, frame, face_location)
        evidence_path: โฟลเดอร์สำหรับบันทึกภาพหลักฐาน
        process_every_n_frames: ประมวลผลทุก N เฟรม (ลด CPU load)
        alert_cooldown_sec: ระยะเวลารอก่อนส่งการแจ้งเตือนซ้ำสำหรับบุคคลเดิม (วินาที)
    """

    # สีกรอบใบหน้า (BGR)
    COLOR_MATCH = (0, 0, 255)      # แดง = พบในหมายจับ
    COLOR_UNKNOWN = (0, 255, 0)    # เขียว = ไม่พบในหมายจับ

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

        # ติดตาม cooldown ต่อบุคคล: {person_id: last_alert_timestamp}
        self._last_alert: dict[str, float] = {}

    def run(self, source=0, show_window: bool = True):
        """
        เริ่มการตรวจจับใบหน้าจาก camera หรือไฟล์วิดีโอ

        Args:
            source: 0 = webcam, หรือ path ของไฟล์วิดีโอ
            show_window: แสดงหน้าต่างแสดงผลหรือไม่
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"ไม่สามารถเปิด camera/วิดีโอ: {source}")

        logger.info("เริ่มตรวจจับใบหน้า... (กด 'q' เพื่อออก)")
        frame_count = 0

        # cache ผลการจดจำจาก frame ก่อนหน้า (เพื่อแสดงผลลื่นขึ้น)
        cached_locations: list = []
        cached_results: list[tuple[Optional[WantedPerson], float]] = []

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.info("อ่านเฟรมไม่ได้ — หยุดการทำงาน")
                    break

                frame_count += 1

                # ประมวลผลทุก N เฟรมเพื่อลด CPU
                if frame_count % self.process_every_n_frames == 0:
                    cached_locations, cached_results = self._process_frame(frame)

                # วาดกรอบและข้อความบนเฟรม
                annotated = self._annotate_frame(frame.copy(), cached_locations, cached_results)

                if show_window:
                    cv2.imshow("Face Detection - Wanted Matching", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("ผู้ใช้กด 'q' หยุดการทำงาน")
                        break

        finally:
            cap.release()
            if show_window:
                cv2.destroyAllWindows()

    def process_image(self, image_path: str) -> list[tuple[Optional[WantedPerson], float]]:
        """
        ตรวจจับและเปรียบเทียบใบหน้าจากไฟล์รูปภาพ (สำหรับทดสอบ)
        Returns: list ของ (WantedPerson | None, similarity_score)
        """
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"โหลดรูปภาพไม่ได้: {image_path}")

        locations, results = self._process_frame(frame)
        annotated = self._annotate_frame(frame.copy(), locations, results)

        output_path = self.evidence_path / f"test_{Path(image_path).stem}.jpg"
        cv2.imwrite(str(output_path), annotated)
        logger.info("บันทึกภาพผลลัพธ์: %s", output_path)
        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _process_frame(
        self, frame: np.ndarray
    ) -> tuple[list, list[tuple[Optional[WantedPerson], float]]]:
        """
        ตรวจจับใบหน้าในเฟรมและเปรียบเทียบกับฐานข้อมูล
        Returns: (face_locations, [(person|None, similarity), ...])
        """
        # ลดขนาดรูปเพื่อเพิ่มความเร็ว (ประมวลผลที่ 1/4)
        small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        # ตรวจจับตำแหน่งและเข้ารหัสใบหน้า
        locations_small = face_recognition.face_locations(rgb_small, model="hog")
        encodings = face_recognition.face_encodings(rgb_small, locations_small)

        # ขยายตำแหน่งกลับเป็นขนาดเต็ม
        locations_full = [
            (top * 4, right * 4, bottom * 4, left * 4)
            for (top, right, bottom, left) in locations_small
        ]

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
    ):
        """จัดการเมื่อพบใบหน้าตรงกับหมายจับ"""
        now = time.time()
        last = self._last_alert.get(person.id, 0)

        if now - last < self.alert_cooldown_sec:
            logger.debug(
                "cooldown: ยังไม่ส่งแจ้งเตือนซ้ำสำหรับ %s (เหลือ %.0fs)",
                person.name,
                self.alert_cooldown_sec - (now - last),
            )
            return

        self._last_alert[person.id] = now

        # บันทึกภาพหลักฐาน
        evidence_file = self._save_evidence(frame, face_location, person, similarity)
        logger.warning(
            "!!! พบบุคคลตามหมายจับ: %s (%.1f%%) — หลักฐาน: %s",
            person.name,
            similarity * 100,
            evidence_file,
        )

        # เรียก callback (ส่ง Telegram)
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
        """บันทึกภาพหลักฐานพร้อม timestamp"""
        top, right, bottom, left = face_location
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"evidence_{person.id}_{timestamp}.jpg"
        filepath = self.evidence_path / filename

        # ครอปใบหน้าพร้อม padding
        pad = 30
        h, w = frame.shape[:2]
        face_crop = frame[
            max(0, top - pad): min(h, bottom + pad),
            max(0, left - pad): min(w, right + pad),
        ]

        # วาดข้อความบนภาพหลักฐาน
        evidence_frame = frame.copy()
        cv2.rectangle(evidence_frame, (left, top), (right, bottom), self.COLOR_MATCH, 2)
        label = f"{person.name} ({similarity * 100:.1f}%)"
        cv2.putText(
            evidence_frame, label,
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLOR_MATCH, 2,
        )

        cv2.imwrite(str(filepath), evidence_frame)
        logger.info("บันทึกหลักฐาน: %s", filepath)
        return str(filepath)

    def _annotate_frame(
        self,
        frame: np.ndarray,
        locations: list,
        results: list[tuple[Optional[WantedPerson], float]],
    ) -> np.ndarray:
        """วาดกรอบและป้ายชื่อบนเฟรม"""
        for (top, right, bottom, left), (person, similarity) in zip(locations, results):
            if person is not None:
                color = self.COLOR_MATCH
                label = f"!!! {person.name} ({similarity * 100:.1f}%)"
            else:
                color = self.COLOR_UNKNOWN
                label = f"Unknown"

            # กรอบใบหน้า
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

            # พื้นหลังข้อความ
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(frame, (left, bottom), (left + text_w + 4, bottom + text_h + 8), color, -1)
            cv2.putText(
                frame, label,
                (left + 2, bottom + text_h + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
            )

        # แสดงข้อมูลสถานะด้านบน
        info = f"DB: {self.wanted_db.count()} คน | Threshold: {self.match_threshold * 100:.0f}%"
        cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, ts, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        return frame

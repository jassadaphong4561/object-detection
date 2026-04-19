"""
wanted_db_manager.py
--------------------
จัดการฐานข้อมูลหมายจับ:
  - โหลดรูปภาพและเข้ารหัสใบหน้า (128-dim vector ด้วย dlib ResNet)
  - ค้นหาบุคคลที่ตรงกับ face encoding ที่รับเข้ามา

โครงสร้างโฟลเดอร์ที่ต้องการ:
  wanted_db/
  ├── persons.json        ← ข้อมูล metadata บุคคล
  └── images/
      ├── wanted_001.jpg
      └── ...
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import face_recognition
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class WantedPerson:
    """ข้อมูลบุคคลตามหมายจับ"""
    id: str
    name: str
    case_id: str
    description: str
    image_path: str
    face_encodings: list = field(default_factory=list)


class WantedDatabase:
    """
    จัดการฐานข้อมูลหมายจับ

    การทำงาน:
      1. load()  → อ่าน persons.json และเข้ารหัสใบหน้าแต่ละรูป
      2. find_match() → รับ face_encoding ของบุคคลที่ไม่รู้จัก
                        และหา WantedPerson ที่คล้ายที่สุด
    """

    def __init__(self, db_path: str = "wanted_db"):
        self.db_path = Path(db_path)
        self.images_path = self.db_path / "images"
        self.metadata_file = self.db_path / "persons.json"
        self.wanted_persons: list[WantedPerson] = []
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.images_path.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def load(self) -> int:
        """
        โหลดข้อมูลและเข้ารหัสใบหน้าทั้งหมดจาก persons.json

        Returns:
            จำนวนบุคคลที่โหลดสำเร็จ
        """
        self.wanted_persons.clear()

        if not self.metadata_file.exists():
            logger.warning(
                "ไม่พบไฟล์ %s — กรุณาสร้างไฟล์และใส่ข้อมูล",
                self.metadata_file,
            )
            return 0

        with open(self.metadata_file, "r", encoding="utf-8") as f:
            records: list[dict] = json.load(f)

        loaded = 0
        for rec in records:
            image_path = self.images_path / rec["image_file"]

            if not image_path.exists():
                logger.warning("ไม่พบรูปภาพ: %s — ข้ามรายการนี้", image_path)
                continue

            encodings = self._encode_face(str(image_path))
            if not encodings:
                logger.warning("ตรวจจับใบหน้าไม่ได้ในรูป: %s — ข้ามรายการนี้", image_path)
                continue

            person = WantedPerson(
                id=rec["id"],
                name=rec["name"],
                case_id=rec.get("case_id", "N/A"),
                description=rec.get("description", ""),
                image_path=str(image_path),
                face_encodings=encodings,
            )
            self.wanted_persons.append(person)
            loaded += 1
            logger.info(
                "โหลด: %-20s | %d encoding(s)",
                person.name, len(encodings),
            )

        logger.info("ฐานข้อมูลพร้อมใช้: %d/%d บุคคล", loaded, len(records))
        return loaded

    def find_match(
        self,
        unknown_encoding: np.ndarray,
        threshold: float = 0.80,
    ) -> tuple[Optional[WantedPerson], float]:
        """
        เปรียบเทียบ face encoding กับฐานข้อมูลหมายจับ

        หลักการ:
          face_recognition.face_distance() คืนค่า Euclidean distance ใน 128-dim space
            • distance = 0.0  → เหมือนกันสมบูรณ์ (similarity = 100%)
            • distance = 0.4  → คล้ายกันมาก    (similarity ≈ 60%)
            • distance ≥ 0.6  → มักเป็นคนละคน  (similarity ≤ 40%)

          สูตรแปลง: similarity = clamp(1.0 - distance, 0.0, 1.0)

        Args:
            unknown_encoding : face encoding 128 มิติของใบหน้าที่ต้องการตรวจสอบ
            threshold        : ค่าขั้นต่ำ similarity ที่ถือว่า "ตรงกัน" (default 0.80)

        Returns:
            (WantedPerson, similarity) ถ้าพบ, (None, best_similarity) ถ้าไม่พบ
        """
        best_person: Optional[WantedPerson] = None
        best_similarity: float = 0.0

        for person in self.wanted_persons:
            for known_enc in person.face_encodings:
                # face_distance: ยิ่งน้อยยิ่งคล้าย
                distance = face_recognition.face_distance([known_enc], unknown_encoding)[0]
                # แปลงเป็น similarity percentage (0.0–1.0)
                similarity = float(np.clip(1.0 - distance, 0.0, 1.0))

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_person = person

        if best_similarity >= threshold:
            logger.info(
                "พบความตรงกัน: %s  similarity=%.1f%%",
                best_person.name, best_similarity * 100,
            )
            return best_person, best_similarity

        return None, best_similarity

    def count(self) -> int:
        """จำนวนบุคคลในฐานข้อมูล"""
        return len(self.wanted_persons)

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _encode_face(self, image_path: str) -> list:
        """
        โหลดรูปภาพและสร้าง 128-dim face encoding ด้วย dlib ResNet model

        หนึ่งรูปอาจมีหลายใบหน้า → คืนค่าเป็น list ของ encodings
        """
        try:
            image = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)
            if not encodings:
                logger.warning("ไม่พบใบหน้าในรูป %s", image_path)
            return encodings
        except Exception as e:
            logger.error("เข้ารหัสใบหน้าล้มเหลว [%s]: %s", image_path, e)
            return []

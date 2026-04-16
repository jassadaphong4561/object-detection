"""
wanted_db_manager.py
--------------------
จัดการฐานข้อมูลหมายจับ: โหลดรูปภาพ, เข้ารหัสใบหน้า, และค้นหาบุคคลที่ตรงกัน
"""

import os
import json
import logging
import face_recognition
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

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

    โครงสร้างโฟลเดอร์:
    wanted_db/
    ├── persons.json          ← ข้อมูลบุคคลตามหมายจับ
    └── images/
        ├── person_001.jpg
        ├── person_002.jpg
        └── ...
    """

    def __init__(self, db_path: str = "wanted_db"):
        self.db_path = Path(db_path)
        self.images_path = self.db_path / "images"
        self.metadata_file = self.db_path / "persons.json"
        self.wanted_persons: list[WantedPerson] = []
        self._ensure_dirs()

    def _ensure_dirs(self):
        """สร้างโฟลเดอร์หากยังไม่มี"""
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.images_path.mkdir(parents=True, exist_ok=True)

    def load(self) -> int:
        """
        โหลดข้อมูลและเข้ารหัสใบหน้าทั้งหมดจากฐานข้อมูล
        Returns: จำนวนบุคคลที่โหลดสำเร็จ
        """
        self.wanted_persons.clear()

        if not self.metadata_file.exists():
            logger.warning("ไม่พบไฟล์ persons.json — ฐานข้อมูลว่างเปล่า")
            return 0

        with open(self.metadata_file, "r", encoding="utf-8") as f:
            records = json.load(f)

        loaded = 0
        for rec in records:
            image_path = self.images_path / rec["image_file"]
            if not image_path.exists():
                logger.warning("ไม่พบรูปภาพ: %s — ข้ามรายการนี้", image_path)
                continue

            encodings = self._encode_face(str(image_path))
            if not encodings:
                logger.warning("ตรวจจับใบหน้าไม่ได้ในรูป: %s", image_path)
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
            logger.info("โหลดบุคคล: %s (เข้ารหัสแล้ว %d รูปภาพ)", person.name, len(encodings))

        logger.info("โหลดฐานข้อมูลสำเร็จ: %d/%d บุคคล", loaded, len(records))
        return loaded

    def _encode_face(self, image_path: str) -> list:
        """เข้ารหัสใบหน้าในรูปภาพ (อาจมีได้หลายใบหน้า)"""
        try:
            image = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)
            return encodings
        except Exception as e:
            logger.error("เข้ารหัสใบหน้าล้มเหลว [%s]: %s", image_path, e)
            return []

    def find_match(
        self,
        unknown_encoding: np.ndarray,
        threshold: float = 0.80,
    ) -> tuple[Optional[WantedPerson], float]:
        """
        เปรียบเทียบใบหน้าที่ตรวจจับกับฐานข้อมูลหมายจับ

        Args:
            unknown_encoding: face_encoding ของใบหน้าที่ต้องการตรวจสอบ
            threshold: ค่าขั้นต่ำของความคล้ายคลึง (0.0–1.0), default 0.80 = 80%

        Returns:
            (WantedPerson, similarity_score) หากพบ, (None, 0.0) หากไม่พบ
        """
        best_match: Optional[WantedPerson] = None
        best_similarity: float = 0.0

        for person in self.wanted_persons:
            for known_enc in person.face_encodings:
                # face_distance: ยิ่งต่ำ = ยิ่งคล้าย (0.0 = เหมือนกันทุกอย่าง)
                distance = face_recognition.face_distance([known_enc], unknown_encoding)[0]
                # แปลง distance → similarity (0.0–1.0)
                similarity = max(0.0, 1.0 - distance)

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = person

        if best_similarity >= threshold:
            logger.info(
                "พบความตรงกัน: %s (similarity=%.2f%%)",
                best_match.name,
                best_similarity * 100,
            )
            return best_match, best_similarity

        return None, best_similarity

    def count(self) -> int:
        return len(self.wanted_persons)

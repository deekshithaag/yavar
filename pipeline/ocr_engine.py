"""
Multi-Engine OCR Module
Runs multiple OCR engines on detected regions for cross-validation.
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    engine: str
    text: str
    char_confidences: List[float]
    overall_confidence: float
    bbox: Optional[Tuple[int, int, int, int]] = None


@dataclass
class MultiOCRResult:
    primary: OCRResult
    secondary: List[OCRResult]
    all_texts: List[str]
    best_text: str
    best_confidence: float


class OCREngine:
    def __init__(self, config: dict):
        self.primary_engine = config.get("primary", "paddleocr")
        self.secondary_engines = config.get("secondary", ["easyocr"])
        self.languages = config.get("languages", ["en"])
        self.engine_config = config

        self._paddle = None
        self._easyocr = None

    def _get_paddle(self):
        if self._paddle is None:
            from paddleocr import PaddleOCR

            paddle_cfg = self.engine_config.get("paddleocr", {})

            self._paddle = PaddleOCR(
                lang=paddle_cfg.get("lang", "en"),
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        return self._paddle

    def _get_easyocr(self):
        if self._easyocr is None:
            import easyocr
            self._easyocr = easyocr.Reader(self.languages, gpu=False)
        return self._easyocr

    # -------------------------
    # REGION OCR (MULTI ENGINE)
    # -------------------------
    def recognize_region(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        run_secondary: bool = True
    ) -> MultiOCRResult:

        x1, y1, x2, y2 = bbox
        region = image[y1:y2, x1:x2]

        if region.size == 0:
            empty = OCRResult("none", "", [], 0.0)
            return MultiOCRResult(empty, [], [""], "", 0.0)

        primary_result = self._run_engine(region, self.primary_engine)

        secondary_results = []
        if run_secondary:
            for engine_name in self.secondary_engines:
                try:
                    secondary_results.append(self._run_engine(region, engine_name))
                except Exception as e:
                    logger.warning(f"{engine_name} failed: {e}")

        all_results = [primary_result] + secondary_results
        best = max(all_results, key=lambda r: r.overall_confidence)

        return MultiOCRResult(
            primary=primary_result,
            secondary=secondary_results,
            all_texts=[r.text for r in all_results],
            best_text=best.text,
            best_confidence=best.overall_confidence,
        )

    def _run_engine(self, region: np.ndarray, engine_name: str) -> OCRResult:
        if engine_name == "paddleocr":
            return self._run_paddle(region)
        elif engine_name == "easyocr":
            return self._run_easyocr(region)
        else:
            raise ValueError(f"Unknown OCR engine: {engine_name}")

    # -------------------------
    # PADDLE OCR (FIXED)
    # -------------------------
    def _run_paddle(self, region: np.ndarray) -> OCRResult:
        try:
            paddle = self._get_paddle()

            if len(region.shape) == 2:
                region = cv2.cvtColor(region, cv2.COLOR_GRAY2RGB)

            # ❗ FIX: use .ocr NOT .predict
            result = paddle.ocr(region, cls=True)

            texts, confidences = [], []

            if result and result[0]:
                for line in result[0]:
                    text = line[1][0]
                    score = line[1][1]

                    if text.strip():
                        texts.append(text)
                        confidences.append(float(score))

            if not texts:
                return OCRResult("paddleocr", "", [], 0.0)

            return OCRResult(
                engine="paddleocr",
                text=" ".join(texts),
                char_confidences=[],
                overall_confidence=float(np.mean(confidences)),
            )

        except Exception as e:
            logger.error(f"PaddleOCR failed: {e}")
            return OCRResult("paddleocr", "", [], 0.0)

    # -------------------------
    # EASY OCR
    # -------------------------
    def _run_easyocr(self, region: np.ndarray) -> OCRResult:
        try:
            reader = self._get_easyocr()
            results = reader.readtext(region, detail=1, paragraph=False)

            if not results:
                return OCRResult("easyocr", "", [], 0.0)

            texts, confs = [], []

            for _, text, conf in results:
                texts.append(text)
                confs.append(conf)

            return OCRResult(
                engine="easyocr",
                text=" ".join(texts),
                char_confidences=[],
                overall_confidence=float(np.mean(confs)),
            )

        except Exception as e:
            logger.error(f"EasyOCR failed: {e}")
            return OCRResult("easyocr", "", [], 0.0)

    # -------------------------
    # FULL PAGE OCR (FIXED)
    # -------------------------
    def detect_and_recognize_page(self, image: np.ndarray) -> list:
        paddle = self._get_paddle()

        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        # ❗ FIX: use .ocr NOT .predict
        result = paddle.ocr(image, cls=True)

        detections = []

        if result and result[0]:
            for line in result[0]:
                poly = np.array(line[0])
                text = line[1][0]
                score = line[1][1]

                x1 = int(poly[:, 0].min())
                y1 = int(poly[:, 1].min())
                x2 = int(poly[:, 0].max())
                y2 = int(poly[:, 1].max())

                detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "polygon": poly.tolist(),
                    "text": text,
                    "confidence": float(score),
                })

        detections.sort(key=lambda d: (d["bbox"][1] // 30, d["bbox"][0]))
        return detections

    # -------------------------
    # REGION (secondary only)
    # -------------------------
    def recognize_region_secondary(self, image: np.ndarray, bbox: tuple) -> OCRResult:
        x1, y1, x2, y2 = bbox
        region = image[y1:y2, x1:x2]

        if region.size == 0:
            return OCRResult("easyocr", "", [], 0.0)

        return self._run_easyocr(region)

    # -------------------------
    # FULL PAGE SINGLE ENGINE
    # -------------------------
    def recognize_full_page(self, image: np.ndarray, engine: str = None) -> List[OCRResult]:
        engine = engine or self.primary_engine
        return [self._run_engine(image, engine)]
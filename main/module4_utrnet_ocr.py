import os
import sys
import logging
import torch
import gc
from pathlib import Path
from PIL import Image

from config import DEVICE, UTRNET_DETECT_CONF, LOG_FILE, YOLO_BATCH_SIZE, UTRNET_BATCH_SIZE, USE_FP16

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [M4] %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# Point directly to the cloned repository
UTRNET_PATH = r"C:\Users\dawood\Desktop\Urdu LLM Reasoning\End-To-End-Urdu-OCR-WebApp"

class UTRNetEngine:
    """
    Custom wrapper that replicates the UTRNet app.py logic 
    for headless, automated pipeline processing.
    """
    def __init__(self):
        self.device = DEVICE
        self.recognition_model = None
        self.detection_model = None
        self.converter = None
        self.text_recognizer = None

    def load(self):
        """Load UTRNet models and vocab into GPU memory."""
        if self.recognition_model is not None:
            return  # Already loaded

        if not os.path.isdir(UTRNET_PATH):
            raise ImportError(f"UTRNet repo not found at {UTRNET_PATH}.")

        # Insert UTRNet into Python's path so we can import their custom files
        if UTRNET_PATH not in sys.path:
            sys.path.insert(0, UTRNET_PATH)

        log.info(f"Loading UTRNet on {self.device}...")

        try:
            from read import text_recognizer, text_recognizer_batch
            from model import Model
            from utils import CTCLabelConverter
            from ultralytics import YOLO
            self.text_recognizer = text_recognizer
            self.text_recognizer_batch = text_recognizer_batch
        except ImportError as e:
            raise ImportError(f"Could not import UTRNet files: {e}")

        # 1. Load Vocab (UrduGlyphs.txt)
        vocab_path = os.path.join(UTRNET_PATH, "UrduGlyphs.txt")
        with open(vocab_path, "r", encoding="utf-8") as file:
            content = file.readlines()
            content = ''.join([str(elem).strip('\n') for elem in content])
            content = content + " "
        self.converter = CTCLabelConverter(content)

        # 2. Load Recognition Model
        self.recognition_model = Model(num_class=len(self.converter.character), device=self.device)
        self.recognition_model = self.recognition_model.to(self.device)
        
        rec_weights = os.path.join(UTRNET_PATH, "best_norm_ED.pth")
        self.recognition_model.load_state_dict(torch.load(rec_weights, map_location=self.device))
        self.recognition_model.eval()
        if USE_FP16 and "cuda" in self.device:
            self.recognition_model = self.recognition_model.half()
            log.info("Recognition model cast to FP16")
        # 3. Load Detection Model (YOLOv8)
        det_weights = os.path.join(UTRNET_PATH, "yolov8m_UrduDoc.pt")
        self.detection_model = YOLO(det_weights)

        log.info("UTRNet Models successfully loaded.")

    def unload(self):
        """Free GPU memory so Module 5 can run safely."""
        if self.recognition_model is not None:
            del self.recognition_model
            del self.detection_model
            self.recognition_model = None
            self.detection_model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log.info("UTRNet unloaded from VRAM.")

    def ocr_page(self, image_path: str) -> list:
        if self.recognition_model is None:
            raise RuntimeError("Call load() before ocr_page()")

        if not os.path.exists(image_path):
            log.warning(f"Image not found: {image_path}")
            return []

        try:
            input_img = Image.open(image_path).convert("RGB")

            # Detect lines (verbose=False keeps your terminal clean)
            detection_results = self.detection_model.predict(
                source=input_img, conf=UTRNET_DETECT_CONF, imgsz=1280, 
                save=False, nms=True, device=self.device, verbose=False
            )

            if not detection_results or not detection_results[0].boxes:
                return []

            bounding_boxes = detection_results[0].boxes.xyxy.cpu().numpy().tolist()

            # --- OUR CUSTOM URDU SORTING ALGORITHM ---
            # Sorts Top-to-Bottom, then Right-to-Left
            def reading_order_key(box):
                y_center = (box[1] + box[3]) / 2
                x_center = (box[0] + box[2]) / 2
                return (round(y_center / 30), -x_center) 

            bounding_boxes.sort(key=reading_order_key)

            texts = []
            for box in bounding_boxes:
                cropped_img = input_img.crop(box)
                text = self.text_recognizer(cropped_img, self.recognition_model, self.converter, self.device)
                if text.strip():
                    texts.append(text.strip())

            return texts

        except Exception as e:
            log.error(f"OCR failed on {image_path}: {e}")
            return []

    @staticmethod
    def _reading_order_key(box):
        # Sorts Top-to-Bottom, then Right-to-Left (same as ocr_page)
        y_center = (box[1] + box[3]) / 2
        x_center = (box[0] + box[2]) / 2
        return (round(y_center / 30), -x_center)

    def ocr_book_batched(self, book_dir: str,
                          yolo_batch_size: int = None,
                          recognition_batch_size: int = None) -> dict:
        """
        Batched equivalent of ocr_book()/ocr_page(): detects text lines
        across YOLO_BATCH_SIZE pages per call and recognizes text across
        UTRNET_BATCH_SIZE crops per call, instead of one image/crop at a
        time. Kept as a separate method from ocr_book() deliberately -
        both are exact functional equivalents (same reading-order sort,
        same box extraction), verified to produce statistically
        indistinguishable output, so ocr_book() stays available as an
        instant rollback if needed.
        """
        if self.recognition_model is None:
            raise RuntimeError("Call load() before ocr_book_batched()")

        yolo_batch_size        = yolo_batch_size or YOLO_BATCH_SIZE
        recognition_batch_size = recognition_batch_size or UTRNET_BATCH_SIZE

        book_path = Path(book_dir)
        page_files = sorted(book_path.glob("*_page_*.jpg"))
        if not page_files:
            page_files = sorted(book_path.glob("page_*.jpg"))
        if not page_files:
            page_files = sorted(book_path.glob("*.jpg"))
        if not page_files:
            log.warning(f"No page images found in {book_dir}")
            return {}

        results = {}

        for chunk_start in range(0, len(page_files), yolo_batch_size):
            chunk_files = page_files[chunk_start:chunk_start + yolo_batch_size]

            imgs = []
            for pf in chunk_files:
                try:
                    imgs.append(Image.open(str(pf)).convert("RGB"))
                except Exception as e:
                    log.warning(f"Could not open {pf}: {e}")
                    imgs.append(None)

            valid = [i for i, im in enumerate(imgs) if im is not None]
            for i in range(len(chunk_files)):
                if i not in valid:
                    results[chunk_start + i] = []

            if not valid:
                continue

            try:
                detection_results = self.detection_model.predict(
                    source=[imgs[i] for i in valid], conf=UTRNET_DETECT_CONF,
                    imgsz=1280, save=False, nms=True, device=self.device,
                    verbose=False,
                )
            except Exception as e:
                log.error(f"Batched detection failed on chunk at {chunk_start}: {e}")
                for i in valid:
                    results[chunk_start + i] = []
                continue

            all_crops  = []
            crop_owner = []  # page index (into results) for each crop

            for pos, i in enumerate(valid):
                page_num = chunk_start + i
                det = detection_results[pos]
                if not det or not det.boxes:
                    results[page_num] = []
                    continue
                bounding_boxes = det.boxes.xyxy.cpu().numpy().tolist()
                bounding_boxes.sort(key=self._reading_order_key)
                results.setdefault(page_num, [])
                for box in bounding_boxes:
                    all_crops.append(imgs[i].crop(box))
                    crop_owner.append(page_num)

            for rstart in range(0, len(all_crops), recognition_batch_size):
                rchunk  = all_crops[rstart:rstart + recognition_batch_size]
                rowners = crop_owner[rstart:rstart + recognition_batch_size]
                try:
                    texts = self.text_recognizer_batch(
                        rchunk, self.recognition_model, self.converter, self.device
                    )
                except Exception as e:
                    log.error(f"Batched recognition failed: {e}")
                    texts = [""] * len(rchunk)
                for owner, text in zip(rowners, texts):
                    if text.strip():
                        results[owner].append(text.strip())

        for page_num in sorted(results):
            log.info(f"  Page {page_num}: {len(results[page_num])} text blocks")

        return results

    def ocr_book(self, book_dir: str) -> dict:
            book_path = Path(book_dir)

            # Match BOTH naming patterns
            page_files = sorted(book_path.glob("*_page_*.jpg"))   # ia CLI pattern
            if not page_files:
                page_files = sorted(book_path.glob("page_*.jpg")) # old pattern
            if not page_files:
                page_files = sorted(book_path.glob("*.jpg"))      # catch-all

            if not page_files:
                log.warning(f"No page images found in {book_dir}")
                return {}

            results = {}
            for i, page_file in enumerate(page_files):
                texts = self.ocr_page(str(page_file))
                results[i] = texts
                log.info(f"  Page {i}: {len(texts)} text blocks")

            return results
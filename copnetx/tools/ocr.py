from __future__ import annotations
from typing import Dict, List, Optional
from PIL import Image, ImageOps, ImageFilter
import pytesseract
from pytesseract import TesseractError

def extract_text(img: Image.Image, psm: int = 6, oem: int = 3, lang: str = "eng", grayscale: bool = True) -> Dict[str, object]:
    if grayscale:
        img = ImageOps.grayscale(img)
    cfg = f"--oem {int(oem)} --psm {int(psm)}"
    try:
        txt = pytesseract.image_to_string(img, lang=lang, config=cfg)
        conf = 0.0
        d = pytesseract.image_to_data(img, lang=lang, config=f"-c tessedit_create_tsv=1 {cfg}", output_type=pytesseract.Output.DICT)
        confs = []
        for c in d.get("conf", []):
            try:
                cval = float(c)
                if cval >= 0: confs.append(cval)
            except Exception:
                pass
        if confs:
            conf = sum(confs) / max(1, len(confs))
        return {"text": txt, "confidence": conf}
    except Exception:
        return {"text": "", "confidence": 0.0}

def image_to_data_safe(img: Image.Image, lang: str, configs: List[str]) -> Dict[str, list]:
    last_err: Optional[Exception] = None
    for cfg in configs:
        try:
            return pytesseract.image_to_data(img, lang=lang, config=f"-c tessedit_create_tsv=1 {cfg}", output_type=pytesseract.Output.DICT)
        except TesseractError as e:
            last_err = e
            continue
        except Exception as e:
            last_err = e
            continue
    return {"text": [], "conf": [], "left": [], "top": [], "width": [], "height": []}

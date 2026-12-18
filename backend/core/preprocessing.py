import io
from pathlib import PurePosixPath
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from backend.config import SETTINGS

class InvalidImage(ValueError):
    pass

def decode_image(data: bytes) -> np.ndarray:
    if len(data) > SETTINGS['max_file_mb'] * 1024**2:
        raise InvalidImage('Image exceeds file size limit')
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > SETTINGS['max_image_pixels']:
                raise InvalidImage('Image exceeds pixel limit')
            # Export coordinates refer to this EXIF-oriented image.
            rgb = np.array(ImageOps.exif_transpose(image).convert('RGB'))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImage(f'Invalid image: {exc}') from exc

def padded_box(box, padding, width, height):
    x1,y1,x2,y2 = map(float, box)
    dx,dy = (x2-x1)*padding/2, (y2-y1)*padding/2
    return np.array([max(0,x1-dx), max(0,y1-dy), min(width,x2+dx), min(height,y2+dy)], dtype=np.float32)

def validate_zip_member(info):
    path = PurePosixPath(info.filename.replace('\\', '/'))
    if path.is_absolute() or '..' in path.parts or ':' in info.filename or (info.external_attr >> 16) & 0o170000 == 0o120000:
        raise ValueError('Unsafe ZIP member path or symlink')
    if info.flag_bits & 1:
        raise ValueError('Encrypted ZIP not supported')
    if info.file_size > SETTINGS['max_file_mb'] * 1024**2:
        raise ValueError('ZIP member exceeds file limit')
    if info.file_size / max(1, info.compress_size) > SETTINGS['max_zip_ratio']:
        raise ValueError('ZIP compression ratio exceeds limit')

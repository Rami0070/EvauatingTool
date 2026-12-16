import io
import os
import re
import pymupdf as fitz
from PIL import Image, ImageEnhance, ImageOps
from typing import List, Dict, Any

MAX_RENDERED_SIDE = 3500
MAX_PAGES_TOTAL = 300
Image.MAX_IMAGE_PIXELS = 40_000_000  # 압축 폭탄(Decompression Bomb) 방지 상한

def _sanitize_pdf_filename(raw_name: Any) -> str:
    """파일명에서 경로 구분자·제어문자·줄바꿈을 제거하고 길이를 제한합니다."""
    base = os.path.basename(str(raw_name or "document.pdf"))
    cleaned = re.sub(r'[\x00-\x1f\x7f\[\]<>]', '_', base).strip()
    return (cleaned[:80] or "document.pdf")

def count_pdf_pages(pdf_files: List[Any]) -> List[Dict[str, Any]]:
    """
    업로드된 PDF 파일들의 파일명과 총 페이지 수를 빠르게 조회합니다. (이미지 변환 없이 메타데이터만 확인)
    """
    summary = []
    for uploaded_file in pdf_files:
        filename = _sanitize_pdf_filename(getattr(uploaded_file, "name", "document.pdf"))
        if hasattr(uploaded_file, "getvalue"):
            file_bytes = uploaded_file.getvalue()
        elif hasattr(uploaded_file, "read"):
            file_bytes = uploaded_file.read()
        else:
            file_bytes = uploaded_file

        page_count = 0
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        try:
            page_count = len(doc)
        finally:
            doc.close()
        summary.append({"filename": filename, "page_count": page_count})
    return summary

def enhance_header_image(img: Image.Image, upscale: float = 1.5) -> Image.Image:
    """
    시험지 상단 인적사항 영역(연필/볼펜 손글씨 이름, 번호)의 판독성을 높이기 위해
    적절히 확대하고 대비·선명도를 보정합니다.
    """
    if upscale and upscale > 1.0:
        new_w = max(1, int(img.width * upscale))
        new_h = max(1, int(img.height * upscale))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    img = ImageOps.autocontrast(img, cutoff=0.5)
    img = ImageEnhance.Contrast(img).enhance(1.15)
    img = ImageEnhance.Sharpness(img).enhance(1.25)
    return img

def is_likely_blank_image(img: Image.Image, ink_threshold: int = 235, min_ink_ratio: float = 0.0015) -> bool:
    """
    스캔본의 빈 뒷장 여부를 로컬 픽셀 밝기로 보수적으로 판별합니다.
    아주 적은 흔적이라도 있으면 False(빈 페이지 아님)를 반환하여 실제 답안 유실을 방지합니다.
    """
    gray = img.convert("L").resize((200, 280), Image.Resampling.BILINEAR)
    # 가장자리 스캔 그림자/여백 노이즈(상하좌우 8%) 제외하고 본문 영역 검사
    w, h = gray.size
    inner = gray.crop((int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92)))
    pixels = inner.getdata()
    total = len(pixels)
    if total == 0:
        return False
    dark_count = sum(1 for p in pixels if p < ink_threshold)
    return (dark_count / total) < min_ink_ratio

def convert_pdf_to_images(pdf_bytes: bytes, dpi: int = 200, max_pages: int = MAX_PAGES_TOTAL) -> List[Image.Image]:
    """
    PDF 바이트 데이터를 받아 각 페이지를 고해상도 PIL Image 리스트로 변환합니다.
    과도한 용지 크기나 페이지 수로 인한 메모리 고갈(OOM)을 방지하기 위해 최대 해상도·페이지 상한을 적용합니다.
    """
    safe_dpi = max(72, min(int(dpi), 300))
    images = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if len(doc) > max_pages:
            raise ValueError(f"PDF 페이지 수({len(doc)}쪽)가 안전 상한({max_pages}쪽)을 초과했습니다. 파일을 나누어 업로드해 주세요.")
        for page_index in range(len(doc)):
            page = doc[page_index]
            rect = page.rect
            scale = safe_dpi / 72.0
            max_dim_pt = max(rect.width, rect.height, 1.0)
            if max_dim_pt * scale > MAX_RENDERED_SIDE:
                scale = MAX_RENDERED_SIDE / max_dim_pt
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            images.append(img.convert("RGB"))
    finally:
        doc.close()
    return images

def convert_multiple_pdfs_to_page_items(pdf_files: List[Any], dpi: int = 200, max_total_pages: int = MAX_PAGES_TOTAL) -> List[Dict[str, Any]]:
    """
    여러 업로드된 PDF 파일들로부터 페이지별 이미지와 원본 정보를 추출합니다.
    """
    all_pages = []
    for uploaded_file in pdf_files:
        filename = _sanitize_pdf_filename(getattr(uploaded_file, "name", "document.pdf"))
        if hasattr(uploaded_file, "getvalue"):
            file_bytes = uploaded_file.getvalue()
        elif hasattr(uploaded_file, "read"):
            file_bytes = uploaded_file.read()
        else:
            file_bytes = uploaded_file

        remaining = max_total_pages - len(all_pages)
        if remaining <= 0:
            raise ValueError(f"전체 업로드 페이지 수가 안전 상한({max_total_pages}쪽)을 초과했습니다.")
        imgs = convert_pdf_to_images(file_bytes, dpi=dpi, max_pages=remaining)
        for idx, img in enumerate(imgs):
            all_pages.append({
                "filename": filename,
                "page_num": idx + 1,
                "image": img
            })
    return all_pages

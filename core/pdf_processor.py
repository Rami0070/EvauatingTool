import io
import pymupdf as fitz
from PIL import Image, ImageEnhance, ImageOps
from typing import List, Dict, Any

def count_pdf_pages(pdf_files: List[Any]) -> List[Dict[str, Any]]:
    """
    업로드된 PDF 파일들의 파일명과 총 페이지 수를 빠르게 조회합니다. (이미지 변환 없이 메타데이터만 확인)
    """
    summary = []
    for uploaded_file in pdf_files:
        filename = getattr(uploaded_file, "name", "document.pdf")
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

def convert_pdf_to_images(pdf_bytes: bytes, dpi: int = 200) -> List[Image.Image]:
    """
    PDF 바이트 데이터를 받아 각 페이지를 고해상도 PIL Image 리스트로 변환합니다.
    DPI 150~250 수준으로 손글씨 및 시각 자료(그래프, 그림 등) 판독성을 확보합니다.
    """
    images = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            pix = page.get_pixmap(dpi=dpi)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            images.append(img.convert("RGB"))
    finally:
        doc.close()
    return images

def convert_multiple_pdfs_to_page_items(pdf_files: List[Any], dpi: int = 200) -> List[Dict[str, Any]]:
    """
    여러 업로드된 PDF 파일들로부터 페이지별 이미지와 원본 정보를 추출합니다.
    반환 구조:
    [
        {
            "filename": 파일명,
            "page_num": 페이지 번호(1부터 시작),
            "image": PIL Image 객체
        },
        ...
    ]
    """
    all_pages = []
    for uploaded_file in pdf_files:
        filename = getattr(uploaded_file, "name", "document.pdf")
        if hasattr(uploaded_file, "getvalue"):
            file_bytes = uploaded_file.getvalue()
        elif hasattr(uploaded_file, "read"):
            file_bytes = uploaded_file.read()
        else:
            file_bytes = uploaded_file
            
        imgs = convert_pdf_to_images(file_bytes, dpi=dpi)
        for idx, img in enumerate(imgs):
            all_pages.append({
                "filename": filename,
                "page_num": idx + 1,
                "image": img
            })
    return all_pages

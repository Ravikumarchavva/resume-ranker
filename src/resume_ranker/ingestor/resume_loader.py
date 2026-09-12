from pathlib import Path
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
import logging

logging.getLogger("RapidOCR").disabled = True
logging.getLogger("rapidocr").disabled = True
logging.getLogger("docling").disabled = True


_pipeline_options = PdfPipelineOptions()
_pipeline_options.do_ocr = True
_pipeline_options.ocr_options.force_full_page_ocr = True

_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=_pipeline_options)
    }
)


def extract_content(path: str | Path) -> str:
    """Extract content from a resume file as Markdown (PDF, DOCX, or image)."""
    result = _converter.convert(path)
    return result.document.export_to_markdown()
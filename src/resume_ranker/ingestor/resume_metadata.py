from pathlib import Path
import pypdf

def extract_metadata(file_path: str | Path) -> dict:
    """Extract metadata from a resume file."""
    metadata = {}
    reader = pypdf.PdfReader(file_path)
    if reader.metadata:
        metadata["author"] = reader.metadata.get("/Author")
        metadata["creator"] = reader.metadata.get("/Creator")
        metadata["creation_date"] = reader.metadata.get("/CreationDate")
        metadata["modification_date"] = reader.metadata.get("/ModDate")
        metadata["producer"] = reader.metadata.get("/Producer")
        metadata["subject"] = reader.metadata.get("/Subject")
        metadata["title"] = reader.metadata.get("/Title")
    metadata["page_count"] = len(reader.pages)
    return metadata
        
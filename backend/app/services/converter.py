"""Turn an uploaded file into a PDF so the existing PDF pipeline can handle it.

Needs: Pillow (pip install pillow) and LibreOffice installed on the server.
If LibreOffice isn't found, set SOFFICE_PATH to the full path of soffice.
"""
import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

OFFICE_TYPES = {".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls", ".odt", ".odp", ".ods", ".rtf"}
TEXT_TYPES = {".txt", ".md", ".csv"}
IMAGE_TYPES = {".png", ".jpg", ".jpeg"}
SUPPORTED_TYPES = {".pdf"} | OFFICE_TYPES | TEXT_TYPES | IMAGE_TYPES

MAX_BYTES = 25 * 1024 * 1024
TIMEOUT_SECONDS = 120


class ConversionError(Exception):
    """The message is safe to show to the user."""


def convert_to_pdf(data: bytes, original_name: str, out_dir) -> Path:
    """Save `data` into `out_dir` as a PDF and return the new file's path.

    report.pdf  -> report.pdf
    report.docx -> report.docx.pdf  (so it can't overwrite a real report.pdf)
    """
    # Drop any folder parts so a crafted name can't write outside out_dir
    name = Path((original_name or "").replace("\\", "/")).name
    suffix = Path(name).suffix.lower()

    if not name or name.startswith("."):
        raise ConversionError("The file needs a valid name.")
    if suffix not in SUPPORTED_TYPES:
        raise ConversionError(f"{suffix or 'This file type'} isn't supported.")
    if not data:
        raise ConversionError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise ConversionError(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    if suffix == ".pdf" and b"%PDF-" not in data[:1024]:
        raise ConversionError("This file has a .pdf name but isn't a PDF.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / (name if suffix == ".pdf" else f"{name}.pdf")

    if suffix == ".pdf":
        target.write_bytes(data)
    elif suffix in IMAGE_TYPES:
        _image_to_pdf(data, target)
    else:
        _office_to_pdf(data, suffix, target)
    return target


def _image_to_pdf(data: bytes, target: Path) -> None:
    # Note: the result has no selectable text. Your indexer needs OCR or a vision model to read it.
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGBA")
        page = Image.new("RGB", image.size, "white")
        page.paste(image, mask=image.getchannel("A"))
        page.save(target, "PDF", resolution=150)
    except Exception as exc:
        raise ConversionError("The image couldn't be read.") from exc


def _find_soffice() -> str:
    candidates = [
        os.environ.get("SOFFICE_PATH"),
        shutil.which("soffice"),
        shutil.which("libreoffice"),
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    raise ConversionError("LibreOffice isn't installed on the server, so only PDF and image files work.")


def _office_to_pdf(data: bytes, suffix: str, target: Path) -> None:
    soffice = _find_soffice()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        extra = []

        if suffix in TEXT_TYPES:
            # Treat .md and .csv as plain text so every line is kept as written
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = data.decode("cp1252", errors="replace")
            source = tmp / "input.txt"
            source.write_bytes(text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8"))
            # The default text font has no rupee sign; the fallback scrambles its position in the PDF
            extra = ["--infilter=Text (encoded):UTF8,LF,DejaVu Sans Mono,en-US"]
        else:
            source = tmp / f"input{suffix}"
            source.write_bytes(data)

        command = [
            soffice,
            # A private profile lets two uploads convert at the same time
            f"-env:UserInstallation={(tmp / 'profile').as_uri()}",
            "--headless",
            *extra,
            "--convert-to", "pdf",
            "--outdir", str(tmp / "out"),
            str(source),
        ]
        try:
            subprocess.run(command, capture_output=True, timeout=TIMEOUT_SECONDS, check=True)
        except subprocess.TimeoutExpired as exc:
            raise ConversionError("Conversion took too long. Try a smaller file.") from exc
        except (subprocess.CalledProcessError, OSError) as exc:
            raise ConversionError("LibreOffice couldn't convert this file.") from exc

        result = tmp / "out" / "input.pdf"
        # LibreOffice can exit successfully without producing a file
        if not result.is_file():
            raise ConversionError("LibreOffice couldn't convert this file. It may be damaged or password-protected.")
        shutil.move(str(result), target)

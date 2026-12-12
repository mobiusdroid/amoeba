"""Loading files, PDFs and images (from disk or clipboard) as attachments."""

from __future__ import annotations

import base64
import io
import mimetypes
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from amoeba.wrap import safe

MAX_FILE_BYTES = 50 * 1024 * 1024


class AttachError(Exception):
    """An attachment that can't be loaded; the message says why."""


@dataclass
class Attachment:
    """A file, PDF or image to send with a message.

    Attributes:
        kind: 'image' or 'text' (PDFs become text).
        name: The file name shown to the user and the model.
        mime: The MIME type.
        data: The image bytes, for images.
        text: The text, for text files and PDFs.
    """

    kind: str
    name: str
    mime: str
    data: bytes | None = None
    text: str | None = None

    def describe(self) -> str:
        """Describe the attachment for the terminal.

        The name can come from an imported chat or a file on disk, so its control characters
        are removed.

        Returns:
            The name with the image size in KB or the text length in characters.
        """
        name = safe(self.name or "") or "(unnamed)"
        if self.kind == "image":
            return f"{name} (image, {len(self.data or b'') // 1024} KB)"
        return f"{name} ({len(self.text or ''):,} chars)"


def sniff_image(data: bytes) -> str | None:
    """Identify an image format from its first bytes.

    Args:
        data: The file's contents.

    Returns:
        The image's MIME type, or None if it isn't a PNG, JPEG, GIF, WebP or BMP image.
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    return None


def pdf_text(data: bytes) -> str:
    """Extract the text of a PDF, page by page.

    Args:
        data: The PDF file's contents.

    Returns:
        The text of each page that has any, under a "--- page N ---" line.

    Raises:
        AttachError: The PDF has no extractable text (for example, a scanned PDF).
    """
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"--- page {i} ---\n{text}")
    if not pages:
        raise AttachError("no extractable text in PDF (scanned PDFs need OCR first)")
    return "\n\n".join(pages)


def from_bytes(name: str, data: bytes, mime_hint: str | None = None) -> Attachment:
    """Turn file contents into an attachment, by what the bytes are rather than the name.

    Args:
        name: The file name to show.
        data: The file's contents.
        mime_hint: The MIME type to use for a text file; guessed from the name if None.

    Returns:
        An image attachment for image data, otherwise a text attachment (PDFs as their
        extracted text).

    Raises:
        AttachError: The PDF can't be read, or the data looks binary.
    """
    image_mime = sniff_image(data)
    if image_mime:
        return Attachment("image", name, image_mime, data=data)
    if data.startswith(b"%PDF-") or name.lower().endswith(".pdf"):
        try:
            return Attachment("text", name, "application/pdf", text=pdf_text(data))
        except AttachError:
            raise
        except Exception as e:  # pypdf raises many exception types
            raise AttachError(f"could not read PDF: {e}") from e
    if b"\x00" in data[:8192]:
        raise AttachError(f"{name} looks like a binary file; only text, PDF and images are supported")
    text = data.decode("utf-8", errors="replace")
    mime = mime_hint or mimetypes.guess_type(name)[0] or "text/plain"
    return Attachment("text", name, mime, text=text)


def from_path(path: str) -> Attachment:
    """Load a file from disk as an attachment.

    Args:
        path: The file's path; ~ is expanded.

    Returns:
        The attachment.

    Raises:
        AttachError: The file is missing, not a regular file, larger than MAX_FILE_BYTES,
            or can't be read as text, PDF or image.
    """
    p = Path(os.path.expanduser(path))
    if not p.is_file():
        raise AttachError(f"no such file: {path}")
    if p.stat().st_size > MAX_FILE_BYTES:
        raise AttachError(f"{path} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
    return from_bytes(p.name, p.read_bytes())


def from_clipboard() -> Attachment:
    """Grab an image from the clipboard via wl-paste (Wayland) or xclip (X11).

    Returns:
        An image attachment named "clipboard" with the image's extension.

    Raises:
        AttachError: Neither tool is installed, the image is larger than MAX_FILE_BYTES, or
            the clipboard holds no image.
    """
    commands = []
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-paste"):
        commands.append(["wl-paste", "--no-newline", "--type", "image/png"])
    if shutil.which("xclip"):
        commands.append(["xclip", "-selection", "clipboard", "-t", "image/png", "-o"])
    if not commands:
        raise AttachError("clipboard images need wl-clipboard (Wayland) or xclip (X11)")
    for cmd in commands:
        try:
            out = subprocess.run(cmd, capture_output=True, timeout=5).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        mime = sniff_image(out)
        if mime and len(out) > MAX_FILE_BYTES:
            raise AttachError(f"the clipboard image is larger than"
                              f" {MAX_FILE_BYTES // (1024 * 1024)} MB")
        if mime:
            return Attachment("image", "clipboard" + (mimetypes.guess_extension(mime) or ".png"),
                              mime, data=out)
    raise AttachError("no image found on the clipboard")


def data_url(mime: str, data: bytes) -> str:
    """Encode data as a base64 data: URL.

    Args:
        mime: The MIME type to put in the URL.
        data: The bytes to encode.

    Returns:
        The data: URL.
    """
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def render_text(name: str, text: str) -> str:
    """Show a text attachment as the model (and an inlined export) sees it.

    The fence is longer than any run of backticks in the text, so the text can't end it.

    Args:
        name: The file name.
        text: The file's text.

    Returns:
        An "[Attached file: name]" line followed by the text in a code fence.
    """
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"[Attached file: {name}]\n{fence}\n{text}\n{fence}"

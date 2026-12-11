"""Loading files and images as attachments."""

from __future__ import annotations

import base64
import io

import pytest

from amoeba import attachments as att
from amoeba.attachments import AttachError


@pytest.mark.parametrize("data, mime", [
    (b"\x89PNG\r\n\x1a\nrest", "image/png"),
    (b"\xff\xd8\xff\xe0rest", "image/jpeg"),
    (b"GIF89a....", "image/gif"),
    (b"GIF87a....", "image/gif"),
    (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image/webp"),
    (b"BM\x00\x00", "image/bmp"),
    (b"plain text", None),
    (b"", None),
])
def test_sniff_image(data, mime):
    assert att.sniff_image(data) == mime


def test_image_from_bytes():
    a = att.from_bytes("pic", b"\x89PNG\r\n\x1a\n" + b"\x00" * 3000)
    assert (a.kind, a.mime) == ("image", "image/png")
    assert a.describe() == "pic (image, 2 KB)"


def test_text_from_bytes():
    a = att.from_bytes("notes.md", "héllo\nworld".encode())
    assert (a.kind, a.text) == ("text", "héllo\nworld")
    assert a.mime == "text/markdown"
    assert a.describe() == "notes.md (11 chars)"
    assert att.from_bytes("x", b"hi", "text/x-custom").mime == "text/x-custom"
    assert att.from_bytes("noext", b"hi").mime == "text/plain"


def test_invalid_utf8_is_replaced_not_rejected():
    assert "�" in att.from_bytes("x.txt", b"bad \xff byte").text


def test_binary_is_rejected():
    with pytest.raises(AttachError, match="binary"):
        att.from_bytes("prog", b"\x7fELF\x00\x00\x01")


def test_broken_pdf():
    with pytest.raises(AttachError, match="could not read PDF"):
        att.from_bytes("doc.pdf", b"%PDF-1.4 garbage")


def test_pdf_without_text():
    from pypdf import PdfWriter
    w = PdfWriter()
    w.add_blank_page(width=100, height=100)
    buf = io.BytesIO()
    w.write(buf)
    with pytest.raises(AttachError, match="no extractable text"):
        att.from_bytes("scan.pdf", buf.getvalue())


def test_from_path(tmp_path, monkeypatch):
    p = tmp_path / "a.txt"
    p.write_text("content")
    assert att.from_path(str(p)).text == "content"
    with pytest.raises(AttachError, match="no such file"):
        att.from_path(str(tmp_path / "missing.txt"))
    with pytest.raises(AttachError, match="no such file"):
        att.from_path(str(tmp_path))                        # a directory
    monkeypatch.setattr(att, "MAX_FILE_BYTES", 3)
    with pytest.raises(AttachError, match="larger than"):
        att.from_path(str(p))


def test_data_url():
    url = att.data_url("image/png", b"abc")
    assert url == "data:image/png;base64," + base64.b64encode(b"abc").decode()


def test_render_text_uses_a_longer_fence_when_needed():
    assert att.render_text("f.py", "x = 1") == "[Attached file: f.py]\n```\nx = 1\n```"
    out = att.render_text("doc.md", "has ``` inside")
    assert out.split("\n")[1] == "````" and out.endswith("\n````")


def test_clipboard_without_tools(monkeypatch):
    monkeypatch.setattr(att.shutil, "which", lambda _: None)
    with pytest.raises(AttachError, match="wl-clipboard"):
        att.from_clipboard()


def test_clipboard_image(monkeypatch):
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(att.shutil, "which", lambda name: "/usr/bin/" + name)

    class Done:
        stdout = png

    monkeypatch.setattr(att.subprocess, "run", lambda *a, **k: Done())
    a = att.from_clipboard()
    assert (a.kind, a.name, a.data) == ("image", "clipboard.png", png)


def test_clipboard_image_over_the_file_limit(monkeypatch):
    monkeypatch.setattr(att.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(att, "MAX_FILE_BYTES", 100)

    class Done:
        stdout = b"\x89PNG\r\n\x1a\n" + b"\x00" * 93       # 101 bytes

    monkeypatch.setattr(att.subprocess, "run", lambda *a, **k: Done())
    with pytest.raises(AttachError, match="larger than"):
        att.from_clipboard()
    Done.stdout = Done.stdout[:100]                           # exactly at the limit: fine
    assert att.from_clipboard().data == Done.stdout


def test_clipboard_without_image(monkeypatch):
    monkeypatch.setattr(att.shutil, "which", lambda name: "/usr/bin/" + name)

    class Done:
        stdout = b"just text"

    monkeypatch.setattr(att.subprocess, "run", lambda *a, **k: Done())
    with pytest.raises(AttachError, match="no image"):
        att.from_clipboard()

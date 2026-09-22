# Builds minimal PDF files in memory so PDF tests need no binary fixtures or network access.

from __future__ import annotations

from collections.abc import Sequence

_FONT_SIZE = 12
_LINE_HEIGHT = 14
_MARGIN_LEFT = 72
_MARGIN_TOP = 720


def build_pdf(pages: Sequence[str]) -> bytes:
    """Create a one-font PDF whose pages contain the given text.

    Text is written with the standard Helvetica font, which uses WinAnsi encoding, so the
    builder is limited to Latin-1 characters. Turkish-specific normalization is covered by
    the plain-text tests, where the input encoding is fully under our control.
    """
    objects: list[bytes] = []
    page_count = len(pages)
    font_id = 3 + 2 * page_count

    page_ids = [3 + 2 * index for index in range(page_count)]
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {page_count} >>".encode("ascii"))

    for index, text in enumerate(pages):
        page_id = page_ids[index]
        content_id = page_id + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        stream = _content_stream(text)
        objects.append(
            b"<< /Length "
            + str(len(stream)).encode("ascii")
            + b" >>\nstream\n"
            + stream
            + b"\nendstream"
        )

    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    return _assemble(objects)


def _content_stream(text: str) -> bytes:
    lines = text.split("\n") if text else []
    parts = [f"BT /F1 {_FONT_SIZE} Tf {_MARGIN_LEFT} {_MARGIN_TOP} Td"]

    for position, line in enumerate(lines):
        if position > 0:
            parts.append(f"0 -{_LINE_HEIGHT} Td")
        parts.append(f"({_escape(line)}) Tj")

    parts.append("ET")
    return " ".join(parts).encode("latin-1", errors="replace")


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _assemble(objects: list[bytes]) -> bytes:
    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []

    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode("ascii") + body + b"\nendobj\n"

    xref_offset = len(output)
    output += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    output += b"0000000000 65535 f \n"
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode("ascii")

    output += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode("ascii")
    output += f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")

    return bytes(output)

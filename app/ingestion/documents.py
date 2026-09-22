# Domain model of an extracted document: normalized text plus the page map used for citations.

from pydantic import BaseModel, Field, model_validator


class PageSpan(BaseModel):
    """Where one source page lives inside the extracted text.

    Offsets are half-open (``char_start`` inclusive, ``char_end`` exclusive) and refer to
    the normalized text, which is the same text every chunk and citation points into.
    """

    page_number: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)

    @model_validator(mode="after")
    def end_must_follow_start(self) -> "PageSpan":
        if self.char_end < self.char_start:
            raise ValueError("char_end must not precede char_start")
        return self


class ExtractedDocument(BaseModel):
    """Normalized document text and, for paged formats, the location of each page.

    ``pages`` is empty for formats that have no pages, such as plain text. Consumers must
    treat a missing page as a legitimate value rather than an error.
    """

    text: str
    pages: tuple[PageSpan, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    def page_at(self, char_offset: int) -> int | None:
        """Return the 1-indexed page containing ``char_offset``, or None if unpaged.

        A chunk boundary can land exactly on a page boundary, so the last page whose span
        starts at or before the offset wins.
        """
        if not self.pages:
            return None

        found: int | None = None
        for span in self.pages:
            if span.char_start <= char_offset:
                found = span.page_number
            else:
                break
        return found if found is not None else self.pages[0].page_number

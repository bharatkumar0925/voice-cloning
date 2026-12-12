"""Read text from PDF, DOCX and EPUB files.

* Page ranges: real pages for PDF; DOCX/EPUB have no fixed pages, so the text is cut into
  "virtual pages" of about `virtual_page_chars` characters.
* Chapters / headings: PDF bookmarks (or large-font lines when there are no bookmarks),
  DOCX heading styles, EPUB chapters.
* OCR with Tesseract: Hindi PDFs are often misread by text extraction (broken conjuncts,
  legacy fonts), so Hindi / scanned pages are read with pytesseract instead.

Needs: pymupdf (PDF), python-docx (DOCX), ebooklib + beautifulsoup4 (EPUB),
pytesseract + pillow + the Tesseract program with Hindi data (OCR).
"""

import os
import re
import shutil
from bisect import bisect_right
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


class DocumentError(RuntimeError):
    """A problem the user can fix; the message is safe to show."""


@dataclass
class Section:
    title: str
    level: int
    start: int   # PDF: page index; DOCX/EPUB: paragraph index (0-based)
    end: int     # exclusive


@dataclass
class DocInfo:
    path: str
    kind: str                      # "pdf" | "docx" | "epub"
    n_pages: int                   # real pages (PDF) or virtual pages (DOCX/EPUB)
    sections: list = field(default_factory=list)
    paragraphs: list = field(default_factory=list)    # DOCX/EPUB only
    page_starts: list = field(default_factory=list)   # DOCX/EPUB: paragraph index per page
    text_layer: bool = True        # PDF only


# ----------------------------------------------------------------------------- helpers
def _fitz():
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz
        except ImportError:
            raise DocumentError("PDF support needs PyMuPDF: pip install pymupdf")
    return fitz


def _open_pdf(path):
    fitz = _fitz()
    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise DocumentError(f"Could not open this PDF: {exc}")
    if doc.needs_pass:
        raise DocumentError("This PDF is password protected.")
    return doc


def _make_sections(entries, total):
    """entries: [(level, title, start)] in document order -> sections with end positions."""
    sections = []
    for i, (level, title, start) in enumerate(entries):
        end = total
        for later_level, _, later_start in entries[i + 1:]:
            if later_level <= level:
                end = later_start
                break
        sections.append(Section(title, level, start, max(end, start + 1)))
    return sections


def _virtual_pages(paragraphs, size):
    starts, count = [0], 0
    for i, para in enumerate(paragraphs):
        if count and count + len(para) > size:
            starts.append(i)
            count = 0
        count += len(para) + 2
    return starts


def _detect_headings(doc, max_pages=600):
    """PDFs without bookmarks: treat clearly larger text lines as headings."""
    from collections import Counter

    weight, lines = Counter(), []
    for pno in range(min(doc.page_count, max_pages)):
        for block in doc[pno].get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in spans).strip()
                size = round(max(s["size"] for s in spans))
                weight[size] += len(text)
                lines.append((pno, size, text))
    if not weight:
        return []
    body = weight.most_common(1)[0][0]
    big = sorted({size for _, size, _ in lines if size >= body * 1.25}, reverse=True)[:2]
    if not big:
        return []
    found = []
    for pno, size, text in lines:
        if size in big and 2 < len(text) <= 90 and not text.replace(" ", "").isdigit():
            level = big.index(size) + 1
            if found and found[-1][2] == pno and found[-1][0] == level and \
                    found[-1][3] == size:                      # wrapped multi-line title
                found[-1] = (level, found[-1][1] + " " + text, pno, size)
            else:
                found.append((level, text, pno, size))
    counts = Counter(title for _, title, _, _ in found)           # running page headers
    found = [(lv, t, p) for lv, t, p, _ in found if counts[t] < 4]
    return found if len(found) <= 500 else [h for h in found if h[0] == 1][:500]


_CHAPTER_RE = re.compile(
    r"^\s*(chapter|part|section|book|unit|lesson|अध्याय|प्रकरण|पाठ|भाग|खंड|खण्ड|सर्ग|काण्ड|कांड)"
    r"(?![\w])\s*[\w०-९.:\-–]*", re.I)


def _chapter_line(lines):
    for line in lines:
        line = line.strip()
        if 2 < len(line) <= 80 and _CHAPTER_RE.match(line):
            return line
    return None


def _regex_headings(doc, max_pages=2000):
    """Fallback: a short line like 'Chapter 3' / 'अध्याय 2' near the top of a page."""
    found = []
    for pno in range(min(doc.page_count, max_pages)):
        lines = [x for x in doc[pno].get_text().splitlines() if x.strip()][:6]
        title = _chapter_line(lines)
        if title:
            found.append((1, title, pno))
    return found


# ----------------------------------------------------------------------------- inspect
@lru_cache(maxsize=8)
def _inspect_cached(path, mtime, virtual_page_chars):
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return _inspect_pdf(path)
    if suffix == ".docx":
        return _inspect_docx(path, virtual_page_chars)
    if suffix == ".epub":
        return _inspect_epub(path, virtual_page_chars)
    raise DocumentError("Unsupported file type. Use PDF, DOCX or EPUB "
                        "(save old .doc files as .docx first).")


def inspect_document(path, virtual_page_chars=2500) -> DocInfo:
    path = str(path)
    return _inspect_cached(path, Path(path).stat().st_mtime, virtual_page_chars)


def _inspect_pdf(path):
    doc = _open_pdf(path)
    n = doc.page_count
    if n == 0:
        raise DocumentError("This PDF has no pages.")
    sample = "".join(doc[i].get_text() for i in range(min(3, n)))
    entries = [(lvl, title.strip(), page - 1) for lvl, title, page in doc.get_toc()
               if title.strip() and 1 <= page <= n]
    text_layer = len(sample.strip()) > 30
    if not entries and text_layer:
        entries = _detect_headings(doc) or _regex_headings(doc)
    return DocInfo(path, "pdf", n, _make_sections(entries, n), text_layer=text_layer)


def _inspect_docx(path, size):
    try:
        import docx
    except ImportError:
        raise DocumentError("DOCX support needs python-docx: pip install python-docx")
    try:
        document = docx.Document(path)
    except Exception as exc:
        raise DocumentError(f"Could not open this DOCX: {exc}")
    paragraphs, entries = [], []
    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        name = (para.style.name if para.style is not None else "") or ""
        match = re.match(r"Heading (\d)", name)
        level = int(match.group(1)) if match else (1 if name == "Title" else 0)
        if level:
            entries.append((level, text, len(paragraphs)))
        paragraphs.append(text)
    if not paragraphs:
        raise DocumentError("No text found in this DOCX.")
    starts = _virtual_pages(paragraphs, size)
    return DocInfo(path, "docx", len(starts), _make_sections(entries, len(paragraphs)),
                   paragraphs, starts)


def _inspect_epub(path, size):
    try:
        import ebooklib
        from bs4 import BeautifulSoup
        from ebooklib import epub
    except ImportError:
        raise DocumentError("EPUB support needs: pip install ebooklib beautifulsoup4")
    try:
        book = epub.read_epub(path)
    except Exception as exc:
        raise DocumentError(f"Could not open this EPUB: {exc}")

    titles = {}

    def add(entry):
        href = getattr(entry, "href", None)
        if href:
            titles.setdefault(href.split("#")[0], getattr(entry, "title", "") or "")

    def walk(items):
        for entry in items:
            if isinstance(entry, (tuple, list)):
                add(entry[0])
                walk(entry[1])
            else:
                add(entry)

    walk(book.toc)

    paragraphs, entries = [], []
    for item_id, _ in book.spine:
        item = book.get_item_with_id(item_id)
        if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT \
                or isinstance(item, epub.EpubNav):
            continue
        soup = BeautifulSoup(item.get_content(), "html.parser")
        chapter, first_heading = [], None
        for tag in (soup.body or soup).find_all(
                ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote"]):
            if tag.name in ("li", "blockquote") and tag.find("p"):
                continue
            text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
            if text:
                chapter.append(text)
                if first_heading is None and tag.name[0] == "h":
                    first_heading = text
        if sum(len(t) for t in chapter) < 80:      # cover, blank pages, copyright stubs
            continue
        title = titles.get(item.get_name()) or first_heading or f"Section {len(entries) + 1}"
        entries.append((1, title.strip(), len(paragraphs)))
        paragraphs.extend(chapter)
    if not paragraphs:
        raise DocumentError("No readable text found in this EPUB.")
    starts = _virtual_pages(paragraphs, size)
    return DocInfo(path, "epub", len(starts), _make_sections(entries, len(paragraphs)),
                   paragraphs, starts)


def describe(info: DocInfo) -> str:
    unit = "pages" if info.kind == "pdf" else "pages (estimated)"
    text = f"**{info.kind.upper()}**: {info.n_pages} {unit}, {len(info.sections)} chapters/headings found."
    if info.kind == "pdf" and not info.text_layer:
        text += " No text layer (scanned): OCR will be used."
    if not info.sections:
        text += " Use a page range."
    return text


def section_choices(info: DocInfo):
    """[(label, index)] for a dropdown, indented by heading level."""
    choices = []
    for i, sec in enumerate(info.sections):
        page = sec.start + 1 if info.kind == "pdf" else bisect_right(info.page_starts, sec.start)
        choices.append((f"{'  ' * (sec.level - 1)}{sec.title}  (p. {page})", i))
    return choices


def clamp_range(first, last, n_pages, max_pages):
    """Return (first, last, notes) with 1-based inclusive pages kept inside the limits."""
    notes = []
    first = max(1, int(first or 1))
    last = int(last or first)
    if last < first:
        first, last = last, first
    if first > n_pages:
        raise DocumentError(f"The document has only {n_pages} pages.")
    if last > n_pages:
        last = n_pages
        notes.append(f"Last page set to {n_pages}.")
    if last - first + 1 > max_pages:
        last = first + max_pages - 1
        notes.append(f"Limited to {max_pages} pages at a time (pages {first}-{last}).")
    return first, last, notes


# ----------------------------------------------------------------------------- reading
def looks_broken(text):
    """True when a PDF text layer is empty, garbled, or Hindi (Hindi layers misread often)."""
    t = text.strip()
    if len(t) < 20 or "(cid:" in t or "�" in t:
        return True
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return True
    if sum("ऀ" <= c <= "ॿ" for c in letters) / len(letters) > 0.05:
        return True
    words = re.findall(r"[A-Za-z]{3,}", t)
    odd = sum(bool(re.search(r"[a-z][A-Z]", w)) for w in words)   # legacy fonts: 'dksbZ'
    return bool(words) and odd / len(words) > 0.15


def _ocr_engine(ocr_lang, tesseract_cmd):
    try:
        import pytesseract
        from PIL import Image  # noqa: F401
    except ImportError:
        raise DocumentError("OCR needs: pip install pytesseract pillow")
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = str(tesseract_cmd)
    elif not shutil.which("tesseract"):
        raise DocumentError(
            "Tesseract is not installed or not on PATH. On Windows install it from "
            "https://github.com/UB-Mannheim/tesseract/wiki (tick the Hindi language), then "
            "add it to PATH or set TESSERACT_CMD in app_config.py.")
    try:
        available = set(pytesseract.get_languages(config=""))
    except Exception as exc:
        raise DocumentError(f"Could not run Tesseract: {exc}")
    missing = [lang for lang in ocr_lang.split("+") if lang not in available]
    if missing:
        raise DocumentError(f"Tesseract has no language data for: {', '.join(missing)}. "
                            "Reinstall it and tick those languages (Hindi = 'hin').")
    return pytesseract


def worker_count(wanted=0):
    if wanted and wanted > 0:
        return int(wanted)
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def _ocr_many(doc, pnos, engine, lang, dpi, workers, progress, clip_top=None):
    """OCR several pages in parallel threads (Tesseract runs as separate processes, so
    the speed-up is close to the number of workers) and return {page_index: text}."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    fitz = _fitz()
    if workers > 1:
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")   # one thread per Tesseract process
    results, pending = {}, deque()

    def finish_one():
        pno, future = pending.popleft()
        results[pno] = future.result()
        if progress:
            progress(len(results) / len(pnos),
                     desc=f"OCR page {pno + 1} ({len(results)}/{len(pnos)})")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for pno in pnos:
            page = doc[pno]
            options = {"dpi": dpi, "alpha": False}
            if clip_top:
                rect = page.rect
                options["clip"] = fitz.Rect(rect.x0, rect.y0, rect.x1,
                                            rect.y0 + rect.height * clip_top)
            pix = page.get_pixmap(**options)     # rendering stays in this thread
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            pending.append((pno, pool.submit(engine.image_to_string, image, lang=lang)))
            if len(pending) >= workers * 2:      # keep memory bounded
                finish_one()
        while pending:
            finish_one()
    return results


def scan_chapters(info, *, ocr_lang="hin+eng", dpi=110, tesseract_cmd=None, workers=0,
                  max_pages=300, progress=None):
    """For scanned / Hindi PDFs without bookmarks: OCR the top of each page and look for
    lines such as 'अध्याय 3' or 'Chapter 3'. Updates info.sections in place."""
    if info.kind != "pdf":
        raise DocumentError("Chapter scanning is only for PDFs.")
    engine = _ocr_engine(ocr_lang, tesseract_cmd)
    doc = _open_pdf(info.path)
    pages = list(range(min(info.n_pages, max_pages)))
    texts = _ocr_many(doc, pages, engine, ocr_lang, dpi, worker_count(workers), progress,
                      clip_top=0.3)
    entries = []
    for pno in pages:
        title = _chapter_line(texts.get(pno, "").splitlines()[:8])
        if title:
            entries.append((1, title, pno))
    if not entries:
        raise DocumentError("No chapter headings found. Use a page range instead.")
    info.sections = _make_sections(entries, info.n_pages)
    return info


def clean_text(raw):
    """Join hard-wrapped lines into paragraphs; tidy whitespace."""
    text = raw.replace("\x0c", "\n").replace("\r", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)
    paragraphs = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    return "\n\n".join(re.sub(r"[ \t]+", " ", p) for p in paragraphs if p)


def extract_text(info, *, first=1, last=None, sections=None, method="auto",
                 ocr_lang="hin+eng", dpi=200, tesseract_cmd=None, max_pages=30,
                 progress=None, workers=0):
    """Return (text, notes).

    Select with `sections` (list of Section) or the 1-based page range first..last.
    method: 'auto' (OCR when the text layer is empty/garbled/Hindi), 'ocr', or 'text'.
    """
    notes = []
    if info.kind != "pdf":
        if sections:
            wanted = sorted({i for s in sections for i in range(s.start, s.end)})
        else:
            first, last, notes = clamp_range(first, last, info.n_pages, 10 ** 6)
            a = info.page_starts[first - 1]
            b = info.page_starts[last] if last < len(info.page_starts) else len(info.paragraphs)
            wanted = range(a, b)
        return clean_text("\n\n".join(info.paragraphs[i] for i in wanted)), notes

    if sections:
        pages = sorted({p for s in sections for p in range(s.start, min(s.end, info.n_pages))})
    else:
        first, last, notes = clamp_range(first, last, info.n_pages, 10 ** 6)
        pages = list(range(first - 1, last))
    if len(pages) > max_pages:
        notes.append(f"Limited to the first {max_pages} pages of the selection.")
        pages = pages[:max_pages]

    doc = _open_pdf(info.path)
    texts, todo, empty = {}, [], []
    for pno in pages:
        text = "" if method == "ocr" else doc[pno].get_text()
        if method == "ocr" or (method == "auto" and looks_broken(text)):
            todo.append(pno)
        else:
            texts[pno] = text
            if not text.strip():
                empty.append(pno + 1)
    if todo:
        engine = _ocr_engine(ocr_lang, tesseract_cmd)
        texts.update(_ocr_many(doc, todo, engine, ocr_lang, dpi, worker_count(workers),
                               progress))
        notes.append(f"OCR was used on {len(todo)} page(s).")
    if empty:
        notes.append(f"No text found on page(s) {', '.join(map(str, empty[:10]))}: "
                     "choose 'OCR' as the reading method for scanned pages.")
    texts = [texts[pno] for pno in pages]
    return clean_text("\n\n".join(texts)), notes

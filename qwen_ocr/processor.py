"""Render inputs to page images, OCR each via a backend, write canonical Markdown.

qwen is a *local, page-based* engine: it renders a PDF (or reads page images) to
per-page PNGs and OCRs each page through one of its backends (ollama / vllm /
dashscope / openrouter). This module owns *how OCR happens*; the shared
``ocr-output-contract`` package owns *where the bytes go* and what shape the
metadata takes.

Discovery delegates to :func:`ocr_output_contract.iter_input_files`, so PDFs,
single images, image directories (``page_0002_png/page_0002.md``), and nested
batch trees all emit the canonical ``<root>/<rel/dir>/<stem>/<stem>.md`` layout.
Failed pages are never written as placeholders (no ``*[OCR Failed]*``); when a
whole document fails, no ``.md`` is written and ``metadata.json`` records
``status="failed"``.
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ocr_output_contract import (
    UNREADABLE_CHECKSUM,
    DocMetadata,
    RootIndex,
    RunOutcome,
    Status,
    assemble_pages,
    doc_dir_for,
    failure_checksum,
    is_within_output_root,
    iter_input_files,
    markdown_path_for,
    relative_key,
    resolve_output_root,
    run_fingerprint,
    safe_checksum,
    utc_timestamp,
    write_doc_metadata,
)

from qwen_ocr.backends.base import Backend, OcrImageResult, known_env_secrets, redact_credentials
from qwen_ocr.config import DEFAULT_MESSAGE_ORDER, InferenceParams
from qwen_ocr.utils import sanitize_filename, strip_thinking, trim_degenerate_tail

# Per-document page telemetry (machine-readable for socr / A/B analysis).
PAGES_SIDECAR_NAME = "pages.jsonl"

logger = logging.getLogger(__name__)

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp", ".gif"}
_DOC_SUFFIXES = {".pdf"}
_SUPPORTED_SUFFIXES = _DOC_SUFFIXES | _IMAGE_SUFFIXES


def _sanitize_error(exc: object) -> str:
    """Redact credentials and collapse newlines so stderr errors stay single-line and safe."""
    return " ".join(redact_credentials(str(exc), known_env_secrets()).split())


@dataclass
class DocResult:
    """Result of OCR'ing one source document (a PDF or an image file).

    ``pages`` holds only succeeded per-page markdown in order, aligned 1:1 with
    ``page_numbers`` (1-indexed physical page numbers). ``page_errors`` maps any
    failed 1-indexed page number to its sanitized error string. No placeholder
    strings are ever added to ``pages``.
    """

    source: Path
    pages: list[str]
    page_numbers: list[int] = field(default_factory=list)
    processing_time: float = 0.0
    page_errors: dict[int, str] = field(default_factory=dict)
    error: str | None = None
    pages_sidecar: list[dict[str, Any]] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def status(self) -> Status:
        """``completed`` = every page ok; ``partial`` = some ok; ``failed`` = none."""
        if self.pages and not self.page_errors and not self.error:
            return Status.COMPLETED
        if self.pages:
            return Status.PARTIAL
        return Status.FAILED


# ---------------------------------------------------------------------------
# Page OCR (bytes -> page-text; qwen-owned). Output shape is the contract's job.
# ---------------------------------------------------------------------------


def _page_sidecar_record(page: int, result: OcrImageResult) -> dict[str, Any]:
    return {
        "page": page,
        "finish_reason": result.finish_reason,
        "model": result.model,
        "min_pixels": result.image.min_pixels,
        "max_pixels": result.image.max_pixels,
        "image_original": {
            "width": result.image.original_width,
            "height": result.image.original_height,
            "megapixels": round(result.image.original_megapixels, 4),
        },
        "image_sent": {
            "width": result.image.sent_width,
            "height": result.image.sent_height,
            "megapixels": round(result.image.sent_megapixels, 4),
        },
        "usage": {
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": result.usage.completion_tokens,
        },
    }


def _page_sidecar_error_record(
    page: int,
    error: str,
    params: InferenceParams,
    *,
    model: str,
) -> dict[str, Any]:
    return {
        "page": page,
        "finish_reason": None,
        "error": error,
        "model": model,
        "min_pixels": params.min_pixels,
        "max_pixels": params.max_pixels,
    }


def _try_write_pages_sidecar(doc_dir: Path, records: list[dict[str, Any]]) -> None:
    """Rewrite ``pages.jsonl`` for this run (truncates any stale file)."""
    path = doc_dir / PAGES_SIDECAR_NAME
    try:
        with path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning("failed to write page sidecar %s: %s", path, exc)


def _save_raw_page(raw_dir: Path, rel_key: str, page: int, text: str) -> None:
    try:
        stem = rel_key.replace("/", "__")
        dest = raw_dir / stem
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"page_{page:04d}.raw.txt").write_text(text, encoding="utf-8")
    except OSError as exc:
        logger.warning(
            "failed to save raw OCR output for %s page %d under %s: %s",
            rel_key,
            page,
            raw_dir,
            exc,
        )


def _process_ocr_result(raw: OcrImageResult) -> str:
    """Validate finish_reason and return cleaned markdown.

    Truncated responses (``finish_reason`` / Ollama ``done_reason`` in
    :data:`TRUNCATION_REASONS`) are per-page failures — never written as complete OCR.
    """
    if raw.truncated:
        reason = raw.finish_reason or "length"
        raise ValueError(
            f"OCR response truncated (finish_reason={reason}); "
            "partial transcription rejected — raise --max-output-tokens or split the page"
        )
    return trim_degenerate_tail(strip_thinking(raw.text))


def _ocr_pages(
    source: Path,
    images: list[Path],
    backend: Backend,
    params: InferenceParams,
    start: float,
    *,
    rel_key: str | None = None,
    save_raw_rel_key: str | None = None,
) -> DocResult:
    """OCR an ordered list of page-image paths into a DocResult.

    Each page is an independent backend call so page boundaries and per-page
    failures are real. A page that errors OR returns empty/whitespace text is
    recorded in ``page_errors`` (QWEN-02: empty != success) and omitted from
    ``pages`` (never replaced with a failure placeholder); ``page_numbers``
    keeps the surviving pages' 1-indexed physical numbers intact.
    """
    pages: list[str] = []
    page_numbers: list[int] = []
    page_errors: dict[int, str] = {}
    sidecar_records: list[dict[str, Any]] = []
    raw_key = save_raw_rel_key or rel_key or source.name
    model_id = _backend_model(backend)
    is_single_image = source.is_file() and source.suffix.lower() in _IMAGE_SUFFIXES
    for idx, image in enumerate(images, start=1):
        try:
            ocr = backend.ocr_image(image, params)
            sidecar_records.append(_page_sidecar_record(idx, ocr))
            if params.save_raw_dir is not None:
                _save_raw_page(params.save_raw_dir, raw_key, idx, ocr.text)
            text = _process_ocr_result(ocr)
            if not text.strip():
                reason = ocr.finish_reason or "unknown"
                raise ValueError(
                    f"Empty response: finish_reason={reason} (empty OCR response: no text returned)"
                )
            pages.append(text)
            page_numbers.append(idx)
        except Exception as exc:
            err_msg = _sanitize_error(exc)
            target_label = source.name if is_single_image else f"{source.name} page {idx}"
            logger.error("Error processing %s: %s", target_label, err_msg)
            if not sidecar_records or sidecar_records[-1].get("page") != idx:
                sidecar_records.append(
                    _page_sidecar_error_record(idx, err_msg, params, model=model_id)
                )
            page_errors[idx] = err_msg
    return DocResult(
        source=source,
        pages=pages,
        page_numbers=page_numbers,
        processing_time=time.time() - start,
        page_errors=page_errors,
        pages_sidecar=sidecar_records,
    )


def _ocr_one_document(
    doc: Path,
    backend: Backend,
    params: InferenceParams,
    dpi: int,
    *,
    rel_key: str | None = None,
) -> DocResult:
    """OCR one document (a PDF rendered to PNGs or a single image file)."""
    start = time.time()
    try:
        suffix = doc.suffix.lower()
        if suffix in _IMAGE_SUFFIXES:
            return _ocr_pages(
                doc,
                [doc],
                backend,
                params,
                start,
                rel_key=rel_key,
                save_raw_rel_key=rel_key or doc.name,
            )
        if suffix in _DOC_SUFFIXES:
            with tempfile.TemporaryDirectory() as tmp:
                images = _render_pdf(doc, Path(tmp), dpi)
                if not images:
                    raise ValueError(f"PDF has 0 pages: {doc.name}")
                return _ocr_pages(
                    doc,
                    images,
                    backend,
                    params,
                    start,
                    rel_key=rel_key,
                    save_raw_rel_key=rel_key or doc.stem,
                )
        raise ValueError(f"unsupported input: {doc} (expected a .pdf or image file)")
    except Exception as exc:
        err_msg = _sanitize_error(exc)
        logger.error("Error processing %s: %s", doc.name, err_msg)
        return DocResult(source=doc, pages=[], processing_time=time.time() - start, error=err_msg)


def _render_pdf(pdf_path: Path, tmp_dir: Path, dpi: int) -> list[Path]:
    """Render each PDF page to a PNG named after the doc stem + page index."""
    import fitz

    stem = sanitize_filename(pdf_path.stem)
    out: list[Path] = []
    with fitz.open(pdf_path) as doc:
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        for i in range(len(doc)):
            pix = doc[i].get_pixmap(matrix=mat)
            name = stem if len(doc) == 1 else f"{stem}_p{i + 1:04d}"
            png = tmp_dir / f"{name}.png"
            pix.save(png)
            out.append(png)
    return out


# ---------------------------------------------------------------------------
# Output writing (all routed through the ocr-output-contract package)
# ---------------------------------------------------------------------------


def _backend_model(backend: Backend) -> str:
    """Best-effort model id for provenance, via the backend's endpoint tuple."""
    try:
        _base_url, _key, model = backend._endpoint()
        return model
    except Exception:
        return getattr(backend, "model", "") or ""


def _run_fingerprint(backend: Backend, dpi: int, params: InferenceParams) -> str:
    """Run-config fingerprint so a re-run under different output-affecting flags reprocesses."""
    extra = {
        "dpi": dpi,
        "max_output_tokens": params.max_output_tokens,
        "temperature": params.temperature,
        "repetition_penalty": params.repetition_penalty,
        "min_pixels": params.min_pixels,
        "max_pixels": params.max_pixels,
        "prompt": params.prompt,
        "enable_thinking": params.enable_thinking,
    }
    if params.message_order != DEFAULT_MESSAGE_ORDER:
        extra["message_order"] = params.message_order
    return run_fingerprint(_backend_model(backend), backend.name, extra=extra)


def _build_doc_metadata(
    result: DocResult,
    markdown_path: Path | None,
    output_root: Path,
    backend: Backend,
    fingerprint: str,
) -> DocMetadata:
    """Assemble the per-document metadata record from a DocResult."""
    status = result.status
    error = None
    if status is not Status.COMPLETED:
        if result.page_errors:
            error = "; ".join(f"page {n}: {msg}" for n, msg in sorted(result.page_errors.items()))
        elif result.error:
            error = result.error
    checksum = (
        failure_checksum(result.source)
        if status is not Status.COMPLETED
        else (safe_checksum(result.source) or UNREADABLE_CHECKSUM)
    )
    return DocMetadata(
        status=status,
        checksum=checksum,
        model=_backend_model(backend),
        backend=backend.name,
        processing_time=result.processing_time,
        timestamp=utc_timestamp(),
        output_path=str(markdown_path.relative_to(output_root))
        if markdown_path is not None
        else "",
        pages=result.page_count,
        error=error,
        fingerprint=fingerprint,
    )


def _write_document(
    result: DocResult,
    output_root: Path,
    rel_key: str,
    backend: Backend,
    index: RootIndex,
    fingerprint: str,
) -> tuple[DocMetadata, Path | None]:
    """Write markdown (only when pages succeeded) + BOTH metadata levels for one document.

    Failed documents write NO ``.md`` placeholder (no ``*[OCR Failed]*``); both
    metadata levels record ``status="failed"`` with ``output_path=""`` and
    ``pages=0``. Partial documents preserve all succeeded pages on disk under
    their true 1-indexed ``## Page N`` headers without placeholders for failed
    pages.
    """
    doc_dir = doc_dir_for(output_root, rel_key)
    doc_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = markdown_path_for(doc_dir, rel_key)

    if result.status is Status.FAILED:
        if markdown_path.exists():
            markdown_path.unlink()
        written_md: Path | None = None
    else:
        body = assemble_pages(result.pages, page_numbers=result.page_numbers or None)
        markdown_path.write_text(body, encoding="utf-8")
        written_md = markdown_path

    meta = _build_doc_metadata(result, written_md, output_root, backend, fingerprint)
    write_doc_metadata(doc_dir, rel_key, meta)
    _try_write_pages_sidecar(doc_dir, result.pages_sidecar)
    index.record(rel_key, meta)
    return meta, written_md


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def process(
    source: Path,
    backend: Backend,
    params: InferenceParams,
    dpi: int,
    output_dir: Path | None = None,
    reprocess: bool = False,
) -> RunOutcome:
    """Process an input (file or directory of documents/images) through the contract.

    ``source`` may be a single ``.pdf``, a single image file, or a directory
    (e.g., ``socr``'s rendered ``page_0001.png`` ... directory, or a nested tree
    of PDFs/images). Output goes to ``resolve_output_root(source, output_dir)`` —
    default ``<input-parent>/ocr/``; ``-o`` overrides; never required.

    Returns a :class:`RunOutcome` whose ``exit_code`` is nonzero if any
    document/page failed (uniform across single-file and batch).
    """
    output_root = resolve_output_root(source, output_dir)
    documents = _discover_documents(source, output_root)
    if not documents:
        raise ValueError(f"no documents found at {source}")

    output_root.mkdir(parents=True, exist_ok=True)
    scan_root = source.parent if source.is_file() else source
    index = RootIndex(output_root)
    fingerprint = _run_fingerprint(backend, dpi, params)

    outcome = RunOutcome()
    for doc in documents:
        rel_key = relative_key(doc, scan_root)
        checksum = safe_checksum(doc)
        if checksum is None:
            logger.error("Error processing %s: input unreadable (checksum failed)", rel_key)
            result = DocResult(source=doc, pages=[], error="input unreadable (checksum failed)")
            meta, _ = _write_document(result, output_root, rel_key, backend, index, fingerprint)
            outcome.add(
                meta.status,
                detail=f"{rel_key}: {meta.error}",
                output_path=None,
            )
            continue

        if not reprocess and index.is_completed(rel_key, checksum, fingerprint=fingerprint):
            logger.info("skip %s (already completed; use --reprocess)", rel_key)
            skip_md = markdown_path_for(doc_dir_for(output_root, rel_key), rel_key)
            outcome.add(
                Status.COMPLETED,
                output_path=str(skip_md) if skip_md.exists() else None,
            )
            continue

        result = _ocr_one_document(doc, backend, params, dpi, rel_key=rel_key)
        meta, markdown_path = _write_document(
            result, output_root, rel_key, backend, index, fingerprint
        )
        detail = None
        if meta.status is not Status.COMPLETED:
            detail = f"{rel_key}: {meta.error}" if meta.error else rel_key
        outcome.add(
            meta.status,
            detail=detail,
            output_path=str(markdown_path) if markdown_path is not None else None,
        )

    return outcome


def _discover_documents(source: Path, output_root: Path) -> list[Path]:
    """Discover supported PDF/image inputs under ``source``, excluding ``output_root``."""
    if source.is_file():
        if source.suffix.lower() not in _SUPPORTED_SUFFIXES:
            raise ValueError(f"unsupported input: {source} (expected a .pdf or image file)")
        if is_within_output_root(source, output_root):
            return []
        return [source]
    if source.is_dir():
        if is_within_output_root(source, output_root):
            return []
        return list(iter_input_files(source, output_root, _SUPPORTED_SUFFIXES))
    return []

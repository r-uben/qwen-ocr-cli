"""qwen-ocr CLI — Click group matching the socr engine contract.

    qwen-ocr process <path-or-dir> [-o <out>] [--backend auto|ollama|vllm|api]
                     [--prefer cost|quality|speed] [--model M] [--dpi N]
                     [--min-pixels N] [--max-pixels N] [--max-output-tokens N]
                     [--thinking/--no-thinking]
                     [--save-raw DIR] [--message-order text-first|image-first]
                     [-w N] [-q] [-v|--verbose] [--reprocess]
    qwen-ocr backends
    qwen-ocr --version

Output goes to ``<input-parent>/ocr/`` by default (``-o`` overrides; never
required), and is written through the shared ``ocr-output-contract`` package so
qwen's output is byte-structure-identical to the rest of the engine family.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click

from qwen_ocr import __version__, config
from qwen_ocr.backends.base import known_env_secrets, redact_credentials
from qwen_ocr.backends.select import make_backend, probe_all, resolve_backend
from qwen_ocr.config import InferenceParams
from qwen_ocr.processor import process


@click.group()
@click.version_option(__version__, prog_name="qwen-ocr")
def main() -> None:
    """OCR via Qwen-VL with smart backend selection."""


@main.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o",
    "--output",
    "--output-dir",
    "output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output root (default: <input-parent>/ocr/). Writes <stem>/<stem>.md per document.",
)
@click.option(
    "--backend",
    type=click.Choice(["auto", "ollama", "vllm", "api"]),
    default="auto",
    show_default=True,
    help="OCR backend, or auto-select.",
)
@click.option(
    "--prefer",
    type=click.Choice(["cost", "quality", "speed"]),
    default="cost",
    show_default=True,
    help="Auto-select bias (backend=auto only).",
)
@click.option(
    "--model",
    default=None,
    help="Override the backend model (default local: qwen3-vl:30b-a3b-instruct).",
)
@click.option(
    "--dpi",
    type=int,
    default=config.DEFAULT_DPI,
    show_default=True,
    help="Render DPI for PDF pages.",
)
@click.option(
    "-w",
    "--workers",
    type=int,
    default=1,
    help="Accepted for socr compatibility; currently a no-op (pages OCR sequentially).",
)
@click.option(
    "--min-pixels",
    type=int,
    default=config.MIN_PIXELS,
    show_default=True,
    help="Lower bound of the input pixel budget (Qwen OCR cookbook: 512*32*32).",
)
@click.option(
    "--max-pixels",
    type=int,
    default=config.MAX_PIXELS,
    show_default=True,
    help="Upper bound of the input pixel budget (cookbook: 2048*32*32 ~ 2.1 MP). "
    "Raise deliberately for dense tables.",
)
@click.option(
    "--max-output-tokens",
    type=int,
    default=config.MAX_OUTPUT_TOKENS,
    show_default=True,
    help="Completion token budget per page (env: QWEN_OCR_MAX_OUTPUT_TOKENS).",
)
@click.option(
    "--thinking/--no-thinking",
    "thinking",
    default=config.ENABLE_THINKING,
    show_default=True,
    help="Let hybrid-thinking models reason before answering. Off for OCR: their "
    "reasoning leaks into the transcription as body text (issue #4).",
)
@click.option("--reprocess", is_flag=True, help="Re-OCR documents already recorded completed.")
@click.option("-q", "--quiet", is_flag=True, help="Suppress progress; emit output paths only.")
@click.option("-v", "--verbose", is_flag=True, help="Verbose logging.")
@click.option(
    "--save-raw",
    "save_raw",
    type=click.Path(path_type=Path),
    default=None,
    help="Directory to write raw model output per page (before cleanup).",
)
@click.option(
    "--message-order",
    type=click.Choice(["text-first", "image-first"]),
    default=config.DEFAULT_MESSAGE_ORDER,
    show_default=True,
    help="Order of image vs prompt in the vision chat message (A/B).",
)
def process_cmd(
    source,
    output,
    backend,
    prefer,
    model,
    dpi,
    workers,
    min_pixels,
    max_pixels,
    max_output_tokens,
    thinking,
    reprocess,
    quiet,
    verbose,
    save_raw,
    message_order,
):
    """Process a PDF (or a directory of page images / a tree of PDFs)."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        engine = (
            resolve_backend(prefer, model=model)
            if backend == "auto"
            else make_backend(backend, model=model)
        )
    except (RuntimeError, ValueError) as exc:
        raise click.ClickException(redact_credentials(str(exc), known_env_secrets())) from exc

    if backend != "auto":
        avail = engine.availability()
        if not avail.ok:
            reason = redact_credentials(avail.reason, known_env_secrets())
            raise click.ClickException(f"backend '{backend}' unavailable: {reason}")

    if min_pixels > max_pixels:
        raise click.ClickException(
            f"--min-pixels ({min_pixels}) exceeds --max-pixels ({max_pixels})"
        )
    params = InferenceParams(
        enable_thinking=thinking,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        max_output_tokens=max_output_tokens,
        message_order=message_order,
        save_raw_dir=save_raw,
    )
    try:
        outcome = process(
            Path(source),
            engine,
            params,
            dpi,
            output_dir=Path(output) if output else None,
            reprocess=reprocess,
        )
    except ValueError as exc:
        raise click.ClickException(redact_credentials(str(exc), known_env_secrets())) from exc

    total = outcome.completed + outcome.failed + outcome.partial
    if quiet:
        # Scripting contract: one output .md path per line on stdout.
        for path in outcome.outputs:
            click.echo(path)
    else:
        click.echo(
            f"qwen-ocr: backend={engine.name} dpi={dpi} "
            f"pixels={min_pixels}-{max_pixels} thinking={'on' if thinking else 'off'}"
        )
        click.echo(f"  {outcome.completed}/{total} document(s) completed")

    # Failure diagnostics ALWAYS go to stderr, even under -q: socr reads stderr on
    # a nonzero exit, and a quiet scripting user still needs to know what failed.
    # stdout stays clean (paths only) under -q.
    if outcome.has_failures:
        summary = redact_credentials("; ".join(outcome.failures), known_env_secrets())
        click.echo(
            f"qwen-ocr: {outcome.failed} failed, {outcome.partial} partial: {summary}",
            err=True,
        )

    # Uniform exit policy (canon SYS-02): nonzero if any document/page failed.
    if outcome.exit_code != 0:
        sys.exit(outcome.exit_code)


# socr's BaseEngine calls the subcommand `process`; expose it under that name.
main.add_command(process_cmd, name="process")


@main.command()
def backends() -> None:
    """Show which backends are live."""
    for name, avail in probe_all().items():
        mark = "[+]" if avail.ok else "[x]"
        detail = "" if avail.ok else f"  — {avail.reason}"
        click.echo(f"  {mark} {name}{detail}")


if __name__ == "__main__":
    main()

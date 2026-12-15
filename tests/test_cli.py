"""CLI surface — version, backends listing, process wiring (backend mocked)."""

from __future__ import annotations

import fitz
from click.testing import CliRunner

from qwen_ocr import cli
from qwen_ocr.backends.base import Availability, Backend
from tests.ocr_helpers import fake_ocr_result


class FakeBackend(Backend):
    name = "fake"

    def __init__(self, text="ocr text"):
        self.text = text

    def availability(self):
        return Availability(True)

    def _endpoint(self):
        return ("http://x/v1", None, "fake-model")

    def ocr_image(self, image_path, params):
        return fake_ocr_result(self.text, model="fake-model")


def _make_pdf(path, pages=1):
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"page {i + 1}")
    doc.save(path)
    doc.close()


def test_version():
    res = CliRunner().invoke(cli.main, ["--version"])
    assert res.exit_code == 0
    assert "qwen-ocr" in res.output


def test_process_subcommand_listed():
    res = CliRunner().invoke(cli.main, ["--help"])
    assert "process" in res.output
    assert "backends" in res.output


def test_backends_listing(monkeypatch):
    monkeypatch.setattr(
        cli,
        "probe_all",
        lambda: {"ollama": Availability(True), "api": Availability(False, "no key")},
    )
    res = CliRunner().invoke(cli.main, ["backends"])
    assert res.exit_code == 0
    assert "[+] ollama" in res.output
    assert "[x] api" in res.output and "no key" in res.output


def test_process_writes_canonical_output(monkeypatch, tmp_path):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, pages=2)
    out = tmp_path / "out"

    monkeypatch.setattr(cli, "make_backend", lambda name, model=None: FakeBackend())

    res = CliRunner().invoke(cli.main, ["process", str(pdf), "-o", str(out), "--backend", "ollama"])
    assert res.exit_code == 0, res.output
    body = (out / "doc" / "doc.md").read_text()
    assert "## Page 1" in body and "## Page 2" in body


def test_max_output_tokens_flag_threads_through(monkeypatch, tmp_path):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf)
    seen = {}

    class Recording(FakeBackend):
        def ocr_image(self, image_path, params):
            seen["max_output_tokens"] = params.max_output_tokens
            return fake_ocr_result(self.text, model="fake-model")

    monkeypatch.setattr(cli, "make_backend", lambda name, model=None: Recording())
    res = CliRunner().invoke(
        cli.main,
        [
            "process",
            str(pdf),
            "-o",
            str(tmp_path / "out"),
            "--backend",
            "ollama",
            "--max-output-tokens",
            "16384",
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["max_output_tokens"] == 16384


def test_pixel_budget_is_reported_and_flags_thread_through(monkeypatch, tmp_path):
    # Issue #5: the resolved budget must be visible, not implicit in a server default.
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf)
    seen = {}

    class Recording(FakeBackend):
        def ocr_image(self, image_path, params):
            seen["min"] = params.min_pixels
            seen["max"] = params.max_pixels
            return fake_ocr_result(self.text, model="fake-model")

    monkeypatch.setattr(cli, "make_backend", lambda name, model=None: Recording())
    res = CliRunner().invoke(
        cli.main,
        [
            "process",
            str(pdf),
            "-o",
            str(tmp_path / "out"),
            "--backend",
            "ollama",
            "--max-pixels",
            "4194304",
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["max"] == 4194304
    assert "pixels=" in res.output


def test_inverted_pixel_budget_is_rejected(monkeypatch, tmp_path):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf)
    monkeypatch.setattr(cli, "make_backend", lambda name, model=None: FakeBackend())
    res = CliRunner().invoke(
        cli.main,
        ["process", str(pdf), "--backend", "ollama", "--min-pixels", "999999999"],
    )
    assert res.exit_code != 0
    assert "min-pixels" in res.output


def test_output_not_required_defaults_to_input_parent_ocr(monkeypatch, tmp_path):
    # -o is NOT required (fixes qwen's "-o required" divergence).
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, pages=1)

    monkeypatch.setattr(cli, "make_backend", lambda name, model=None: FakeBackend())

    res = CliRunner().invoke(cli.main, ["process", str(pdf), "--backend", "ollama"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "ocr" / "doc" / "doc.md").exists()


def test_quiet_emits_output_paths(monkeypatch, tmp_path):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, pages=1)
    out = tmp_path / "out"

    monkeypatch.setattr(cli, "make_backend", lambda name, model=None: FakeBackend())

    res = CliRunner().invoke(
        cli.main, ["process", str(pdf), "-o", str(out), "--backend", "ollama", "-q"]
    )
    assert res.exit_code == 0, res.output
    assert str(out / "doc" / "doc.md") in res.output


def test_quiet_failure_diagnostics_go_to_stderr(monkeypatch, tmp_path):
    # Under -q, failure diagnostics must still reach stderr (socr reads stderr on
    # a nonzero exit); stdout stays clean (paths only).
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, pages=1)
    out = tmp_path / "out"

    monkeypatch.setattr(cli, "make_backend", lambda name, model=None: FakeBackend(text=""))

    res = CliRunner().invoke(
        cli.main, ["process", str(pdf), "-o", str(out), "--backend", "ollama", "-q"]
    )
    assert res.exit_code != 0
    assert "failed" in res.stderr  # the failure summary reached stderr under -q
    assert "failed" not in res.stdout  # stdout stays clean for scripting


def test_empty_response_exits_nonzero(monkeypatch, tmp_path):
    # QWEN-02 at the CLI boundary: an empty page → nonzero exit.
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, pages=1)
    out = tmp_path / "out"

    monkeypatch.setattr(cli, "make_backend", lambda name, model=None: FakeBackend(text=""))

    res = CliRunner().invoke(cli.main, ["process", str(pdf), "-o", str(out), "--backend", "ollama"])
    assert res.exit_code != 0


def test_explicit_backend_unavailable_errors(monkeypatch, tmp_path):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, pages=1)

    class Dead(FakeBackend):
        def availability(self):
            return Availability(False, "server down")

    monkeypatch.setattr(cli, "make_backend", lambda name, model=None: Dead())
    res = CliRunner().invoke(
        cli.main, ["process", str(pdf), "-o", str(tmp_path / "o"), "--backend", "vllm"]
    )
    assert res.exit_code != 0
    assert "server down" in res.output


def test_verbose_short_flag_and_output_dir_alias(monkeypatch, tmp_path):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, pages=1)
    out = tmp_path / "out"

    monkeypatch.setattr(cli, "make_backend", lambda name, model=None: FakeBackend())
    res = CliRunner().invoke(
        cli.main,
        ["process", str(pdf), "--output-dir", str(out), "--backend", "ollama", "-v"],
    )
    assert res.exit_code == 0, res.output
    assert (out / "doc" / "doc.md").exists()


def test_image_dir_cli_writes_per_page_canonical_files(monkeypatch, tmp_path):
    from PIL import Image

    imgs = tmp_path / "images"
    imgs.mkdir()
    Image.new("RGB", (40, 40), "white").save(imgs / "page_0001.png")
    Image.new("RGB", (40, 40), "white").save(imgs / "page_0002.png")
    out = tmp_path / "out"

    monkeypatch.setattr(cli, "make_backend", lambda name, model=None: FakeBackend())
    res = CliRunner().invoke(
        cli.main,
        ["process", str(imgs), "-o", str(out), "--backend", "ollama", "--reprocess"],
    )
    assert res.exit_code == 0, res.output
    assert (out / "page_0001_png" / "page_0001.md").exists()
    assert (out / "page_0002_png" / "page_0002.md").exists()


def test_stderr_last_line_has_actionable_error_and_redacts_secrets(monkeypatch, tmp_path):
    import httpx

    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, pages=1)
    out = tmp_path / "out"
    secret = "sk-super-secret-dashscope-key"
    monkeypatch.setenv("DASHSCOPE_API_KEY", secret)

    class Failing(FakeBackend):
        def ocr_image(self, image_path, params):
            req = httpx.Request("POST", "https://api.example/v1/chat/completions")
            resp = httpx.Response(502, text=f"upstream bad gateway token={secret}", request=req)
            raise httpx.HTTPStatusError(
                f"HTTP 502 from https://api.example/v1/chat/completions: {resp.text}",
                request=req,
                response=resp,
            )

    monkeypatch.setattr(cli, "make_backend", lambda name, model=None: Failing())
    res = CliRunner().invoke(
        cli.main, ["process", str(pdf), "-o", str(out), "--backend", "ollama", "-q"]
    )
    assert res.exit_code != 0
    assert res.stdout == ""
    last_line = res.stderr.strip().splitlines()[-1]
    assert "HTTP 502" in last_line
    assert secret not in res.stderr
    assert secret not in res.stdout


def test_stderr_last_line_reports_finish_reason_on_truncation(monkeypatch, tmp_path):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, pages=1)
    out = tmp_path / "out"

    class Truncated(FakeBackend):
        def ocr_image(self, image_path, params):
            return fake_ocr_result("partial", finish_reason="length")

    monkeypatch.setattr(cli, "make_backend", lambda name, model=None: Truncated())
    res = CliRunner().invoke(
        cli.main, ["process", str(pdf), "-o", str(out), "--backend", "ollama", "-q"]
    )
    assert res.exit_code != 0
    last_line = res.stderr.strip().splitlines()[-1]
    assert "finish_reason=length" in last_line

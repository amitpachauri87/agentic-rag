"""Browser E2E tests: upload documents and chat through the real UI."""

from __future__ import annotations

import pytest
from playwright.sync_api import Page, expect

from tests.e2e.conftest import FailingLLM

pytestmark = pytest.mark.e2e


PASSWORD = "correct-horse-1"


def sign_in(page: Page, url: str, email: str = "ana@example.com"):
    """Register through the real login page and land on the chat page."""
    page.goto(url)
    expect(page).to_have_url(f"{url}/login")
    page.get_by_test_id("tab-register").click()
    page.get_by_test_id("email").fill(email)
    page.get_by_test_id("password").fill(PASSWORD)
    page.get_by_test_id("confirm").fill(PASSWORD)
    page.get_by_test_id("auth-submit").click()
    expect(page).to_have_url(f"{url}/")
    expect(page.get_by_test_id("user-email")).to_have_text(email)


def upload(page: Page, *paths):
    page.get_by_test_id("file-input").set_input_files([str(p) for p in paths])
    expect(page.get_by_test_id("upload-status")).to_contain_text("Added", timeout=15_000)


def ask(page: Page, question: str):
    page.get_by_test_id("question").fill(question)
    page.get_by_test_id("question").press("Enter")


def test_page_loads_with_empty_knowledge_base(page: Page, live_url):
    sign_in(page, live_url)
    expect(page).to_have_title("Agentic RAG")
    expect(page.get_by_test_id("file-list")).to_contain_text("No documents yet")
    expect(page.get_by_test_id("config")).to_contain_text("LLM:")


def test_upload_pdf_docx_txt_and_list_them(page: Page, live_url, sample_dir):
    sign_in(page, live_url)
    upload(
        page,
        sample_dir / "notes.txt",
        sample_dir / "falcon.docx",
        sample_dir / "policy.pdf",
    )
    expect(page.get_by_test_id("upload-status")).to_contain_text("Added 3 file(s)")
    files = page.get_by_test_id("file-list")
    for name in ("notes.txt", "falcon.docx", "policy.pdf"):
        expect(files).to_contain_text(name)
    expect(page.get_by_test_id("chunk-count")).to_contain_text("chunks")


def test_question_uses_retrieval_and_shows_sources(page: Page, live_url, sample_dir):
    sign_in(page, live_url)
    upload(page, sample_dir / "notes.txt", sample_dir / "policy.pdf")
    ask(page, "How many vacation days do employees receive?")

    answer = page.get_by_test_id("answer").last
    expect(answer).to_contain_text("25 vacation days", timeout=15_000)
    expect(answer).to_contain_text("[1]")
    expect(answer.get_by_test_id("trace")).to_contain_text("Searched:")
    answer.get_by_text("Sources").click()
    expect(answer.get_by_test_id("source").first).to_contain_text("policy.pdf")


def test_greeting_answered_without_search(page: Page, live_url):
    sign_in(page, live_url)
    ask(page, "Hi there")
    answer = page.get_by_test_id("answer").last
    expect(answer).to_contain_text("Hello!")
    expect(answer.get_by_test_id("trace")).to_contain_text("no search needed")
    expect(answer.get_by_test_id("model")).to_contain_text("Model:")


def test_multi_turn_conversation(page: Page, live_url, sample_dir):
    sign_in(page, live_url)
    upload(page, sample_dir / "falcon.docx")
    ask(page, "hello")
    expect(page.get_by_test_id("answer")).to_have_count(1)
    ask(page, "When did Project Falcon launch?")
    expect(page.get_by_test_id("answer")).to_have_count(2, timeout=15_000)
    expect(page.get_by_test_id("answer").last).to_contain_text("March 2024")


def test_unsupported_upload_shows_error(page: Page, live_url, sample_dir):
    sign_in(page, live_url)
    page.get_by_test_id("file-input").set_input_files(str(sample_dir / "ignored.xyz"))
    status = page.get_by_test_id("upload-status")
    expect(status).to_contain_text("Unsupported file type")


def test_llm_failure_is_shown_to_user(page: Page, make_server):
    sign_in(page, make_server(llm=FailingLLM()))
    ask(page, "anything")
    expect(page.get_by_test_id("error")).to_contain_text("Incorrect API key")


def test_reupload_same_file_does_not_duplicate(page: Page, live_url, sample_dir):
    sign_in(page, live_url)
    upload(page, sample_dir / "notes.txt")
    first = page.get_by_test_id("chunk-count").text_content()
    page.get_by_test_id("upload-status").evaluate("el => el.textContent = ''")
    upload(page, sample_dir / "notes.txt")
    expect(page.get_by_test_id("chunk-count")).to_have_text(first)
    expect(page.get_by_test_id("file-list").locator("li")).to_have_count(1)


def test_answer_renders_bold_but_never_html(page: Page, make_server):
    from tests.conftest import chat_response

    class MarkdownLLM:
        def __init__(self):
            from types import SimpleNamespace

            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **_):
            return chat_response("Formats: **PDF** and <img src=x onerror=alert(1)>")

    sign_in(page, make_server(llm=MarkdownLLM()))
    ask(page, "hello")
    answer = page.get_by_test_id("answer").last
    expect(answer.locator("strong")).to_have_text("PDF")
    expect(answer.locator("img")).to_have_count(0)
    expect(answer).to_contain_text("<img src=x")


def test_suggestion_asks_and_new_chat_resets(page: Page, live_url):
    sign_in(page, live_url)
    expect(page.get_by_test_id("welcome")).to_be_visible()
    page.get_by_test_id("suggestions").get_by_role("button").first.click()
    expect(page.get_by_test_id("answer")).to_have_count(1, timeout=15_000)
    expect(page.get_by_test_id("welcome")).to_have_count(0)

    page.get_by_test_id("new-chat").click()
    expect(page.get_by_test_id("answer")).to_have_count(0)
    expect(page.get_by_test_id("welcome")).to_be_visible()


def test_citations_are_highlighted(page: Page, live_url, sample_dir):
    sign_in(page, live_url)
    upload(page, sample_dir / "policy.pdf")
    ask(page, "How many vacation days do employees receive?")
    answer = page.get_by_test_id("answer").last
    expect(answer.locator(".cite").first).to_have_text("[1]", timeout=15_000)

"""Browser E2E tests for login, registration, logout and per-user documents."""

from __future__ import annotations

import pytest
from playwright.sync_api import Browser, Page, expect

from tests.conftest import FakeAuth
from tests.e2e.test_browser import PASSWORD, sign_in, upload

pytestmark = pytest.mark.e2e


def test_chat_page_redirects_to_login(page: Page, live_url):
    page.goto(live_url)
    expect(page).to_have_url(f"{live_url}/login")
    expect(page.get_by_test_id("auth-submit")).to_have_text("Log in")


def test_register_then_logout_then_login(page: Page, live_url):
    sign_in(page, live_url)
    page.get_by_test_id("logout").click()
    expect(page).to_have_url(f"{live_url}/login")
    page.goto(live_url)  # session is gone
    expect(page).to_have_url(f"{live_url}/login")

    page.get_by_test_id("email").fill("ana@example.com")
    page.get_by_test_id("password").fill(PASSWORD)
    page.get_by_test_id("auth-submit").click()
    expect(page).to_have_url(f"{live_url}/")
    expect(page.get_by_test_id("user-email")).to_have_text("ana@example.com")


def test_wrong_password_shows_error(page: Page, live_url):
    sign_in(page, live_url)
    page.get_by_test_id("logout").click()
    page.get_by_test_id("email").fill("ana@example.com")
    page.get_by_test_id("password").fill("not-the-password")
    page.get_by_test_id("auth-submit").click()
    expect(page.get_by_test_id("auth-message")).to_contain_text("Invalid login credentials")
    expect(page).to_have_url(f"{live_url}/login")


def test_registration_form_validation(page: Page, live_url):
    page.goto(f"{live_url}/login")
    page.get_by_test_id("tab-register").click()
    page.get_by_test_id("email").fill("ana@example.com")
    page.get_by_test_id("password").fill("short")
    page.get_by_test_id("confirm").fill("short")
    page.get_by_test_id("auth-submit").click()
    expect(page.get_by_test_id("auth-message")).to_contain_text("at least 8 characters")
    page.get_by_test_id("password").fill(PASSWORD)
    page.get_by_test_id("confirm").fill(PASSWORD + "x")
    page.get_by_test_id("auth-submit").click()
    expect(page.get_by_test_id("auth-message")).to_contain_text("do not match")


def test_duplicate_registration_shows_error(page: Page, browser: Browser, live_url):
    sign_in(page, live_url)
    other = browser.new_context().new_page()
    other.goto(f"{live_url}/login?mode=register")
    other.get_by_test_id("email").fill("ana@example.com")
    other.get_by_test_id("password").fill(PASSWORD)
    other.get_by_test_id("confirm").fill(PASSWORD)
    other.get_by_test_id("auth-submit").click()
    expect(other.get_by_test_id("auth-message")).to_contain_text("already registered")


def test_email_confirmation_message(page: Page, make_server):
    url = make_server(auth=FakeAuth(confirm_email=True))
    page.goto(f"{url}/login?mode=register")
    page.get_by_test_id("email").fill("ana@example.com")
    page.get_by_test_id("password").fill(PASSWORD)
    page.get_by_test_id("confirm").fill(PASSWORD)
    page.get_by_test_id("auth-submit").click()
    expect(page.get_by_test_id("auth-message")).to_contain_text("Check your email")
    expect(page.get_by_test_id("auth-submit")).to_have_text("Log in")


def test_each_user_sees_only_their_documents(page: Page, browser: Browser, live_url, sample_dir):
    sign_in(page, live_url, "ana@example.com")
    upload(page, sample_dir / "policy.pdf")
    expect(page.get_by_test_id("file-list")).to_contain_text("policy.pdf")

    bob = browser.new_context().new_page()
    sign_in(bob, live_url, "bob@example.com")
    expect(bob.get_by_test_id("file-list")).to_contain_text("No documents yet")

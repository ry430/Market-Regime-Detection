"""Tests for api/auth.py -- the API-key protection logic. Deliberately does
not require fastapi to be installed, since auth.py has no dependency on it
(see its module docstring for why that split matters)."""
import pytest

from api.auth import check_api_key, is_auth_enabled


@pytest.fixture
def no_key_configured(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)


@pytest.fixture
def key_configured(monkeypatch):
    monkeypatch.setenv("API_KEY", "topsecret123")


def test_auth_disabled_when_no_key_configured(no_key_configured):
    assert is_auth_enabled() is False


def test_auth_enabled_when_key_configured(key_configured):
    assert is_auth_enabled() is True


def test_open_access_when_no_key_configured_regardless_of_provided_value(no_key_configured):
    assert check_api_key(None) is True
    assert check_api_key("") is True
    assert check_api_key("anything") is True


def test_correct_key_accepted(key_configured):
    assert check_api_key("topsecret123") is True


def test_wrong_key_rejected(key_configured):
    assert check_api_key("wrongkey") is False


def test_missing_key_rejected_when_configured(key_configured):
    assert check_api_key(None) is False
    assert check_api_key("") is False


def test_key_comparison_is_case_sensitive(key_configured):
    assert check_api_key("TOPSECRET123") is False


def test_configured_key_whitespace_is_trimmed(monkeypatch):
    monkeypatch.setenv("API_KEY", "  topsecret123  ")
    assert check_api_key("topsecret123") is True


def test_provided_key_whitespace_is_not_trimmed(key_configured):
    # only the configured (server-side) value is trimmed of accidental paste
    # whitespace -- a provided key with stray whitespace should NOT silently match.
    assert check_api_key(" topsecret123 ") is False


def test_similar_but_not_equal_keys_rejected(key_configured):
    assert check_api_key("topsecret1234") is False
    assert check_api_key("topsecret12") is False

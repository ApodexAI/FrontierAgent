"""OpenDesign Go registry entry: preset URL, key env var, and secret-free metadata."""

from __future__ import annotations

import apodex.onboarding as onboarding
from apodex.userenv import FORWARDED_RUNTIME_VARS
from frontier_agent.infra.providers import load_providers, provider_metadata, resolve_provider


def test_opendesign_go_is_registered_openai_compat_with_preset_url(monkeypatch) -> None:
    monkeypatch.delenv("OPENDESIGN_GO_API_KEY", raising=False)
    monkeypatch.delenv("OPENDESIGN_GO_BASE_URL", raising=False)
    providers = load_providers(refresh=True)
    assert "opendesign_go" in providers
    entry = providers["opendesign_go"]
    assert entry["type"] == "openai_compat"
    assert entry["base_url"] == "https://amr-link.open-design.ai/v1"
    # The key expands to empty when unset; the value itself is never asserted.
    assert entry.get("api_key") in ("", None)


def test_opendesign_go_base_url_can_be_overridden_via_env(monkeypatch) -> None:
    monkeypatch.setenv("OPENDESIGN_GO_BASE_URL", "https://custom.example/v1")
    load_providers(refresh=True)
    entry = resolve_provider("opendesign_go")
    assert entry["type"] == "openai_compat"
    assert entry["base_url"] == "https://custom.example/v1"


def test_opendesign_go_metadata_names_env_vars_not_secret(monkeypatch) -> None:
    monkeypatch.setenv("OPENDESIGN_GO_API_KEY", "fixture-opendesign-go-key-should-not-appear")
    meta = provider_metadata("opendesign_go")
    assert meta.name == "opendesign_go"
    assert meta.provider_type == "openai_compat"
    assert meta.api_key_env == "OPENDESIGN_GO_API_KEY"
    assert meta.base_url_env == "OPENDESIGN_GO_BASE_URL"
    assert "fixture-opendesign-go-key-should-not-appear" not in repr(meta)


def test_onboarding_and_userenv_list_opendesign_go_vars() -> None:
    assert "OPENDESIGN_GO_API_KEY" in onboarding._KEY_VARS
    assert "OPENDESIGN_GO_API_KEY" in FORWARDED_RUNTIME_VARS
    assert "OPENDESIGN_GO_BASE_URL" in FORWARDED_RUNTIME_VARS

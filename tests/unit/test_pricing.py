"""Tests for identark.pricing module."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

import identark.pricing as pricing_module
from identark.pricing import (
    estimate_cost,
    get_pricing,
    list_known_models,
    reset_pricing_table,
    set_pricing_table,
)

# Pristine snapshot taken at module import time — before any test runs.
# Restoring a per-test snapshot instead would preserve whatever state an
# earlier test file left behind (e.g. integration tests that initialise the
# pricing table through DirectGateway), which breaks the tests below that
# rely on _initialize() re-running against a monkeypatched home directory.
_PRISTINE_STATE = (
    pricing_module._pricing_table.copy(),
    pricing_module._base_table.copy(),
    pricing_module._initialized,
)


@pytest.fixture(autouse=True)
def _restore_pricing_state() -> Iterator[None]:
    """Restore the pristine module-level pricing state after each test."""
    yield
    (
        pricing_module._pricing_table,
        pricing_module._base_table,
        pricing_module._initialized,
    ) = (
        _PRISTINE_STATE[0].copy(),
        _PRISTINE_STATE[1].copy(),
        _PRISTINE_STATE[2],
    )


class TestPricing:
    """Test pricing estimation functions."""

    def test_known_model_pricing(self) -> None:
        """Known models return expected pricing structure."""
        pricing = get_pricing("gpt-4o")
        assert pricing is not None
        assert "input" in pricing
        assert "output" in pricing
        assert pricing["input"] == 2.50
        assert pricing["output"] == 10.00

    def test_unknown_model_returns_none(self) -> None:
        """Unknown models return None."""
        pricing = get_pricing("unknown-model-xyz")
        assert pricing is None

    def test_estimate_cost_known_model(self) -> None:
        """Cost estimation works for known models."""
        # gpt-4o: $2.50/1M input, $10.00/1M output
        cost = estimate_cost("gpt-4o", input_tokens=1000, output_tokens=500)
        expected = (1000 * 2.50 + 500 * 10.00) / 1_000_000
        assert abs(cost - expected) < 0.000001

    def test_estimate_cost_local_provider(self) -> None:
        """Local provider always returns zero cost."""
        cost = estimate_cost(
            "any-model",
            input_tokens=1000000,
            output_tokens=1000000,
            provider="local",
        )
        assert cost == 0.0

    def test_estimate_cost_unknown_model_fallback(self) -> None:
        """Unknown models use fallback pricing."""
        cost = estimate_cost("unknown-model", input_tokens=1000, output_tokens=500)
        # Fallback is $10/1M tokens
        expected = (1000 + 500) * 0.000_010
        assert abs(cost - expected) < 0.000001

    def test_list_known_models(self) -> None:
        """List of known models includes expected entries."""
        models = list_known_models()
        assert "gpt-4o" in models
        assert "gpt-4o-mini" in models
        assert "claude-3-5-sonnet-20241022" in models
        assert "mistral-large-latest" in models

    def test_set_pricing_table_override(self) -> None:
        """Custom pricing table overrides defaults."""
        set_pricing_table({"custom-model": {"input": 1.0, "output": 2.0}})
        pricing = get_pricing("custom-model")
        assert pricing is not None
        assert pricing["input"] == 1.0
        assert pricing["output"] == 2.0

        # Original models still available
        assert get_pricing("gpt-4o") is not None

    def test_anthropic_pricing(self) -> None:
        """Anthropic models have correct pricing."""
        pricing = get_pricing("claude-3-5-sonnet-20241022")
        assert pricing is not None
        assert pricing["input"] == 3.00
        assert pricing["output"] == 15.00

    def test_gemini_4_pricing(self) -> None:
        """Gemini 4 models are bundled at their December 2026 rates."""
        expected = {
            "gemini-4-carbon": (4.00, 20.00),
            "gemini-4-argon": (4.00, 20.00),
            "gemini-4-neon": (3.00, 15.00),
            "gemini-4-hydrogen": (1.50, 7.50),
        }
        for model, (input_rate, output_rate) in expected.items():
            pricing = get_pricing(model)
            assert pricing is not None, model
            assert pricing["input"] == input_rate
            assert pricing["output"] == output_rate

    def test_mistral_pricing(self) -> None:
        """Mistral models have correct pricing."""
        pricing = get_pricing("mistral-large-latest")
        assert pricing is not None
        assert pricing["input"] == 2.00
        assert pricing["output"] == 6.00

    def test_two_set_calls_add_up(self) -> None:
        """A second call keeps the first call's overrides."""
        set_pricing_table({"model-a": {"input": 1.0, "output": 2.0}})
        set_pricing_table({"model-b": {"input": 3.0, "output": 4.0}})

        assert get_pricing("model-a") == {"input": 1.0, "output": 2.0}
        assert get_pricing("model-b") == {"input": 3.0, "output": 4.0}

        # A later value for the same model wins.
        set_pricing_table({"model-a": {"input": 5.0, "output": 6.0}})
        assert get_pricing("model-a") == {"input": 5.0, "output": 6.0}

    def test_file_override_survives_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Prices loaded from ~/.identark/pricing.json survive a programmatic override."""
        home = tmp_path / "home"
        config_dir = home / ".identark"
        config_dir.mkdir(parents=True)
        (config_dir / "pricing.json").write_text(
            json.dumps({"file-model": {"input": 7.0, "output": 8.0}})
        )
        monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
        monkeypatch.delenv("IDENTARK_PRICING_URL", raising=False)

        # Force initialization with the file override in place.
        assert get_pricing("file-model") == {"input": 7.0, "output": 8.0}
        set_pricing_table({"code-model": {"input": 1.0, "output": 2.0}})

        assert get_pricing("file-model") == {"input": 7.0, "output": 8.0}
        assert get_pricing("code-model") == {"input": 1.0, "output": 2.0}

    def test_reset_restores_starting_table(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """reset_pricing_table discards programmatic overrides only."""
        home = tmp_path / "home"
        config_dir = home / ".identark"
        config_dir.mkdir(parents=True)
        (config_dir / "pricing.json").write_text(
            json.dumps({"file-model": {"input": 7.0, "output": 8.0}})
        )
        monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
        monkeypatch.delenv("IDENTARK_PRICING_URL", raising=False)

        assert get_pricing("file-model") == {"input": 7.0, "output": 8.0}
        set_pricing_table({"temp-model": {"input": 1.0, "output": 2.0}})
        assert get_pricing("temp-model") is not None

        reset_pricing_table()
        assert get_pricing("temp-model") is None
        assert get_pricing("file-model") == {"input": 7.0, "output": 8.0}
        assert get_pricing("gpt-4o") is not None

import asyncio
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.council import (
    aggregate_consensus,
    call_valid_model,
    explain_model_error,
    extract_json,
    openrouter_body,
    run_council,
    stream_council_events,
    validate_model_payload,
)
from app.main import key_state, load_dotenv
from app.schemas import DEFAULT_MODELS, MODEL_FALLBACKS


ANNOTATIONS = [
    {"type": "url_citation", "url": "https://example.com/a", "title": "A"},
    {"type": "url_citation", "url": "https://example.com/b", "title": "B"},
]


def payload(model, claims):
    return {
        "model": model,
        "raw": {"claims": claims},
        "annotations": ANNOTATIONS,
    }


def claim(topic, stance, citation="https://example.com/a", confidence=0.82, text=None, topic_key="main_answer"):
    return {
        "topic_key": topic_key,
        "topic": topic,
        "stance": stance,
        "claim": text or f"{topic} is {stance}",
        "confidence": confidence,
        "citations": [{"url": citation, "title": citation}],
    }


def assert_single_category(report, category: str, topic: str | None = None) -> None:
    buckets = {
        "strong": report.strong_consensus,
        "partial": report.partial_consensus,
        "disagreement": report.disagreements,
        "insufficient": report.insufficient_support,
    }
    for name, items in buckets.items():
        if name == category:
            assert len(items) == 1, f"expected one {category}, got {len(items)}: {items}"
            if topic is not None:
                assert items[0].topic == topic
        else:
            assert not items, f"expected empty {name}, got {len(items)}: {items}"


@pytest.mark.parametrize(
    "category,build_outputs,aggregate_kwargs,topic",
    [
        (
            "strong",
            lambda: [
                validate_model_payload(payload("model-a", [claim("cash buffer", "positive")])),
                validate_model_payload(payload("model-b", [claim("cash buffer", "positive")])),
            ],
            {},
            "cash buffer",
        ),
        (
            "partial",
            lambda: [
                validate_model_payload(payload("model-a", [claim("revenue growth", "positive", confidence=0.9)])),
                validate_model_payload(payload("model-b", [claim("revenue growth", "positive", confidence=0.85)])),
                validate_model_payload(payload("model-c", [claim("revenue growth", "neutral", confidence=0.2)])),
            ],
            {},
            "revenue growth",
        ),
        (
            "disagreement",
            lambda: [
                validate_model_payload(payload("model-a", [claim("liquidity risk", "positive", confidence=0.75)])),
                validate_model_payload(payload("model-b", [claim("liquidity risk", "negative", confidence=0.75)])),
            ],
            {},
            "liquidity risk",
        ),
        (
            "insufficient",
            lambda: [
                validate_model_payload(payload("model-a", [claim("gold income", "negative", confidence=0.8)])),
            ],
            {"expected_model_count": 2},
            "gold income",
        ),
    ],
)
def test_eval_four_category_matrix(category, build_outputs, aggregate_kwargs, topic):
    report = aggregate_consensus(build_outputs(), **aggregate_kwargs)
    assert_single_category(report, category, topic)


def test_eval_insufficient_when_peer_model_covers_different_topic_key():
    outputs = [
        validate_model_payload(payload("model-a", [claim("cash buffer", "positive")])),
        validate_model_payload(payload("model-b", [claim("fee drag", "negative", topic_key="risk")])),
    ]

    report = aggregate_consensus(outputs, expected_model_count=2)

    assert not report.strong_consensus
    assert not report.partial_consensus
    assert not report.disagreements
    assert len(report.insufficient_support) == 2
    cash = next(item for item in report.insufficient_support if item.topic == "cash buffer")
    risk = next(item for item in report.insufficient_support if item.topic == "fee drag")
    assert cash.supporting_models == ["model-a"]
    assert risk.supporting_models == ["model-b"]


def test_eval_partial_consensus_with_four_model_majority():
    outputs = [
        validate_model_payload(payload("model-a", [claim("yield curve", "positive", confidence=0.8)])),
        validate_model_payload(payload("model-b", [claim("yield curve", "positive", confidence=0.75)])),
        validate_model_payload(payload("model-c", [claim("yield curve", "positive", confidence=0.7)])),
        validate_model_payload(payload("model-d", [claim("yield curve", "negative", confidence=0.2)])),
    ]

    report = aggregate_consensus(outputs)

    assert_single_category(report, "partial", "yield curve")
    assert report.partial_consensus[0].supporting_models == ["model-a", "model-b", "model-c"]
    assert report.partial_consensus[0].conflicting_stances == {"negative": ["model-d"]}


def test_eval_disagreement_when_council_splits_evenly():
    outputs = [
        validate_model_payload(payload("model-a", [claim("rate outlook", "positive", confidence=0.8)])),
        validate_model_payload(payload("model-b", [claim("rate outlook", "positive", confidence=0.7)])),
        validate_model_payload(payload("model-c", [claim("rate outlook", "negative", confidence=0.8)])),
        validate_model_payload(payload("model-d", [claim("rate outlook", "negative", confidence=0.7)])),
    ]

    report = aggregate_consensus(outputs)

    assert_single_category(report, "disagreement", "rate outlook")
    assert set(report.disagreements[0].stances["positive"]) == {"model-a", "model-b"}
    assert set(report.disagreements[0].stances["negative"]) == {"model-c", "model-d"}


def test_eval_default_models_use_deepseek_v4_flash_pair():
    assert DEFAULT_MODELS == [
        "deepseek/deepseek-v4-flash",
        "xiaomi/mimo-v2.5",
    ]


def test_eval_mimo_has_no_secondary_fallback():
    assert MODEL_FALLBACKS == {}


def test_eval_openrouter_request_requires_structured_json_schema():
    body = openrouter_body("deepseek/deepseek-v4-flash", "What changed?")
    response_format = body["response_format"]
    schema = response_format["json_schema"]["schema"]
    claim_schema = schema["properties"]["claims"]["items"]

    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert body["provider"]["require_parameters"] is True
    assert schema["required"] == ["claims"]
    assert claim_schema["required"] == ["topic_key", "topic", "stance", "claim", "confidence", "citations"]
    assert claim_schema["properties"]["topic_key"]["enum"] == [
        "main_answer",
        "benefit",
        "risk",
        "tradeoff",
        "historical_evidence",
        "recommendation",
    ]
    assert claim_schema["properties"]["stance"]["enum"] == ["positive", "negative", "neutral", "uncertain"]
    assert claim_schema["properties"]["confidence"]["minimum"] == 0
    assert claim_schema["properties"]["confidence"]["maximum"] == 1
    assert claim_schema["properties"]["citations"]["minItems"] == 1
    assert claim_schema["properties"]["citations"]["items"]["required"] == ["url", "title"]


def test_eval_openrouter_request_requires_structured_json_schema_for_mimo():
    body = openrouter_body("xiaomi/mimo-v2.5", "What changed?")

    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["provider"]["require_parameters"] is True


def test_eval_openrouter_request_keeps_structured_output_compact():
    body = openrouter_body("deepseek/deepseek-v4-flash", "What changed?")
    system_message = body["messages"][0]["content"]

    assert body["max_tokens"] >= 1800
    assert "3 to 5 claims maximum" in system_message
    assert "Keep each claim under 220 characters" in system_message
    assert "topic_key" in system_message
    assert "main_answer, benefit, risk, tradeoff, historical_evidence, recommendation" in system_message
    assert "Return only JSON" not in system_message
    assert "response_format" in body


def test_eval_openrouter_retry_keeps_json_contract_at_api_level():
    first = openrouter_body("xiaomi/mimo-v2.5", "What changed?")
    retry = openrouter_body("xiaomi/mimo-v2.5", "What changed?", json_retry=True)

    assert retry["messages"] == first["messages"]
    assert retry["response_format"] == first["response_format"]
    assert retry["provider"]["require_parameters"] is True


def test_eval_detects_unanimous_agreement():
    outputs = [
        validate_model_payload(payload("model-a", [claim("cash buffer", "positive")])),
        validate_model_payload(payload("model-b", [claim("cash buffer", "positive")])),
    ]

    report = aggregate_consensus(outputs)

    assert_single_category(report, "strong", "cash buffer")
    assert report.strong_consensus[0].supporting_models == ["model-a", "model-b"]


def test_eval_separates_partial_consensus_from_full_consensus():
    outputs = [
        validate_model_payload(payload("model-a", [claim("revenue growth", "positive")])),
        validate_model_payload(payload("model-b", [claim("revenue growth", "positive")])),
        validate_model_payload(payload("model-c", [claim("revenue growth", "neutral")])),
    ]

    report = aggregate_consensus(outputs)

    assert_single_category(report, "partial", "revenue growth")
    assert report.partial_consensus[0].supporting_models == ["model-a", "model-b"]
    assert report.partial_consensus[0].conflicting_stances == {"neutral": ["model-c"]}
    assert report.partial_consensus[0].consensus_score == 0.55


def test_eval_uses_confidence_weight_in_consensus_score():
    outputs = [
        validate_model_payload(payload("model-a", [claim("rate yield", "positive", confidence=0.9)])),
        validate_model_payload(payload("model-b", [claim("rate yield", "positive", confidence=0.5)])),
    ]

    report = aggregate_consensus(outputs)

    assert len(report.strong_consensus) == 1
    assert report.strong_consensus[0].confidence == 0.7
    assert report.strong_consensus[0].consensus_score == 0.7


def test_eval_high_confidence_dissent_blocks_partial_consensus():
    outputs = [
        validate_model_payload(payload("model-a", [claim("cash drag", "positive", confidence=0.25)])),
        validate_model_payload(payload("model-b", [claim("cash drag", "positive", confidence=0.25)])),
        validate_model_payload(payload("model-c", [claim("cash drag", "negative", confidence=0.9)])),
    ]

    report = aggregate_consensus(outputs)

    assert not report.strong_consensus
    assert not report.partial_consensus
    assert len(report.disagreements) == 1
    assert report.disagreements[0].stances == {
        "positive": ["model-a", "model-b"],
        "negative": ["model-c"],
    }


def test_eval_one_sided_topic_is_insufficient_support_not_disagreement():
    outputs = [
        validate_model_payload(payload("model-a", [claim("gold income", "negative", confidence=0.8)])),
    ]

    report = aggregate_consensus(outputs, expected_model_count=2)

    assert_single_category(report, "insufficient", "gold income")
    assert report.insufficient_support[0].supporting_models == ["model-a"]


def test_eval_consensus_score_counts_each_model_once_per_stance():
    outputs = [
        validate_model_payload(
            payload(
                "model-a",
                [
                    claim("gold performance", "neutral", confidence=0.85, text="Gold outperformed in one long window."),
                    claim("gold performance", "neutral", confidence=0.42, text="Gold lagged in another window."),
                ],
            )
        ),
    ]

    report = aggregate_consensus(outputs, expected_model_count=2)

    assert len(report.insufficient_support) == 1
    assert report.insufficient_support[0].confidence == 0.85
    assert report.insufficient_support[0].consensus_score == 0.43


def test_eval_flags_conflicting_stances_as_disagreement():
    outputs = [
        validate_model_payload(payload("model-a", [claim("liquidity risk", "positive", confidence=0.7, text="It improves liquidity.")])),
        validate_model_payload(payload("model-b", [claim("liquidity risk", "negative", confidence=0.6, text="It can create withdrawal limits.")])),
    ]

    report = aggregate_consensus(outputs)

    assert_single_category(report, "disagreement", "liquidity risk")
    assert report.disagreements[0].stances == {
        "positive": ["model-a"],
        "negative": ["model-b"],
    }
    assert report.disagreements[0].viewpoints[0].stance == "positive"
    assert report.disagreements[0].viewpoints[0].claim == "It improves liquidity."
    assert report.disagreements[0].viewpoints[1].stance == "negative"
    assert report.disagreements[0].viewpoints[1].claim == "It can create withdrawal limits."


def test_eval_groups_near_duplicate_topics_for_disagreement_viewpoints():
    outputs = [
        validate_model_payload(payload("model-a", [claim("Gold as a portfolio hedge", "positive", confidence=0.7, text="Gold can hedge equity drawdowns.")])),
        validate_model_payload(payload("model-b", [claim("Gold as portfolio hedge", "neutral", confidence=0.8, text="Gold hedging benefits depend on the time period.")])),
    ]

    report = aggregate_consensus(outputs)

    assert len(report.disagreements) == 1
    assert report.disagreements[0].stances == {
        "positive": ["model-a"],
        "neutral": ["model-b"],
    }
    assert [view.stance for view in report.disagreements[0].viewpoints] == ["neutral", "positive"]


def test_eval_groups_different_worded_topics_by_shared_topic_key():
    outputs = [
        validate_model_payload(
            payload(
                "model-a",
                [claim("Bonds during depression-era crashes", "positive", confidence=0.7, text="High-grade bonds can cushion equity crashes.")],
            )
        ),
        validate_model_payload(
            payload(
                "model-b",
                [claim("Equity crash risk near market peaks", "negative", confidence=0.6, text="Stocks bought near peaks can face severe drawdowns.")],
            )
        ),
    ]

    report = aggregate_consensus(outputs)

    assert len(report.disagreements) == 1
    assert report.disagreements[0].stances == {
        "negative": ["model-b"],
        "positive": ["model-a"],
    }


def test_eval_single_valid_model_is_not_strong_consensus_when_peer_failed():
    outputs = [
        validate_model_payload(payload("model-a", [claim("liquidity risk", "positive")])),
    ]

    report = aggregate_consensus(
        outputs,
        rejected=[{"model": "model-b", "reason": "model failed"}],
        expected_model_count=2,
    )

    assert not report.strong_consensus
    assert not report.partial_consensus
    assert not report.disagreements
    assert len(report.insufficient_support) == 1
    assert report.insufficient_support[0].stance == "positive"


def test_eval_deepen_combines_existing_claim_with_missing_model(monkeypatch):
    async def fake_call_openrouter(model, prompt, api_key, focus=None, stances=None):
        return payload(model, [claim("liquidity risk", "positive", confidence=0.7)])

    monkeypatch.setattr("app.council.call_openrouter", fake_call_openrouter)
    existing = aggregate_consensus(
        [validate_model_payload(payload("model-a", [claim("liquidity risk", "positive", confidence=0.8)]))],
        expected_model_count=2,
    ).insufficient_support

    report = asyncio.run(
        run_council(
            "Should I keep cash available?",
            ["model-b"],
            "sk-or-v1-test",
            focus="liquidity risk",
            stances={"positive": ["model-a"]},
            existing_claims=existing,
        )
    )

    assert len(report.strong_consensus) == 1
    assert report.strong_consensus[0].supporting_models == ["model-a", "model-b"]


def test_eval_extract_json_repairs_trailing_commas():
    raw = """```json
{
  "claims": [
    {
      "topic_key": "main_answer",
      "topic": "cash buffer",
      "stance": "positive",
      "claim": "Cash buffers help liquidity.",
      "confidence": 0.8,
      "citations": [{"url": "https://example.com/a", "title": "A"}],
    },
  ],
}
```"""
    parsed = extract_json(raw)

    assert len(parsed["claims"]) == 1
    assert parsed["claims"][0]["topic"] == "cash buffer"


def test_eval_retries_once_when_model_returns_no_json(monkeypatch):
    calls = []

    async def fake_call_openrouter(model, prompt, api_key, focus=None, stances=None, json_retry=False):
        calls.append(json_retry)
        if not json_retry:
            raise ValueError("model did not return a JSON object")
        return payload(model, [claim("cash buffer", "positive")])

    monkeypatch.setattr("app.council.call_openrouter", fake_call_openrouter)

    output = asyncio.run(call_valid_model("model-a", "Should I keep cash?", "sk-or-v1-test"))

    assert calls == [False, True]
    assert output.claims[0].topic == "cash buffer"


def test_eval_frontend_refreshes_config_before_streaming():
    html = Path("app/static/index.html").read_text()
    submit_handler = html[html.index('el("form").addEventListener("submit"') :]
    before_stream = submit_handler[: submit_handler.index('await postStream("/api/council/stream"')]

    assert "await loadConfig();" in before_stream


def test_eval_frontend_shows_weighted_score_and_disagreement_viewpoints():
    html = Path("app/static/index.html").read_text()

    assert "consensus score" in html
    assert "topic key" in html
    assert "point of view" in html
    assert "item.viewpoints" in html
    assert "insufficient_support" in html
    assert "data-tip" in html
    assert "Grouped by shared topic_key" in html
    assert "more than half the models and more than half the confidence weight" in html
    assert "Ask other model and re-evaluate" in html
    assert 'el("insufficient").addEventListener("click"' in html
    assert 'el("disagreements").addEventListener("click"' in html
    assert 'await postJson("/api/deepen"' in html
    assert "data-insufficient-index" in html
    assert "state.insufficientItems" in html
    assert "existing_claims" in html
    insufficient_handler = html[html.index('el("insufficient").addEventListener("click"') :]
    assert "mergeResolvedTopic(result.report" in insufficient_handler
    assert 'el("insufficient").innerHTML' not in insufficient_handler
    disagreement_handler = html[html.index('el("disagreements").addEventListener("click"') :]
    disagreement_handler = disagreement_handler[: disagreement_handler.index('el("insufficient").addEventListener("click"')]
    assert "mergeResolvedTopic(result.report" in disagreement_handler
    assert "renderReport(result.report)" not in disagreement_handler
    assert "function sameTopic" in html
    assert "function mergeResolvedTopic" in html
    assert "topic_key" in html


def test_public_copy_has_no_assessment_wording():
    public_text = "\n".join(
        [
            Path("README.md").read_text(),
            Path("app/council.py").read_text(),
            Path("app/static/index.html").read_text(),
        ]
    ).lower()

    for forbidden in ["assessment", "assesment", "a2b2", "brief b", "part 4", "file budget", "written plan"]:
        assert forbidden not in public_text


def test_eval_rejects_missing_and_non_annotated_citations():
    with pytest.raises(ValidationError):
        validate_model_payload(payload("model-a", [claim("margin", "positive", citation="")]))

    with pytest.raises(ValueError, match="not present in OpenRouter annotations"):
        validate_model_payload(
            payload("model-a", [claim("margin", "positive", citation="https://example.com/not-seen")])
        )


def test_eval_rejects_malformed_structured_output():
    with pytest.raises(ValidationError):
        validate_model_payload({"model": "model-a", "raw": {"claims": [{"topic": "margin"}]}, "annotations": ANNOTATIONS})


def test_eval_flags_placeholder_openrouter_key_before_network_call():
    assert key_state("") == "missing"
    assert key_state("sk-or-v1-replace-me") == "placeholder"
    assert key_state("sk-or-v1-your-key") == "placeholder"
    assert key_state("sk-or-v1-real-looking-token") == "configured"


def test_eval_sanitizes_openrouter_unauthorized_errors():
    response = type("Response", (), {"status_code": 401, "text": "secret detail"})()
    request = type("Request", (), {})()
    error = __import__("httpx").HTTPStatusError("raw url error", request=request, response=response)

    assert explain_model_error(error) == "OpenRouter rejected the API key (401). Replace OPENROUTER_API_KEY with a real key and restart the server."

    response = type("Response", (), {"status_code": 402, "text": "insufficient credits"})()
    error = __import__("httpx").HTTPStatusError("raw credit error", request=request, response=response)

    assert explain_model_error(error) == "OpenRouter rejected the request for billing or credit reasons (402). Check account credits or model access."


def test_eval_dotenv_overrides_stale_shell_key(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENROUTER_API_KEY=sk-or-v1-fresh-file-key\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-stale-shell-key")

    loaded = load_dotenv(env_file)

    assert loaded["OPENROUTER_API_KEY"] == "sk-or-v1-fresh-file-key"
    assert __import__("os").environ["OPENROUTER_API_KEY"] == "sk-or-v1-fresh-file-key"


def test_eval_streams_progress_before_final_report(monkeypatch):
    async def fake_call_openrouter(model, prompt, api_key, focus=None, stances=None):
        if model == "model-b":
            raise RuntimeError("model timed out")
        return payload(model, [claim("cash buffer", "positive")])

    monkeypatch.setattr("app.council.call_openrouter", fake_call_openrouter)

    async def collect_events():
        return [
            event
            async for event in stream_council_events(
                "Should I keep cash available?",
                ["model-a", "model-b"],
                "sk-or-v1-test",
            )
        ]

    events = asyncio.run(collect_events())
    event_types = [event["type"] for event in events]

    assert event_types[:3] == ["start", "model_start", "model_start"]
    assert "model_done" in event_types
    assert "model_rejected" in event_types
    assert event_types[-1] == "result"
    assert not events[-1]["report"]["strong_consensus"]
    assert not events[-1]["report"]["disagreements"]
    assert events[-1]["report"]["insufficient_support"][0]["topic"] == "cash buffer"
    assert events[-1]["report"]["rejected_outputs"][0]["model"] == "model-b"


def test_eval_mimo_request_uses_provider_format_validation():
    body = openrouter_body("xiaomi/mimo-v2.5", "Should I keep cash available?")

    assert body["model"] == "xiaomi/mimo-v2.5"
    assert body["response_format"]["json_schema"]["schema"]["properties"]["claims"]["items"]["required"] == [
        "topic_key",
        "topic",
        "stance",
        "claim",
        "confidence",
        "citations",
    ]

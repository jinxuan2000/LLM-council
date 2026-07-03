import asyncio
import json
import os
import re
from collections import defaultdict
from typing import Any

import httpx

from app.schemas import (
    Claim,
    ConsensusItem,
    CouncilReport,
    DEFAULT_MODELS,
    DisagreementItem,
    DisagreementViewpoint,
    MODEL_FALLBACKS,
    ModelOutput,
    RejectedOutput,
    TOPIC_KEYS,
)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
STRUCTURED_OUTPUT_MODELS = {
    "deepseek/deepseek-v4-flash",
    "google/gemma-4-26b-a4b-it:free",
    "xiaomi/mimo-v2.5",
    "xiaomi/mimo-v2.5-pro",
}


def configured_models(requested: list[str] | None = None) -> list[str]:
    if requested:
        return requested
    from_env = [item.strip() for item in os.getenv("COUNCIL_MODELS", "").split(",") if item.strip()]
    return from_env or DEFAULT_MODELS


def repair_json(text: str) -> str:
    # ponytail: regex-only repair handles trailing commas; nested-string `}` still needs a JSON repair lib
    return re.sub(r",\s*([}\]])", r"\1", text)


def extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```\s*$", "", cleaned).strip()

    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    for candidate in candidates:
        for attempt in (candidate, repair_json(candidate)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                continue

    raise ValueError("model did not return a JSON object") from None


def annotation_urls(annotations: list[dict[str, Any]]) -> set[str]:
    urls: set[str] = set()
    for annotation in annotations:
        if annotation.get("url"):
            urls.add(str(annotation["url"]))
        nested = annotation.get("url_citation")
        if isinstance(nested, dict) and nested.get("url"):
            urls.add(str(nested["url"]))
    return urls


def validate_model_payload(payload: dict[str, Any]) -> ModelOutput:
    model = payload["model"]
    raw = payload["raw"]
    annotations = payload.get("annotations", [])
    claims = [Claim.model_validate(item) for item in raw.get("claims", [])]
    seen_urls = annotation_urls(annotations)

    for claim in claims:
        for citation in claim.citations:
            if citation.url not in seen_urls:
                raise ValueError(f"citation {citation.url} not present in OpenRouter annotations")

    return ModelOutput(model=model, claims=claims, annotations=annotations)


def explain_model_error(exc: Exception) -> str:
    if isinstance(exc, json.JSONDecodeError):
        return "Model returned malformed JSON claims that could not be parsed."
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 401:
            return "OpenRouter rejected the API key (401). Replace OPENROUTER_API_KEY with a real key and restart the server."
        if status == 402:
            return "OpenRouter rejected the request for billing or credit reasons (402). Check account credits or model access."
        if status == 429:
            return "OpenRouter rate limited this model (429). Wait briefly or use a different model."
        return f"OpenRouter returned HTTP {status}. Check model access and request settings."
    return str(exc)


def normalize_topic(topic: str) -> str:
    words = re.sub(r"[^a-z0-9]+", " ", topic.lower()).split()
    return " ".join(word for word in words if word not in {"a", "an", "the"})


def stance_weight(model_claims: list[tuple[str, Claim]]) -> float:
    by_model: dict[str, float] = {}
    for model, claim in model_claims:
        by_model[model] = max(by_model.get(model, 0), claim.confidence)
    return sum(by_model.values())


def round_score(value: float) -> float:
    return int(value * 100 + 0.5) / 100


def existing_claim_outputs(items: list[ConsensusItem]) -> list[ModelOutput]:
    outputs: list[ModelOutput] = []
    for item in items:
        claim = Claim(
            topic_key=item.topic_key or "main_answer",
            topic=item.topic,
            stance=item.stance,
            claim=item.claim,
            confidence=item.confidence,
            citations=item.citations,
        )
        outputs.extend(ModelOutput(model=model, claims=[claim]) for model in item.supporting_models)
    return outputs


def aggregate_consensus(
    outputs: list[ModelOutput],
    rejected: list[RejectedOutput] | None = None,
    expected_model_count: int | None = None,
) -> CouncilReport:
    model_names = [output.model for output in outputs]
    total_models = expected_model_count or len(model_names)
    grouped: dict[str, list[tuple[str, Claim]]] = defaultdict(list)

    for output in outputs:
        for claim in output.claims:
            grouped[claim.topic_key].append((output.model, claim))

    strong: list[ConsensusItem] = []
    partial: list[ConsensusItem] = []
    disagreements: list[DisagreementItem] = []
    insufficient: list[ConsensusItem] = []

    for topic_key, model_claims in sorted(grouped.items()):
        by_stance: dict[str, list[tuple[str, Claim]]] = defaultdict(list)
        for model, claim in model_claims:
            by_stance[claim.stance].append((model, claim))

        ranked = sorted(
            by_stance.items(),
            key=lambda item: (-stance_weight(item[1]), -len({model for model, _claim in item[1]}), item[0]),
        )
        winning_stance, winning_claims = ranked[0]
        supporting_models = sorted({model for model, _claim in winning_claims})
        sample_claim = sorted(winning_claims, key=lambda item: item[1].confidence, reverse=True)[0][1]
        citations = list({citation.url: citation for _model, claim in winning_claims for citation in claim.citations}.values())
        winning_weight = stance_weight(winning_claims)
        total_weight = sum(stance_weight(claims) for claims in by_stance.values())
        confidence = round_score(winning_weight / len(supporting_models))
        consensus_score = round_score(winning_weight / total_models) if total_models else 0
        conflicts = {
            stance: sorted({model for model, _claim in claims})
            for stance, claims in ranked[1:]
        }

        item = ConsensusItem(
            topic_key=sample_claim.topic_key,
            topic=sample_claim.topic,
            stance=winning_stance,
            claim=sample_claim.claim,
            confidence=confidence,
            consensus_score=consensus_score,
            supporting_models=supporting_models,
            citations=citations,
            conflicting_stances=conflicts,
        )

        if len(by_stance) == 1 and len(supporting_models) == total_models:
            strong.append(item)
        elif len(by_stance) == 1:
            insufficient.append(item)
        elif len(supporting_models) > total_models / 2 and winning_weight > total_weight / 2:
            partial.append(item)
        else:
            viewpoints = []
            viewpoint_groups = sorted(
                by_stance.items(),
                key=lambda item: (-stance_weight(item[1]), item[0]),
            )
            for stance, claims in viewpoint_groups:
                stance_citations = list({citation.url: citation for _model, claim in claims for citation in claim.citations}.values())
                sample = sorted(claims, key=lambda item: item[1].confidence, reverse=True)[0][1]
                models = sorted({model for model, _claim in claims})
                viewpoints.append(
                    DisagreementViewpoint(
                        stance=stance,
                        claim=sample.claim,
                        confidence=round_score(stance_weight(claims) / len(models)),
                        models=models,
                        citations=stance_citations,
                    )
                )
            disagreements.append(
                DisagreementItem(
                    topic_key=sample_claim.topic_key,
                    topic=sample_claim.topic,
                    stances={
                        stance: sorted({model for model, _claim in claims})
                        for stance, claims in sorted(by_stance.items())
                    },
                    viewpoints=viewpoints,
                    claims=[claim for _model, claim in model_claims],
                )
            )

    return CouncilReport(
        models=model_names,
        strong_consensus=strong,
        partial_consensus=partial,
        disagreements=disagreements,
        insufficient_support=insufficient,
        rejected_outputs=rejected or [],
    )


def system_prompt() -> str:
    return (
        "You are one model in a multi-model trust council. Use web results as evidence. "
        f"Use one shared topic_key per claim from this list: {', '.join(TOPIC_KEYS)}. "
        "Return 3 to 5 claims maximum. Keep each claim under 220 characters. "
        "Every claim must include at least one cited URL from the web evidence."
    )


def user_prompt(
    prompt: str,
    focus: str | None = None,
    stances: dict[str, list[str]] | None = None,
) -> str:
    if not focus:
        return prompt
    return (
        f"Original question: {prompt}\n\n"
        f"Resolve only this disputed topic: {focus}\n"
        f"First-round stances by model: {json.dumps(stances or {}, sort_keys=True)}\n"
        "Re-check current web evidence, state whether one stance is better supported, and cite every claim."
    )


def council_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "council_claims",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "claims": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "topic_key": {"type": "string", "enum": TOPIC_KEYS},
                                "topic": {"type": "string", "minLength": 2, "maxLength": 120},
                                "stance": {
                                    "type": "string",
                                    "enum": ["positive", "negative", "neutral", "uncertain"],
                                },
                                "claim": {"type": "string", "minLength": 8, "maxLength": 800},
                                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                "citations": {
                                    "type": "array",
                                    "minItems": 1,
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "url": {"type": "string", "minLength": 1},
                                            "title": {"type": "string"},
                                        },
                                        "required": ["url", "title"],
                                    },
                                },
                            },
                            "required": ["topic_key", "topic", "stance", "claim", "confidence", "citations"],
                        },
                    },
                },
                "required": ["claims"],
            },
        },
    }


def openrouter_body(
    model: str,
    prompt: str,
    focus: str | None = None,
    stances: dict[str, list[str]] | None = None,
    json_retry: bool = False,
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": user_prompt(prompt, focus, stances)},
        ],
        "temperature": 0.2,
        "max_tokens": 1800,
        "plugins": [{"id": "web", "max_results": 3}],
    }
    if model in STRUCTURED_OUTPUT_MODELS:
        body["response_format"] = council_response_format()
        body["provider"] = {"require_parameters": True}
    return body


async def call_openrouter(
    model: str,
    prompt: str,
    api_key: str,
    focus: str | None = None,
    stances: dict[str, list[str]] | None = None,
    json_retry: bool = False,
) -> dict[str, Any]:
    body = openrouter_body(model, prompt, focus, stances, json_retry)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "Multi-Model Trust Council Demo",
    }
    async with httpx.AsyncClient(timeout=45) as client:
        response = await client.post(OPENROUTER_URL, headers=headers, json=body)
        response.raise_for_status()
        data = response.json()

    message = data["choices"][0]["message"]
    raw = extract_json(message.get("content") or "")
    return {
        "model": model,
        "raw": raw,
        "annotations": message.get("annotations", []),
    }


def fallback_rejection(model: str, fallback: str, exc: Exception) -> RejectedOutput:
    return RejectedOutput(
        model=model,
        reason=f"{explain_model_error(exc)} Retrying with fallback model {fallback}.",
    )


async def call_valid_model(
    model: str,
    prompt: str,
    api_key: str,
    focus: str | None = None,
    stances: dict[str, list[str]] | None = None,
) -> ModelOutput:
    try:
        return validate_model_payload(await call_openrouter(model, prompt, api_key, focus, stances))
    except ValueError as exc:
        if str(exc) != "model did not return a JSON object":
            raise
        try:
            return validate_model_payload(await call_openrouter(model, prompt, api_key, focus, stances, json_retry=True))
        except ValueError as retry_exc:
            if str(retry_exc) == "model did not return a JSON object":
                raise ValueError("model did not return a JSON object after one formatting retry") from None
            raise


async def call_valid_model_with_fallback(
    model: str,
    prompt: str,
    api_key: str,
    focus: str | None = None,
    stances: dict[str, list[str]] | None = None,
) -> tuple[ModelOutput | None, list[RejectedOutput]]:
    try:
        return await call_valid_model(model, prompt, api_key, focus, stances), []
    except Exception as exc:
        fallback = MODEL_FALLBACKS.get(model)
        if not fallback:
            return None, [RejectedOutput(model=model, reason=explain_model_error(exc))]

        rejected = [fallback_rejection(model, fallback, exc)]
        try:
            return await call_valid_model(fallback, prompt, api_key, focus, stances), rejected
        except Exception as fallback_exc:
            rejected.append(RejectedOutput(model=fallback, reason=explain_model_error(fallback_exc)))
            return None, rejected


async def run_council(
    prompt: str,
    models: list[str] | None,
    api_key: str,
    focus: str | None = None,
    stances: dict[str, list[str]] | None = None,
    existing_claims: list[ConsensusItem] | None = None,
) -> CouncilReport:
    selected = configured_models(models)
    tasks = [call_valid_model_with_fallback(model, prompt, api_key, focus, stances) for model in selected]
    responses = await asyncio.gather(*tasks)
    existing = existing_claim_outputs(existing_claims or [])
    valid: list[ModelOutput] = existing.copy()
    rejected: list[RejectedOutput] = []

    for output, output_rejections in responses:
        rejected.extend(output_rejections)
        if output:
            valid.append(output)

    expected_count = len(selected) + len({output.model for output in existing})
    return aggregate_consensus(valid, rejected, expected_model_count=expected_count)


async def stream_council_events(
    prompt: str,
    models: list[str] | None,
    api_key: str,
    focus: str | None = None,
    stances: dict[str, list[str]] | None = None,
):
    selected = configured_models(models)
    yield {
        "type": "start",
        "message": f"Starting council with {len(selected)} models.",
        "models": selected,
    }

    async def run_one(model: str):
        try:
            return model, await call_valid_model(model, prompt, api_key, focus, stances)
        except Exception as exc:
            return model, exc

    tasks = []
    for model in selected:
        yield {
            "type": "model_start",
            "model": model,
            "message": f"Calling {model} with live web search.",
        }
        tasks.append(asyncio.create_task(run_one(model)))

    valid: list[ModelOutput] = []
    rejected: list[RejectedOutput] = []

    for task in asyncio.as_completed(tasks):
        model, response = await task
        try:
            if isinstance(response, Exception):
                raise response
            valid.append(response)
            yield {
                "type": "model_done",
                "model": model,
                "message": f"{model} returned {len(response.claims)} validated claims.",
                "claim_count": len(response.claims),
            }
        except Exception as exc:
            reason = explain_model_error(exc)
            fallback = MODEL_FALLBACKS.get(model)
            if fallback:
                rejected.append(fallback_rejection(model, fallback, exc))
                yield {
                    "type": "model_fallback",
                    "model": model,
                    "fallback_model": fallback,
                    "message": f"{model} failed validation or request handling. Retrying with {fallback}.",
                }
                yield {
                    "type": "model_start",
                    "model": fallback,
                    "message": f"Calling fallback {fallback} with live web search.",
                }
                try:
                    fallback_output = await call_valid_model(fallback, prompt, api_key, focus, stances)
                    valid.append(fallback_output)
                    yield {
                        "type": "model_done",
                        "model": fallback,
                        "message": f"{fallback} returned {len(fallback_output.claims)} validated claims.",
                        "claim_count": len(fallback_output.claims),
                    }
                    continue
                except Exception as fallback_exc:
                    reason = explain_model_error(fallback_exc)
                    model = fallback

            rejected.append(RejectedOutput(model=model, reason=reason))
            yield {
                "type": "model_rejected",
                "model": model,
                "message": reason,
            }

    yield {
        "type": "aggregate",
        "message": "Aggregating model claims into consensus groups.",
    }
    report = aggregate_consensus(valid, rejected, expected_model_count=len(selected))
    yield {
        "type": "result",
        "message": "Council report ready.",
        "report": report.model_dump(mode="json"),
    }


def deepen_summary(report: CouncilReport, topic: str) -> tuple[bool, str]:
    for item in report.strong_consensus:
        if normalize_topic(item.topic) == normalize_topic(topic):
            return True, f"The follow-up round reached strong consensus on '{item.topic}' with stance '{item.stance}'."
    for item in report.partial_consensus:
        if normalize_topic(item.topic) == normalize_topic(topic):
            return True, f"The follow-up round found partial consensus on '{item.topic}', but conflict remains."
    return False, f"The follow-up round did not resolve consensus for '{topic}'."

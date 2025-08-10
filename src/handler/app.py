import json
import os
import time
import base64
from typing import List, Optional, Tuple, Any

import boto3
from pydantic import BaseModel, Field, ValidationError, conint, confloat


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_tokens: Optional[conint(ge=1, le=8192)] = None
    temperature: Optional[confloat(ge=0.0, le=2.0)] = None
    top_p: Optional[confloat(ge=0.0, le=1.0)] = None
    stop: Optional[List[str]] = None


def _parse_event_body(event: dict) -> dict:
    body = event.get("body")
    if body is None:
        raise ValueError("Missing request body")
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8")
    if isinstance(body, (bytes, bytearray)):
        body = body.decode("utf-8")
    if isinstance(body, str):
        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON body: {exc}")
    if isinstance(body, dict):
        return body
    raise ValueError("Unsupported body format")


def _extract_tokens_from_headers(response: dict) -> Tuple[int, int]:
    headers = (response.get("ResponseMetadata", {}) or {}).get("HTTPHeaders", {}) or {}
    # Bedrock commonly uses these header names
    input_tokens = headers.get("x-amzn-bedrock-input-token-count") or headers.get(
        "x-amzn-bedrock-input-tokens"
    )
    output_tokens = headers.get("x-amzn-bedrock-output-token-count") or headers.get(
        "x-amzn-bedrock-output-tokens"
    )
    try:
        return int(input_tokens or 0), int(output_tokens or 0)
    except Exception:
        return 0, 0


def _extract_completion_and_usage(parsed_body: dict) -> Tuple[str, int, int]:
    # Attempt to normalize across providers
    # OpenAI-style chat completions
    completion: Any = ""
    if isinstance(parsed_body.get("choices"), list) and parsed_body["choices"]:
        choice0 = parsed_body["choices"][0] or {}
        message = choice0.get("message") or {}
        content = message.get("content")
        # content may be a string or a list of content parts
        if isinstance(content, str):
            completion = content
        elif isinstance(content, list):
            # Join text parts if present
            texts: List[str] = []
            for part in content:
                if isinstance(part, dict):
                    text_val = part.get("text")
                    if isinstance(text_val, str):
                        texts.append(text_val)
            completion = "".join(texts)
    if not completion:
        completion = (
            parsed_body.get("completion")
            or parsed_body.get("generation")
            or parsed_body.get("output")
            or ""
        )
    input_tokens = 0
    output_tokens = 0
    usage = parsed_body.get("usage")
    if isinstance(usage, dict):
        input_tokens = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
        output_tokens = int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)
    return str(completion), input_tokens, output_tokens


def _build_provider_payload(req: GenerateRequest, model_id: str) -> dict:
    # OpenAI-compatible models on Bedrock expect chat-completions payload
    if model_id.startswith("openai."):
        payload: dict = {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": req.prompt,
                }
            ],
        }
        if req.max_tokens is not None:
            # Bedrock OpenAI models expect max_completion_tokens
            payload["max_completion_tokens"] = int(req.max_tokens)
        if req.temperature is not None:
            payload["temperature"] = float(req.temperature)
        if req.top_p is not None:
            payload["top_p"] = float(req.top_p)
        if req.stop:
            payload["stop"] = list(req.stop)
        return payload

    # Generic text generation payload
    payload = {"prompt": req.prompt}
    if req.max_tokens is not None:
        payload["max_tokens"] = int(req.max_tokens)
    if req.temperature is not None:
        payload["temperature"] = float(req.temperature)
    if req.top_p is not None:
        payload["top_p"] = float(req.top_p)
    if req.stop:
        payload["stop"] = list(req.stop)
    return payload


bedrock_runtime = boto3.client("bedrock-runtime")
MODEL_ID = os.getenv("MODEL_ID", "gpt-oss-20b")


def _response(status_code: int, body: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }


def lambda_handler(event, context):
    start = time.perf_counter()
    try:
        body_dict = _parse_event_body(event)
        req = GenerateRequest.model_validate(body_dict)
    except (ValueError, ValidationError) as e:
        return _response(400, {"error": "BadRequest", "message": str(e)})

    try:
        provider_payload = _build_provider_payload(req, MODEL_ID)
        invoke_start = time.perf_counter()
        result = bedrock_runtime.invoke_model(
            modelId=MODEL_ID,
            body=json.dumps(provider_payload).encode("utf-8"),
            accept="application/json",
            contentType="application/json",
        )
        invoke_latency_ms = int((time.perf_counter() - invoke_start) * 1000)

        raw = result.get("body")
        if hasattr(raw, "read"):
            raw = raw.read()
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8")
        parsed = json.loads(raw) if isinstance(raw, str) else (raw or {})

        completion, usage_in, usage_out = _extract_completion_and_usage(parsed)
        hdr_in, hdr_out = _extract_tokens_from_headers(result)
        input_tokens = hdr_in or usage_in or 0
        output_tokens = hdr_out or usage_out or 0

        total_latency_ms = int((time.perf_counter() - start) * 1000)

        return _response(
            200,
            {
                "model_id": MODEL_ID,
                "completion": completion,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": max(total_latency_ms, invoke_latency_ms),
            },
        )
    except Exception as e:
        total_latency_ms = int((time.perf_counter() - start) * 1000)
        return _response(
            502,
            {
                "error": "UpstreamError",
                "message": str(e),
                "model_id": MODEL_ID,
                "latency_ms": total_latency_ms,
            },
        )

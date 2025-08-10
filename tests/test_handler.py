import json
import os
import types
from unittest.mock import patch

import pytest

# Make sure we can import the lambda handler module
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "handler"))

import app as handler  # noqa: E402


class FakeStreamingBody:
    def __init__(self, data: str):
        self._data = data.encode("utf-8")

    def read(self):
        return self._data


def make_event(body: dict):
    return {
        "version": "2.0",
        "routeKey": "POST /v1/generate",
        "rawPath": "/v1/generate",
        "requestContext": {"http": {"method": "POST", "path": "/v1/generate"}},
        "headers": {"content-type": "application/json"},
        "isBase64Encoded": False,
        "body": json.dumps(body),
    }


def test_validation_error_missing_prompt():
    event = make_event({"max_tokens": 10})
    resp = handler.lambda_handler(event, None)
    assert resp["statusCode"] == 400
    body = json.loads(resp["body"])  # type: ignore
    assert body["error"] == "BadRequest"


def test_success_with_headers_tokens():
    os.environ["MODEL_ID"] = "gpt-oss-20b"

    fake_body = json.dumps({"completion": "Hello world.", "usage": {"input_tokens": 5, "output_tokens": 2}})

    def fake_boto3_client(name):
        assert name == "bedrock-runtime"
        fake = types.SimpleNamespace()
        fake.invoke_model = lambda **kwargs: {
            "body": FakeStreamingBody(fake_body),
            "ResponseMetadata": {
                "HTTPHeaders": {
                    "x-amzn-bedrock-input-token-count": "5",
                    "x-amzn-bedrock-output-token-count": "2",
                }
            },
        }
        return fake

    with patch("boto3.client", side_effect=fake_boto3_client):
        # Recreate module-level client with patched boto3
        import importlib
        importlib.reload(handler)
        event = make_event({"prompt": "Say hi"})
        resp = handler.lambda_handler(event, None)
        assert resp["statusCode"] == 200
        body = json.loads(resp["body"])  # type: ignore
        assert body["model_id"] == "gpt-oss-20b"
        assert body["completion"] == "Hello world."
        assert body["input_tokens"] == 5
        assert body["output_tokens"] == 2
        assert isinstance(body["latency_ms"], int)


def test_success_without_header_tokens_uses_usage():
    os.environ["MODEL_ID"] = "gpt-oss-20b"

    fake_body = json.dumps({
        "generation": "Answer",
        "usage": {"prompt_tokens": 7, "completion_tokens": 3}
    })

    def fake_boto3_client(name):
        fake = types.SimpleNamespace()
        fake.invoke_model = lambda **kwargs: {
            "body": FakeStreamingBody(fake_body),
            "ResponseMetadata": {"HTTPHeaders": {}},
        }
        return fake

    with patch("boto3.client", side_effect=fake_boto3_client):
        import importlib
        importlib.reload(handler)
        event = make_event({"prompt": "Hi"})
        resp = handler.lambda_handler(event, None)
        assert resp["statusCode"] == 200
        body = json.loads(resp["body"])  # type: ignore
        assert body["completion"] == "Answer"
        assert body["input_tokens"] == 7
        assert body["output_tokens"] == 3


def test_upstream_error_maps_to_502():
    os.environ["MODEL_ID"] = "gpt-oss-20b"

    def fake_boto3_client(name):
        fake = types.SimpleNamespace()
        def boom(**kwargs):
            raise RuntimeError("Bedrock down")
        fake.invoke_model = boom
        return fake

    with patch("boto3.client", side_effect=fake_boto3_client):
        import importlib
        importlib.reload(handler)
        event = make_event({"prompt": "Hi"})
        resp = handler.lambda_handler(event, None)
        assert resp["statusCode"] == 502
        body = json.loads(resp["body"])  # type: ignore
        assert body["error"] == "UpstreamError"
        assert body["model_id"] == "gpt-oss-20b"

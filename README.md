## Minimal AWS Serverless API (Python CDK) invoking Amazon Bedrock

This repo deploys a minimal serverless API on AWS:

- AWS Lambda (Python 3.11) integrated with API Gateway HTTP API
- Single endpoint: `POST /v1/generate`
- Calls Amazon Bedrock Runtime `InvokeModel` with a configurable model
- Request validated using Pydantic
- Response includes `model_id`, `completion`, `input_tokens`, `output_tokens`, `latency_ms`
- Lambda IAM is least-privilege: only `bedrock:InvokeModel*` to the specified model

### Repo structure

- `infra/`: AWS CDK (Python) app and stack
- `src/handler/`: Lambda function code
- `tests/`: Unit tests for the handler

### Prerequisites

- AWS account with permissions to deploy CDK stacks and use Amazon Bedrock
- Docker installed (for Lambda dependency bundling)
- Python 3.11
- Node.js + AWS CDK CLI installed: `npm i -g aws-cdk@2`
- Configure your AWS credentials and region (e.g., via `aws configure`)

### Setup and deploy

1. Install CDK dependencies:

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r infra/requirements.txt
   cdk --version
   ```

2. Bootstrap your AWS environment (only once per account/region):

   ```bash
   cdk bootstrap
   ```

3. Deploy. You can optionally choose the model via a parameter. Default is `gpt-oss-20b`.

   ```bash
   # Default model
   cdk deploy

   # Or specify a model id explicitly
   cdk deploy --parameters ModelId=gpt-oss-20b
   ```

4. After deploy, note the output `ApiEndpoint` (e.g., `https://abc123.execute-api.us-east-1.amazonaws.com`).

### Invoke with curl

```bash
API_URL="https://abc123.execute-api.us-east-1.amazonaws.com"  # replace with your output
curl -s -X POST "$API_URL/v1/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Write a haiku about clouds",
    "max_tokens": 128,
    "temperature": 0.7,
    "top_p": 0.9,
    "stop": ["\n\n"]
  }' | jq .
```

Example response shape:

```json
{
  "model_id": "gpt-oss-20b",
  "completion": "...",
  "input_tokens": 42,
  "output_tokens": 128,
  "latency_ms": 512
}
```

Notes:
- Token counts are sourced from Bedrock response headers when available, or from a `usage` object in the response body if present.
- If you change the Lambda env var `MODEL_ID` post-deploy without redeploying the stack parameter, IAM may block the call until the permission matches the model. Prefer updating via `--parameters ModelId=...`.

### Listing available Bedrock models with boto3

Run this snippet locally to list foundation model ids in your region:

```python
import boto3

br = boto3.client("bedrock")
resp = br.list_foundation_models()
for m in resp.get("modelSummaries", []):
    print(m.get("modelId"), "-", m.get("providerName"))
```

### Development and tests

- Unit tests (local):

  ```bash
  python -m venv .venv && source .venv/bin/activate
  pip install -r tests/requirements.txt || pip install pytest
  pytest -q
  ```

### Teardown

```bash
cdk destroy
```

This removes the HTTP API and Lambda. No data stores are created by this stack.

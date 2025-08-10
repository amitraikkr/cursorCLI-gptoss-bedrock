from __future__ import annotations
import os
import aws_cdk as cdk
from aws_cdk import (Stack, CfnOutput, CfnParameter, Aws, Duration)
from constructs import Construct
from aws_cdk import aws_lambda as _lambda
from aws_cdk import aws_iam as iam
from aws_cdk import aws_apigatewayv2 as apigwv2
from aws_cdk import aws_apigatewayv2_integrations as integrations


class ServerlessApiStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # Parameterize the model id for least-privilege IAM and env var
        model_id_param = CfnParameter(
            self,
            "ModelId",
            type="String",
            default="gpt-oss-20b",
            description=(
                "Amazon Bedrock foundation model identifier to invoke. "
                "Defaults to gpt-oss-20b."
            ),
        )

        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        prebuilt_dir = os.path.join(project_root, "build", "lambda")
        use_prebuilt = os.getenv("USE_PREBUILT_LAMBDA") == "1"
        if use_prebuilt and os.path.isdir(prebuilt_dir):
            lambda_code = _lambda.Code.from_asset(prebuilt_dir)
        else:
            lambda_code = _lambda.Code.from_asset(
                path="../",
                bundling=cdk.BundlingOptions(
                    image=_lambda.Runtime.PYTHON_3_11.bundling_image,
                    command=[
                        "bash",
                        "-c",
                        (
                            "pip install -q -r /asset-input/src/handler/requirements.txt "
                            "-t /asset-output && "
                            "cp -r /asset-input/src/handler/* /asset-output"
                        ),
                    ],
                ),
            )

        fn = _lambda.Function(
            self,
            "GenerateHandler",
            runtime=_lambda.Runtime.PYTHON_3_11,
            handler="app.lambda_handler",
            code=lambda_code,
            timeout=Duration.seconds(30),
            memory_size=1024,
            environment={
                "MODEL_ID": model_id_param.value_as_string,
            },
        )

        # Least-privilege: allow only InvokeModel* on the specific model ARN
        model_arn = f"arn:aws:bedrock:{Aws.REGION}::foundation-model/{model_id_param.value_as_string}"
        fn.add_to_role_policy(
            iam.PolicyStatement(
                actions=[
                    "bedrock:InvokeModel",
                    "bedrock:InvokeModelWithResponseStream",
                ],
                resources=[model_arn],
            )
        )

        # HTTP API with Lambda proxy integration, POST /v1/generate
        http_api = apigwv2.HttpApi(self, "HttpApi", api_name="serverless-bedrock-api")
        integration = integrations.HttpLambdaIntegration("GenerateIntegration", fn)
        http_api.add_routes(
            path="/v1/generate",
            methods=[apigwv2.HttpMethod.POST],
            integration=integration,
        )

        CfnOutput(self, "ApiEndpoint", value=http_api.api_endpoint)

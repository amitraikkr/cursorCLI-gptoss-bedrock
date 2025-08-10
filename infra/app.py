#!/usr/bin/env python3
import aws_cdk as cdk
from stack import ServerlessApiStack

app = cdk.App()
ServerlessApiStack(app, "ServerlessApiStack")
app.synth()

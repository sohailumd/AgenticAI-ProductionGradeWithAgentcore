#!/usr/bin/env python
import os
import sys
import warnings
import base64
import logging

from datetime import datetime

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

# This main file is intended to be a way for you to run your
# crew locally, so refrain from adding unnecessary logic into this file.
# Replace with inputs you want to test with, it will automatically
# interpolate any tasks and agents information


os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client

# Ensure Langfuse + OTel env vars are present for CrewAI tracing.
# CrewAI emits OpenTelemetry spans; Langfuse ingests them via OTLP/HTTP.
if not os.getenv("LANGFUSE_HOST") and os.getenv("LANGFUSE_BASE_URL"):
    os.environ["LANGFUSE_HOST"] = os.environ["LANGFUSE_BASE_URL"]

_langfuse_host = os.getenv("LANGFUSE_HOST") or "https://cloud.langfuse.com"
pk = os.getenv("LANGFUSE_PUBLIC_KEY", "")
sk = os.getenv("LANGFUSE_SECRET_KEY", "")
if pk and sk:
    # Langfuse OTLP ingest expects HTTP Basic auth with pk:sk
    auth = base64.b64encode(f"{pk}:{sk}".encode("utf-8")).decode("ascii")
    os.environ.setdefault("OTEL_EXPORTER_OTLP_HEADERS", f"Authorization=Basic {auth}")

# Prefer trace-specific env vars (OTel SDKs look for these first).
os.environ.setdefault(
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    f"{_langfuse_host.rstrip('/')}/api/public/otel/v1/traces",
)
os.environ.setdefault("OTEL_EXPORTER_OTLP_TRACES_HEADERS", os.environ.get("OTEL_EXPORTER_OTLP_HEADERS", ""))
os.environ.setdefault("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "http/protobuf")

# Keep the generic endpoint set too (some libs use this instead of *_TRACES_ENDPOINT).
os.environ.setdefault(
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    f"{_langfuse_host.rstrip('/')}/api/public/otel",
)

logging.basicConfig(level=logging.INFO)
logging.getLogger("opentelemetry.exporter.otlp").setLevel(logging.DEBUG)
logging.getLogger("opentelemetry.sdk.trace.export").setLevel(logging.DEBUG)

_traces_endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
if _traces_endpoint:
    print(f"OTLP export endpoint: {_traces_endpoint}")
if os.environ.get("OTEL_EXPORTER_OTLP_HEADERS") or os.environ.get("OTEL_EXPORTER_OTLP_TRACES_HEADERS"):
    print("OTLP export headers: set")
else:
    print("OTLP export headers: missing")

langfuse = get_client()

# Emit OpenTelemetry spans for CrewAI + LiteLLM.
from openinference.instrumentation.crewai import CrewAIInstrumentor
from openinference.instrumentation.litellm import LiteLLMInstrumentor

# Use event-listener mode for compatibility with newer CrewAI agent internals.
CrewAIInstrumentor().instrument(use_event_listener=True)
LiteLLMInstrumentor().instrument()

# Import after instrumentation/environment setup.
from emergingtechnologyresearch.crew import Emergingtechnologyresearch

# Verify connection
if langfuse.auth_check():
    print("Langfuse Client is authenticated and ready!")
else:
    print("Authentication failed. Please check your credentials and host.")

def run():
    """
    Run the crew.
    """
    inputs = {
        'topic': 'Electric vehicles',
        'current_year': str(datetime.now().year)
    }
    with langfuse.start_as_current_observation(
        as_type="span",
        name="emerging-technology-research",
        input=inputs,
    ):
        result = Emergingtechnologyresearch().crew().kickoff(inputs=inputs)

    langfuse.flush()

def train():
    """
    Train the crew for a given number of iterations.
    """
    inputs = {
        "topic": "Quantun computing for cyber security",
        'current_year': str(datetime.now().year)
    }
    try:
        Emergingtechnologyresearch().crew().train(n_iterations=int(sys.argv[1]), filename=sys.argv[2], inputs=inputs)

    except Exception as e:
        raise Exception(f"An error occurred while training the crew: {e}")

def replay():
    """
    Replay the crew execution from a specific task.
    """
    try:
        Emergingtechnologyresearch().crew().replay(task_id=sys.argv[1])

    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")

def test():
    """
    Test the crew execution and returns the results.
    """
    inputs = {
        "topic": "Quantun computing for cyber security",
        "current_year": str(datetime.now().year)
    }

    try:
        Emergingtechnologyresearch().crew().test(n_iterations=int(sys.argv[1]), eval_llm=sys.argv[2], inputs=inputs)

    except Exception as e:
        raise Exception(f"An error occurred while testing the crew: {e}")

def run_with_trigger():
    """
    Run the crew with trigger payload.
    """
    import json

    if len(sys.argv) < 2:
        raise Exception("No trigger payload provided. Please provide JSON payload as argument.")

    try:
        trigger_payload = json.loads(sys.argv[1])
    except json.JSONDecodeError:
        raise Exception("Invalid JSON payload provided as argument")

    inputs = {
        "crewai_trigger_payload": trigger_payload,
        "topic": "Quantun computing for cyber security",
        "current_year": ""
    }

    try:
        result = Emergingtechnologyresearch().crew().kickoff(inputs=inputs)
        return result
    except Exception as e:
        raise Exception(f"An error occurred while running the crew with trigger: {e}")

#!/usr/bin/env python
from datetime import datetime
import json

from crewai.crews.crew_output import CrewOutput

from .crew import Emergingtechnologyresearch

# setup entry point for agentcore
from bedrock_agentcore import BedrockAgentCoreApp

app = BedrockAgentCoreApp()

@app.entrypoint
def invoke(payload):
    topic = payload.get("topic", "AI LLMs")
    inputs = {
        'topic': topic,
        'current_year': str(datetime.now().year)
    }

    try:
        result = Emergingtechnologyresearch().crew().kickoff(inputs=inputs)
        if not isinstance(result, CrewOutput):
            raise TypeError("Streaming crews are not supported by this entrypoint.")
        if result.json_dict is not None:
            return result.json_dict
        payload = result.json
        if payload is None:
            raise ValueError("Crew finished without JSON output.")
        return json.loads(payload)
    except Exception as e:
        raise Exception(f"An error occurred while running the crew: {e}") from e


if __name__ == "__main__":
    app.run()

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List
import os
from crewai_tools import MCPServerAdapter


# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators

#Define pydantic models for output
import requests
from pydantic import BaseModel, Field

class Section(BaseModel):
    topic: str = Field(description="The title of the section")
    overview: str = Field(description="A brief overview of the section")
    keyDevelopments: List[str] = Field(description="A list of key developments in the section")
    impact: str = Field(description="The impact of the section on the overall report")

class ResearchReport(BaseModel):
    sections: List[Section] = Field(description="The sections of the report")

@CrewBase
class Emergingtechnologyresearch():
    """Emergingtechnologyresearch crew"""

    agents: list[BaseAgent]
    tasks: list[Task]

    def getTools(self):
        client_id = os.getenv("MCP_CLIENT_ID")
        client_secret = os.getenv("MCP_CLIENT_SECRET")
        response = requests.post(
            os.getenv("MCP_TOKEN_URL"),
            data="grant_type=client_credentials&client_id={client_id}&client_secret={client_secret}".format(client_id=client_id, client_secret=client_secret),
            headers={'Content-Type': 'application/x-www-form-urlencoded'}
        )
        bearer_token = response.json()["access_token"]
        
        server_params = {
            "url": os.getenv("MCP_GATEWAY_URL"),
            "transport": "streamable-http",
            "headers": {
                "Authorization": f"Bearer {bearer_token}"
            }
        }
        mcp_server_adapter = MCPServerAdapter(server_params)
        return mcp_server_adapter.tools 

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools
    @agent
    def researcher(self) -> Agent:
        return Agent(
            config=self.agents_config['researcher'], # type: ignore[index]
            verbose=True,
            tools=self.getTools()
        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['reporting_analyst'], # type: ignore[index]
            verbose=True,
            tools=self.getTools()
        )

    @agent
    def report_publisher(self) -> Agent:
        return Agent(
            config=self.agents_config['report_publisher'], # type: ignore[index]
            verbose=True,
            tools=self.getTools()
        )

    # To learn more about structured task outputs,
    # task dependencies, and task callbacks, check out the documentation:
    # https://docs.crewai.com/concepts/tasks#overview-of-a-task
    @task
    def research_task(self) -> Task:
        return Task(
            config=self.tasks_config['research_task']
        )

    @task
    def reporting_task(self) -> Task:
        return Task(
            config=self.tasks_config['reporting_task'],
            output_file='report.json',
            output_json=ResearchReport
        )

    @task
    def publishing_task(self) -> Task:
        return Task(
            config=self.tasks_config['publishing_task']
        )
    
    @crew
    def crew(self) -> Crew:
        """Creates the Emergingtechnologyresearch crew"""
        # To learn how to add knowledge sources to your crew, check out the documentation:
        # https://docs.crewai.com/concepts/knowledge#what-is-knowledge

        return Crew(
            agents=self.agents, # Automatically created by the @agent decorator
            tasks=self.tasks, # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,
            # process=Process.hierarchical, # In case you wanna use that instead https://docs.crewai.com/how-to/Hierarchical/
        )

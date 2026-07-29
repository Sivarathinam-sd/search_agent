from langchain_ollama import ChatOllama
from langchain.messages import HumanMessage 
from langchain.agents import create_agent 
from langchain.tools import tool
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from typing import List
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()

class Source(BaseModel):
    """Scheme for a sourse used by the agent"""
    url:str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Scheme for agent response with anwer and source"""
    answer: str = Field(description="The agents response to the query.")
    source:List[Source] = Field(default_factory=list, description="List of sources used to generate the answer") 

# llm = ChatOllama(model="qwen3.5:4b", temperature=0.0)
llm = ChatGroq(model="qwen/qwen3.6-27b", temperature=0)
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    response = agent.invoke({"messages": HumanMessage(content="What is retrieval-augmented generation?") })
    print(response)


if __name__ == "__main__":
    main()

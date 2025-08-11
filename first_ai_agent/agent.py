from openai import OpenAI
from langchain.prompts import PromptTemplate
from langchain.agents import create_react_agent, AgentExecutor, Tool
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from serpapi import GoogleSearch
import os

load_dotenv()
open_api_key = os.getenv("OPENAI_API_KEY")
serp_api_key = os.getenv("SERP_API_KEY")

# defining a prompt
template = """You are a helpful agent.
You can use these tools:
{tools}

Use this format:
Question: {input}
Thought: ...
Action: one of [{tool_names}]
Action Input: ...
Observation: ...
... (repeat)
Final Answer: ...

{agent_scratchpad}"""

prompt = PromptTemplate.from_template(template=template)

# initializing LLM
llm = ChatOpenAI(model="gpt-4o-mini", api_key=open_api_key)


# defining tools
def calculate(query : str) -> str:
    try:
        return str(eval(query))
    except:
        return "Invalid calculation"


def web_search(query: str) -> str:
    params = {
        "q": query,
        "api_key": serp_api_key
    }
    search = GoogleSearch(params)
    results = search.get_dict().get("organic_results", [])
    return str(results[:3])  # Return top 3 results

tools = [
    Tool(name="Calculator", func=calculate, description="Evaluates math expressions"),
    Tool(name="WebSearch", func=web_search, description="Searches the web for information")
]

# creating an agent
agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

agent_exec = AgentExecutor(agent=agent, tools=tools, verbose=False)

#invoking the agent
output = agent_exec.invoke({
    "input": "Calculate 5 + 3 * 2 and search for 'AI trends 2025'"
})

print(output["output"])




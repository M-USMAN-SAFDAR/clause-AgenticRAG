from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.messages import SystemMessage, HumanMessage


llm = init_chat_model(
    model="qwen2.5:3b",
    model_provider="ollama",
    temperature=0.1,
    )

agent = create_agent(
    model=llm,
    tools=[],
    system_prompt="You are a helpful assistant that answers questions about the shop handbook. If you don't know the answer"
)


query = input("You: ").strip()
if not query:
    print("Error: Question must be not empty")

message = [
    {"role": "system", "content": agent.system_prompt},
    {"role": "user", "content": query},
]

result = agent.invoke({"messages": [HumanMessage(content=query)]})

print(result["messages"][-1].text)

import sqlite3
from contextlib import ExitStack
from threading import Lock
from uuid import uuid4
from weakref import WeakValueDictionary

from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from app.schemas import AgentReply, Source, ToolCall
from app.core.config import get_settings
from app.prompts.loader import get_prompt
from app.llm.models import get_chat_model
from app.rag.vectorstore import get_vector_store
from app.tools.knowledge.handbook import file_search
from app.middleware.stacks import default_stack


NO_ANSWER = "I don't know. Our support team can help on live chat or at help@shop.com."


class ClauseAgent:
    def __init__(self):
        self.settings = get_settings()
        self._thread_locks: WeakValueDictionary[str, Lock] = WeakValueDictionary()
        self._thread_locks_guard = Lock()
        prompt = get_prompt("support/system", self.settings.system_prompt_version)
        with ExitStack() as resources:
            self.store = get_vector_store(self.settings)
            resources.callback(self.store.client.close)
            conn = sqlite3.connect("memory.db", check_same_thread=False)
            resources.callback(conn.close)
            self.agent = create_agent(
                model=get_chat_model(self.settings),
                tools=[
                    file_search(self.store, self.settings.top_k, self.settings.score_threshold),
                ],
                system_prompt=prompt,
                middleware=default_stack(self.settings),
                checkpointer=SqliteSaver(conn),
            )
            self._resources = resources.pop_all()

    def ask(self, question: str, thread_id: str | None = None) -> AgentReply:
        thread_id = (thread_id or "").strip() or str(uuid4())
        with self._thread_locks_guard:
            lock = self._thread_locks.setdefault(thread_id, Lock())

        tool_calls: list[ToolCall] = []
        sources: list[Source] = []
        answer = NO_ANSWER
        # Earlier checkpoints may contain staff-only tool results.
        config = {"configurable": {"thread_id": f"public-v1:{thread_id}"}}

        # Read this run's updates so historical or summarized messages do not affect its sources.
        with lock:
            for step in self.agent.stream(
                {"messages": [HumanMessage(question)]}, config=config, stream_mode="updates"
            ):
                for message in step.get("model", {}).get("messages", []):
                    if isinstance(message, AIMessage):
                        tool_calls.extend(
                            ToolCall(name=call["name"], args=call["args"])
                            for call in message.tool_calls
                        )
                        if not message.tool_calls and message.text.strip():
                            answer = message.text
                for message in step.get("tools", {}).get("messages", []):
                    if isinstance(message, ToolMessage) and message.artifact:
                        sources.extend(message.artifact)

        return AgentReply(
            answer=answer,
            thread_id=thread_id,
            tool_calls=tool_calls,
            sources=sources,
        )

    def close(self):
        self._resources.close()

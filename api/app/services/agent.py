from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from app.services.chat import RAGService


class ClauseAgent:
    def __init__(self) -> None:
        self.rag = RAGService()

        # Capture rag in a closure — tools can't use 'self' directly
        rag = self.rag

        @tool
        def search_handbook(query: str) -> str:
            """Search the shop handbook for information relevant to the customer query."""
            results = rag.store.similarity_search_with_score(
                query=query,
                k=rag.settings.top_k,
                score_threshold=rag.settings.score_threshold,
            )
            if not results:
                return "No relevant information found in the handbook."
            return "\n\n".join(doc.page_content for doc, _ in results)

        # MemorySaver keeps the full conversation history in-memory per thread_id
        memory = MemorySaver()

        self.agent = create_react_agent(
            model=self.rag.llm,
            tools=[search_handbook],
            checkpointer=memory,
            prompt=(
                "You are a helpful Clause shop assistant. "
                "Use the search_handbook tool to look up answers from the handbook. "
                "You remember everything said earlier in this conversation. "
                "If the handbook does not cover the question, say you don't know."
            ),
        )

    def ask_stream(self, question: str, thread_id: str = "default"):
        """
        Stream the agent's response token by token.
        Yields str chunks as they arrive.
        Memory is scoped to thread_id — same thread = shared history.
        """
        config = {"configurable": {"thread_id": thread_id}}
        for chunk in self.agent.stream(
            {"messages": [HumanMessage(content=question)]},
            config=config,
            stream_mode="messages",
        ):
            # chunk is (message_chunk, metadata)
            message_chunk, metadata = chunk
            # Only stream the final AI response, not tool call internals
            if (
                metadata.get("langgraph_node") == "agent"
                and hasattr(message_chunk, "content")
                and message_chunk.content
            ):
                yield message_chunk.content

    def close(self) -> None:
        self.rag.close()

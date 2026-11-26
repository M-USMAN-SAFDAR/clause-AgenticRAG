from typing import Annotated, Any

from pydantic import Field, StringConstraints, computed_field

from app.schemas.base import Schema
from app.schemas.retrieval import Source


Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class AskRequest(Schema):
    """Body of POST /ask."""

    question: Question
    thread_id: str | None = None   # send it back to continue a conversation


class ToolCall(Schema):
    """A tool the agent requested, with its arguments."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class AgentReply(Schema):
    """What ClauseAgent.ask() returns (and what POST /ask responds with)."""

    answer: str
    thread_id: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)

    @computed_field
    @property
    def searches(self) -> list[str]:
        """Queries the agent sent to search_handbook."""
        return [
            call.args["query"]
            for call in self.tool_calls
            if call.name == "search_handbook" and isinstance(call.args.get("query"), str)
        ]

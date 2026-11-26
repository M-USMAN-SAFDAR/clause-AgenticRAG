import re
from uuid import uuid4

from langchain.agents.middleware import (
    AgentMiddleware,
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    ModelCallLimitMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    wrap_model_call,
)
from langchain.messages import AIMessage, HumanMessage, ToolMessage

from app.core.config import Settings
from app.llm.models import get_chat_model


POLICY_TERMS = re.compile(
    r"\b(?:refunds?|returns?|returning|exchanges?|warranty|warranties|"
    r"deliver(?:y|ies|ed)?|shipping|ship|payments?|cards?|instalments?|installments?|"
    r"tracking|track|order numbers?|loyalty|reward points?|personal data|privacy|"
    r"customer support|support hours|support open)\b",
    re.IGNORECASE,
)


@wrap_model_call
def require_policy_search(request, handler):
    response = handler(request)
    if any(isinstance(message, AIMessage) and message.tool_calls for message in response.result):
        return response

    for message in reversed(request.messages):
        if isinstance(message, ToolMessage) and message.name == "search_handbook":
            break
        if isinstance(message, HumanMessage):
            if POLICY_TERMS.search(message.text):
                return AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "search_handbook",
                        "args": {"query": message.text},
                        "id": uuid4().hex,
                    }],
                )
            break

    return response


def default_stack(settings: Settings) -> list[AgentMiddleware]:
    stack = [
        ModelCallLimitMiddleware(
            run_limit=settings.max_model_calls, exit_behavior="end"
        ),
        ToolCallLimitMiddleware(
            run_limit=settings.max_tool_calls
        ),
        require_policy_search,
        ContextEditingMiddleware(
            edits=[ClearToolUsesEdit(trigger=2000, keep=2)],
        ),
        SummarizationMiddleware(
            model=get_chat_model(settings),
            trigger=("tokens", settings.summary_trigger_tokens),
            keep=("messages", settings.summary_keep_messages)
        )
    ]

    return stack

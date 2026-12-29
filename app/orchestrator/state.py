from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    task_key: str
    job_id: int
    application_id: int
    payload: dict[str, Any]
    errors: list[str]

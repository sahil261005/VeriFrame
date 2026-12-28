# the shared state langgraph passes between the agents. keys that arent declared here get dropped silently

from typing import TypedDict, Dict, Any, Annotated


def merge(left, right):
    """the specialists run at the same time and each one adds its own key"""
    return {**(left or {}), **(right or {})}


def add_up(left, right):
    """adds numbers (or lists) per key, for timings and model calls since agents can run more than once"""
    total = dict(left or {})
    for key, value in (right or {}).items():
        total[key] = total[key] + value if key in total else value
    return total


class TeamState(TypedDict, total=False):
    case: Any                      # agents.case.Case with the frames and metadata
    job_id: str
    plan: Dict[str, Any]           # what the lead decided, {"first_impression": ..., "questions": {specialist: question}}
    task: Dict[str, Any]           # only set for one specialist: its name, question and if its a second look
    findings: Annotated[Dict[str, Any], merge]   # specialist name -> what it measured and thinks
    critique: Dict[str, Any]       # what the skeptic said
    report: Dict[str, Any]
    timings: Annotated[Dict[str, float], add_up]
    llm_usage: Annotated[Dict[str, Any], add_up]

import os

# turn off langsmith tracing no matter how this file gets imported, otherwise it uploads every nodes state
# including all the decoded video frames. main.py and evaluate_pipeline.py do this too
for _var in ("LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING", "LANGSMITH_TRACING"):
    os.environ[_var] = "false"
for _var in ("LANGCHAIN_API_KEY", "LANGSMITH_API_KEY"):
    os.environ.pop(_var, None)

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

import agents.event_bus as event_bus
import agents.judge as judge
import agents.llm as llm
import agents.team as team
from agents.case import Case
from agents.state import TeamState

logger = logging.getLogger(__name__)

# the graph:
#
#   lead -> specialists (all at the same time) -> skeptic -> judge
#                                                   |          ^
#                                                   +-> second look (one specialist, at most once)


def _say(state, agent, message):
    """shows up live on the progress page. "Completed", "Skipped" and "Failed" at the start mark an agent as finished"""
    if state.get("job_id"):
        event_bus.publish_event(state["job_id"], agent, message)


def _reason(e):
    """what we show the user. other errors than a missing llm are bugs, those details belong in the log"""
    return str(e) if isinstance(e, llm.LLMUnavailableError) else "something went wrong"


def _log_failure(name, e):
    if not isinstance(e, llm.LLMUnavailableError):
        logger.error(f"{name} failed: {e}", exc_info=True)


def lead_node(state):
    case, usage = state["case"], {}
    if case.signed_as_ai:
        _say(state, "Lead investigator", "Completed. The file has a valid signed label saying AI made it, no need to send the team.")
        return {"plan": {"first_impression": "The file is signed as AI generated.", "questions": {}}}

    _say(state, "Lead investigator", "Looking over the video and deciding who should work on it...")
    try:
        plan = team.make_plan(case, usage)
        impression = plan.first_impression
        questions = {a.specialist: a.question for a in plan.assignments}
    except Exception as e:  # whatever goes wrong here, the others can work without a plan
        _log_failure("lead", e)
        impression, questions = f"No plan from the lead: {_reason(e)}.", {"motion": team.SPECIALISTS["motion"]["question"]}

    # the lead can add specialists but not leave out the two that catch the most, and a face check needs a face
    # the generation specialist watches the whole video and always gets the same question, that worked best
    questions["generation"] = team.SPECIALISTS["generation"]["question"]
    if case.face_times:
        questions.setdefault("face", team.SPECIALISTS["face"]["question"])
    else:
        questions.pop("face", None)
    names = ", ".join(team.SPECIALISTS[n]["title"] for n in questions)
    _say(state, "Lead investigator", f"Completed. {impression} Sending: {names}.")
    return {"plan": {"first_impression": impression, "questions": questions}, "llm_usage": usage}


def send_team(state):
    """langgraph starts one copy of the specialist node per Send, all at the same time"""
    if not state["plan"]["questions"]:
        return "judge"
    shared = {"case": state["case"], "job_id": state.get("job_id", "")}
    tasks = [Send("specialist", {**shared, "task": {"name": n, "question": q}}) for n, q in state["plan"]["questions"].items()]
    return tasks + [Send("source", shared)]


def specialist_node(state):
    case, task, usage = state["case"], state["task"], {}
    name, question = task["name"], task["question"]
    spec = team.SPECIALISTS[name]
    title = spec["title"]
    before = task.get("finding")  # only there when the skeptic sent it back
    finding = dict(before or {"title": title, "question": question})
    _say(state, title, f"{'Second look' if before else 'Question'}: {question}")

    def on_tool(call):
        _say(state, title, f"Uses {call.tool} at {call.timestamp:g} s {call.area}".strip())

    try:
        # a second look starts from zero. when we told the specialist its first answer and that the skeptic doubts
        # it, it just gave in, also when it was right. so it doesnt know and both looks count the same
        opinion, tools = team.investigate(name, question, case, usage, on_tool, before["opinion"] if before else None)
        if before:
            finding.update(first_opinion=before["opinion"], second_look=question, confirmed=judge.confirmed(before["opinion"], opinion))
            opinion["second_score"] = opinion["fake_score"]
            opinion["fake_score"] = round((opinion["fake_score"] + before["opinion"]["fake_score"]) / 2, 3)
        finding.update(opinion=opinion, tools=finding.get("tools", []) + tools)
    except Exception as e:  # one broken specialist must not stop the whole team
        _log_failure(name, e)
        finding.setdefault("opinion", None)
        finding["error"] = _reason(e)
    if not before and name in case.measuring:
        try:
            finding["measurement"] = case.measuring[name].result()
        except Exception as e:
            logger.error(f"{name} measurement failed: {e}", exc_info=True)
            finding["measurement"], finding["error"] = None, "measurement failed"

    said = f"{finding['opinion']['summary']}" if finding.get("opinion") else f"No opinion, {finding.get('error', 'the AI did not answer')}."
    if finding.get("measurement") and not before:
        said += f" {finding['measurement']['name']}: {finding['measurement']['text']}."
    _say(state, title, f"Completed. {said}")
    return {"findings": {name: finding}, "llm_usage": usage}


def source_node(state):
    _say(state, "Source and sound", "Reading the file's credentials and checking the sound...")
    try:
        finding = team.check_source(state["case"])
    except Exception as e:
        logger.error(f"source check failed: {e}", exc_info=True)
        finding = {"summary": "The source check failed.", "error": str(e)}
    _say(state, "Source and sound", f"Completed. {finding['summary']}")
    return {"findings": {"source": finding}}


def skeptic_node(state):
    usage = {}
    if not any(f.get("opinion") for f in state["findings"].values()):
        _say(state, "Skeptic", "Skipped: there are no opinions to check.")
        return {"critique": {}}
    verdict = judge.decide(state["case"], state["findings"])[0]
    watched = (state["findings"].get("generation") or {}).get("opinion") or {}
    # nobody knows, but the one who watched the video is quite sure. then another gemini model always watches it too
    needs_second_opinion = verdict == "UNCERTAIN" and "model" in watched and watched["fake_score"] >= judge.CONFIRMED_FROM
    so_far = {"AUTHENTIC": "real", "UNCERTAIN": "nothing"}.get(verdict, "fake")
    if team.everyone_agrees(state["findings"]) == so_far:
        # then the skeptic has nothing to do, that saves about 10 seconds
        _say(state, "Skeptic", "Completed. Everyone agrees, so there is nothing to challenge.")
        return {"critique": {"summary": "Everyone agrees, so there was nothing to challenge.", "reviews": [], "send_back": "nobody"}}
    _say(state, "Skeptic", "Trying to prove the specialists wrong...")
    try:
        critique = team.review(state["case"], state["findings"], usage).model_dump()
    except Exception as e:
        _log_failure("skeptic", e)
        if not needs_second_opinion:
            _say(state, "Skeptic", f"Skipped: {_reason(e)}.")
            return {"critique": {}, "llm_usage": usage}
        critique = {"summary": "The team is not sure yet.", "reviews": [], "send_back": "nobody", "question": ""}
    if needs_second_opinion and critique["send_back"] != "generation":
        critique.update(send_back="generation", question=team.SPECIALISTS["motion"]["question"])
    back = critique["send_back"]
    # it sometimes writes "why do you say ai when the model scored 0.08", that tells the specialist what to answer
    if back != "nobody" and re.search(r"\bscore|\d\.\d", critique["question"], re.IGNORECASE):
        critique["question"] = team.SPECIALISTS["motion" if back == "generation" else back]["question"]
    if back != "nobody" and not team.worth_a_second_look(state["findings"].get(back) or {}):
        critique["send_back"] = back = "nobody"
    action = f" Sends the {team.SPECIALISTS[back]['title']} back: {critique['question']}" if back != "nobody" else ""
    _say(state, "Skeptic", f"Completed. {critique['summary']}{action}")
    return {"critique": critique, "llm_usage": usage}


def after_skeptic(state):
    back = state["critique"].get("send_back", "nobody")
    if back == "nobody":
        return "judge"
    task = {"name": back, "question": state["critique"]["question"], "finding": state["findings"][back]}
    return Send("second_look", {"case": state["case"], "job_id": state.get("job_id", ""), "task": task})


def judge_node(state):
    _say(state, "Judge", "Adding up the evidence...")
    case, findings = state["case"], state.get("findings", {})
    verdict, score, evidence, scores = judge.decide(case, findings, state.get("critique"))
    _say(state, "Judge", f"Completed. {judge.LABELS[verdict]} ({score * 100:.0f} out of 100).")
    with_notes = [f["opinion"] for f in findings.values() if f.get("opinion") and f["opinion"]["frame_notes"]]
    return {"report": {
        "verdict": verdict,
        "confidence": score,
        "is_partial_analysis": any(f.get("error") for f in findings.values()),
        "video_metadata": case.metadata,
        # the notes of the most suspicious specialist go under the frames
        "frame_level_details": {
            str(n["timestamp"]): n["note"] for n in max(with_notes, key=lambda o: o["fake_score"])["frame_notes"]
        } if with_notes else {},
        "team": {
            "lead": state["plan"],
            "findings": findings,
            "skeptic": state.get("critique") or {},
            "evidence": evidence,
            "scores": scores,
        },
    }}


def _timed(name, node):
    """measures how long a node takes. the specialists get their own names"""
    def wrapper(state):
        start = time.perf_counter()
        result = node(state)
        key = state["task"]["name"] if state.get("task") else name
        for call in result.get("llm_usage", {}).get("calls", []):
            call["agent"] = key
        return {**result, "timings": {key: round(time.perf_counter() - start, 3)}}
    return wrapper


workflow = StateGraph(TeamState)
workflow.add_node("lead", _timed("lead", lead_node))
workflow.add_node("specialist", _timed("specialist", specialist_node))
workflow.add_node("source", _timed("source", source_node))
workflow.add_node("skeptic", _timed("skeptic", skeptic_node))
workflow.add_node("second_look", _timed("second_look", specialist_node))
workflow.add_node("judge", _timed("judge", judge_node))

workflow.add_edge(START, "lead")
workflow.add_conditional_edges("lead", send_team, ["specialist", "source", "judge"])
workflow.add_edge("specialist", "skeptic")
workflow.add_edge("source", "skeptic")
workflow.add_conditional_edges("skeptic", after_skeptic, ["second_look", "judge"])
workflow.add_edge("second_look", "judge")
workflow.add_edge("judge", END)
compiled_graph = workflow.compile()


def run_pipeline(frames, metadata, job_id=None, video_path=""):
    """runs the whole team on one video and returns the report"""
    start = time.perf_counter()
    case = Case(frames, metadata, video_path)
    with ThreadPoolExecutor(max_workers=len(team.SPECIALISTS) + 1) as pool:
        # the models and the first look at the video dont need the lead, so they already start while it is still planning
        if not case.signed_as_ai:
            case.watching = pool.submit(team.first_watch, case)
            case.measuring = {
                name: pool.submit(spec["measure"], case) for name, spec in team.SPECIALISTS.items() if name != "face" or case.face_times
            }
        try:
            final = compiled_graph.invoke({"case": case, "job_id": job_id or ""})
        finally:
            llm.delete_video(case.video_part)

    report, usage = final["report"], final.get("llm_usage") or {}
    report["performance"] = {
        "pipeline_seconds": round(time.perf_counter() - start, 3),
        "stage_seconds": final.get("timings", {}),
        "llm_calls": int(usage.get("llm_calls", 0)),
        "llm_input_tokens": int(sum(v for k, v in usage.items() if k.endswith("_input_tokens"))),
        "llm_output_tokens": int(sum(v for k, v in usage.items() if k.endswith("_output_tokens"))),
        "calls": usage.get("calls", []),
        "llm_cost_usd": llm.estimate_cost_usd(usage),
    }
    return report

import logging
import os
import tempfile
from typing import List, Literal

from pydantic import BaseModel, Field

import agents.audio_agent as audio_agent
import agents.case as case_file
import agents.generative_agent as generative_agent
import agents.llm as llm
import agents.temporal_agent as temporal_agent
import agents.visual_agent as visual_agent
import preprocessing

logger = logging.getLogger(__name__)

MAX_TOOLS_PER_TURN = 3
Kind = Literal["authentic", "ai_generated", "face_swap", "altered", "unclear"]


# ---- what each agent has to answer. gemini fills these in directly

class Assignment(BaseModel):
    specialist: Literal["generation", "face", "motion"]
    question: str = Field(description="one concrete question about this video for the specialist")


class Plan(BaseModel):
    first_impression: str = Field(description="one sentence on what the video shows and what stands out")
    assignments: List[Assignment]


class ToolCall(BaseModel):
    tool: str
    timestamp: float
    area: str = ""


class FrameNote(BaseModel):
    timestamp: float
    note: str


class Opinion(BaseModel):
    # the order matters. the llm writes from top to bottom, so it has to describe what it sees before it gives a number
    summary: str = Field(description="two or three sentences with the concrete things you saw")
    impossible_detail: int = Field(description="0-100, how sure you are that you see something that cannot be real")
    overall_look: int = Field(description="0-100, how much the whole thing looks like a fake of the kind you look for")
    fake_probability: int = Field(description="0-100, your overall probability. use the whole range, avoid defaults like 5 or 95")
    claim: Kind
    frame_notes: List[FrameNote] = Field(description="one short note per keyframe")
    tool_calls: List[ToolCall] = Field(description="tools you want to use next, empty if you are done")

    def as_finding(self):
        return {"fake_score": min(100, max(0, self.fake_probability)) / 100, "claim": self.claim, "summary": self.summary,
                "frame_notes": [n.model_dump() for n in self.frame_notes]}


class Watched(BaseModel):
    summary: str = Field(description="two or three sentences with the concrete things you saw and heard")
    impossible_detail: int = Field(description="0-100, how sure you are that something moves, changes or sounds in a way that cannot be real")
    overall_look: int = Field(description="0-100, how much the whole thing looks and sounds like a generated video")
    fake_probability: int = Field(description="0-100, your overall probability. use the whole range, avoid defaults like 5 or 95")

    def as_finding(self):
        score = min(100, max(0, (self.fake_probability + self.overall_look) / 2)) / 100
        return {"fake_score": round(score, 3), "claim": "ai_generated" if score >= 0.5 else "authentic", "summary": self.summary,
                "frame_notes": []}


class Review(BaseModel):
    specialist: Literal["generation", "face", "motion"]
    support: Literal["solid", "weak", "unsupported"]
    reason: str


class Critique(BaseModel):
    reviews: List[Review]
    summary: str = Field(description="one or two sentences on where the evidence agrees and where it does not")
    send_back: Literal["nobody", "generation", "face", "motion"]
    question: str = Field(description="what the specialist you send back should check, neutral, empty for nobody")


# ---- the measurements. each specialist has one, it runs while the llm looks at the pictures

def _measure_generation(case):
    score, per_frame = generative_agent.analyze_frames(case.frames)
    high = [str(r["timestamp"]) for r in per_frame if r["generated_probability"] >= 0.5]
    return {"name": "Fine-tuned AI-video model", "score": score,
            "text": f"scored {score:.2f} (below 0.20 is typical for real videos, above 0.50 for AI), above 0.50 at: {', '.join(high) or 'no frame'}"}


def _measure_face(case):
    score, flagged, per_frame = visual_agent.analyze_frames(case.frames)
    if visual_agent.used_heuristics_only(per_frame) or visual_agent.no_faces_found(per_frame):
        return None
    return {"name": "Face-swap model", "score": score, "text": f"scored {score:.2f} (above 0.50 means a swapped face)"}


def _measure_motion(case):
    score, flagged, flow, face = temporal_agent.run_temporal_analysis(case.frames)
    if not flow and not face:
        return None
    return {"name": "Motion check", "score": score,
            "text": f"sudden jumps or face jitter at: {', '.join(map(str, flagged)) or 'no keyframe'}"}


# model is the gemini model a specialist asks first. different models dont make the same mistakes, and every
# model has its own free limit
SPECIALISTS = {
    "generation": {
        "title": "AI-generation specialist",
        "model": 0,
        "measure": _measure_generation,
        "views": case_file.keyframes,
        "tools": ["zoom", "consecutive_frames", "measure_noise"],
        "question": "Was this video made by an AI video generator?",
        "job": (
            "You check whether a video was recorded with a camera or made by an AI video generator (Sora, Veo, Kling, Wan, "
            "Runway and similar).\n"
            "Go through the frames and compare them with each other: objects or people that change shape, number or position in a "
            "way that cannot happen; hands, teeth, eyes; text and logos; patterns and small background details; shadows and "
            "reflections; how things touch each other.\n"
            "Then judge the look: AI clips are often one clean, centred, cinematic shot with perfect light, shallow focus, smooth "
            "surfaces and a generic subject. Real clips more often have clutter, awkward framing, overlays, watermarks, cuts, "
            "noise, uneven light and specific places or people."
        ),
    },
    "face": {
        "title": "Face specialist",
        "model": 1,
        "measure": _measure_face,
        "views": case_file.face_views,
        "tools": ["zoom_face", "consecutive_frames"],
        "question": "Was a face in this video swapped or changed?",
        "job": (
            "You check whether the faces in a video belong to the people in it or were swapped, edited or generated.\n"
            "Compare each face with its surroundings: a seam along the jaw or hairline, skin tone or light that does not match the "
            "neck, a face that is sharper or blurrier than the rest, eyes and teeth.\n"
            "Then compare the face over time: features that slide when the head turns, an identity that changes a little from "
            "frame to frame, flicker at the edge of the face. Makeup, beauty lighting and stage light are normal."
        ),
    },
    "motion": {
        "title": "Motion specialist",
        "model": 1,
        "measure": _measure_motion,
        "views": case_file.motion_views,
        "tools": ["consecutive_frames", "measure_motion"],
        "question": "Does everything in this video move the way it would in reality?",
        "job": (
            "You check whether things in a video move the way they would in reality. You see frames right after each other.\n"
            "Look for objects or limbs that change shape, merge, appear or vanish, feet that slide, liquids, cloth, hair or crowds "
            "that move in impossible ways, and for footage that was spliced, repeated or painted over.\n"
            "Then judge the movement as a whole: AI clips often drift slowly and evenly as if floating, real clips have shaky "
            "hands, uneven speed and motion blur. Normal cuts between scenes are not suspicious."
        ),
    },
}

# it guessed names of famous people and every specialist guessed someone else
NO_NAMES = "Never say or guess who a person is, call them for example 'the woman on the left'."
SCORING = (
    "About half of the videos you get are fake and the good fakes have no obvious mistakes, so do not default to real. "
    "Low resolution, blur and compression blocks are not evidence for either side. Only name things you can actually see. "
    + NO_NAMES
)


def make_plan(case, usage):
    """the lead looks at the video and decides who works on it and what they should find out"""
    prompt = (
        "You lead a team that finds out if a video is real, AI generated, a face swap or altered. The picture shows the keyframes "
        "in order, left to right then down. Decide which specialists should look at it and give each one a concrete question "
        "about something in this video. Most videos are real, so ask neutral questions that do not hint at an answer: ask "
        "'are the hands and the text on the sign consistent in every frame?', not 'which AI artifacts are visible?'. generation checks for AI generated video, face for swapped faces (only if there is a "
        "face), motion for things that move or change in impossible ways. Leave out specialists that cannot help here.\n"
        f"{NO_NAMES}\nFacts: {case.facts()}"
    )
    return llm.ask([prompt, case_file.overview(case)], Plan, usage, 1, quick=True)  # everyone waits for this one


def watch(question, case, usage, before=None):
    """
    the generation specialist watches the real video with sound. on 114 practice clips that told real and ai apart better
    than keyframes (auc 0.83 instead of 0.76). before is its first opinion if this is the second look, then another
    gemini model gets asked
    """
    spec = SPECIALISTS["generation"]
    prompt = (
        f"You are the {spec['title']} on a team that checks if videos are real. {spec['job']}\n{SCORING}\n"
        "You get the video itself. Also watch how things move from one moment to the next: weight, contact, speed, hands, liquids, "
        "people in the background, and things that change while they are hidden. If there is sound, check if it fits what happens. "
        "A video without sound says nothing."
    )
    models = llm.GEMINI_MODELS + [llm.SECOND_OPINION_MODEL]
    if before:
        prompt += f"\nJudge the whole video. While you do that, also check this for the team: {question}"
        # the stronger model first and the one that already answered last
        models = sorted(reversed(models), key=lambda m: m == before.get("model"))
    if not case.video_part:
        with tempfile.TemporaryDirectory() as folder:
            clip = os.path.join(folder, "clip.mp4")
            if not preprocessing.short_clip(case.video_path, clip):
                raise llm.LLMUnavailableError("the video could not be cut")
            case.video_part = llm.video_part(clip)
    answered_by = []
    opinion = llm.ask([case.video_part, prompt], Watched, usage, models=models, answered_by=answered_by).as_finding()
    return {**opinion, "model": answered_by[0]}


def first_watch(case):
    """the first look at the video always has the same question, so it can start while the lead is still planning"""
    return watch("", case, case.watch_usage)


def investigate(name, question, case, usage, on_tool, before=None):
    """
    one specialist works on its question. it gives an opinion in every answer and can ask for tools, then it
    looks at the results and answers again. returns (opinion as a dict, names of the tools it used)

    tools are optional in the first look, forcing them made the answers worse in our tests (auc 0.93 -> 0.80).
    a second look has to use them and goes to the other gemini model, so its really a second pair of eyes
    """
    if name == "generation":
        try:
            if before or not case.watching:
                return watch(question, case, usage, before), ["watch_video"]
            try:
                return case.watching.result(), ["watch_video"]
            finally:  # also when it failed, those calls count too
                usage.update(case.watch_usage)
        except Exception as e:
            logger.warning(f"nobody could watch the video, looking at the keyframes instead: {str(e)[:200]}")
    spec = SPECIALISTS[name]
    model = spec["model"] + (1 if before else 0)
    tool_rule = "Pick 1 to 3 of these tools to check it:" if before else "Tools you can ask for, at most 3, only if they could change your mind:"
    parts = [
        f"You are the {spec['title']} on a team that checks if videos are real. {spec['job']}\n{SCORING}\n"
        f"Facts: {case.facts()}\n"
        # when the question came first the specialists only answered that and forgot the rest of the video
        f"Judge the whole video. While you do that, also check this for the team: {question}\n"
        f"{tool_rule}\n" + "\n".join(case_file.TOOLS[t][1] for t in spec["tools"])
    ]
    parts += spec["views"](case)

    opinion = llm.ask(parts, Opinion, usage, model)
    calls = [c for c in opinion.tool_calls if c.tool in spec["tools"]][:MAX_TOOLS_PER_TURN]
    if not calls:
        return opinion.as_finding(), []

    parts.append(f"Your first opinion: {opinion.fake_probability} out of 100, {opinion.claim}. {opinion.summary}\nResults of your tools:")
    for c in calls:
        on_tool(c)
        text, picture = case_file.TOOLS[c.tool][0](case, c.timestamp, c.area)
        parts += [text, picture] if picture else [text]
    parts.append("Now give your final opinion. Change your mind if the results say so. Leave tool_calls empty.")
    try:
        opinion = llm.ask(parts, Opinion, usage, model)
    except llm.LLMUnavailableError:
        logger.warning(f"{name} specialist keeps its first opinion, the second call failed")
    return opinion.as_finding(), [c.tool for c in calls]


def check_source(case):
    """source and sound. plain rules, no llm, because there is nothing to interpret here"""
    p = case.provenance
    if p.get("c2pa_ai_generated"):
        signature = "valid" if p.get("c2pa_signature_valid") else "not verifiable"
        source = f"The file carries a label saying AI made it ({p.get('c2pa_generator') or 'unknown tool'}, signature {signature})."
    elif p.get("c2pa_present"):
        source = f"The file has signed credentials from {p.get('c2pa_generator') or 'an unknown tool'} that do not mention AI."
    else:
        source = "The file has no signed credentials, which is normal and says nothing either way."
    _, details, has_audio = audio_agent.run_audio_analysis(case.video_path, case.frames)
    # real recordings also get these audio remarks quite often, so the judge doesnt count them
    sound = f"Sound, only a weak hint and not counted: {details.get('summary', '')}" if has_audio else "No sound to check."
    return {"summary": f"{source} {sound}".strip(), "has_audio": has_audio, "audio": details}


def worth_a_second_look(finding):
    """a second look costs time and calls, so its only for a fake claim or a measurement that says the opposite"""
    opinion, measurement = finding.get("opinion"), finding.get("measurement")
    if not opinion:
        return False
    return opinion["fake_score"] >= 0.45 or bool(measurement and measurement["score"] >= 0.5)


# 10 of 120 real practice clips and 50 of 73 ai clips scored above this
MODEL_LEANS_TO_AI = 0.35


def everyone_agrees(findings):
    """"real" or "fake" if the opinions and the models all say the same, otherwise None"""
    opinions = [f["opinion"]["fake_score"] for f in findings.values() if f.get("opinion")]
    models = {n: findings[n]["measurement"]["score"] for n in ("generation", "face") if (findings.get(n) or {}).get("measurement")}
    if len(opinions) < 2 or "generation" not in models:
        return None
    if max(opinions) < 0.45 and max(models.values()) < 0.5:
        return "real"
    return "fake" if min(opinions) >= 0.6 and models["generation"] >= MODEL_LEANS_TO_AI else None


def review(case, findings, usage):
    """the skeptic compares the opinions with the measurements and can send one specialist back"""
    lines = []
    for name, f in findings.items():
        if name not in SPECIALISTS:
            continue
        o, m = f.get("opinion"), f.get("measurement")
        lines.append(
            f"{name}: " + (f"opinion {o['fake_score']:.2f} {o['claim']}: {o['summary']}" if o else "no opinion")
            + (f"\n  measured by the {m['name']}: {m['text']}" if m else "")
        )
    prompt = (
        "You are the skeptic on a team that checks if videos are real. Try to prove your colleagues wrong, also the ones who "
        "say real. The picture shows the keyframes in order. For each specialist say if the opinion is solid, weak (vague, or "
        "could be compression or normal footage) or unsupported (you see that it is wrong). The specialists did not know the "
        "measurements or each other's opinions. Usually nobody has to go back. Only send one back if its opinion and its "
        "measurement point in opposite directions, or if it calls the video fake for a reason you doubt. Then ask a concrete, "
        "neutral question that names what to look at. It never mentions a score and does not hint at an answer. "
        "The AI-video model gives most real videos less than 0.20 and most AI videos more than 0.50. In between it does not know, so "
        "0.30 or 0.40 contradicts nobody. The face-swap model can be fooled by makeup. The motion check only finds sudden jumps, "
        "also at normal cuts between scenes. If it finds nothing, things can still move in impossible ways.\n"
        f"Facts: {case.facts()}\nSource: {findings.get('source', {}).get('summary', '')}\n" + "\n".join(lines)
    )
    return llm.ask([prompt, case_file.overview(case)], Critique, usage)

# checks the rules of the team with a fake language model, so it needs no key, no internet and only a few seconds
# run it with: python -m unittest test_team
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import agents.faces as faces
import agents.judge as judge
import agents.llm as llm
import agents.team as team
from agents.orchestrator import run_pipeline

REAL, FAKE = 5, 95


def make_frames():
    image = np.zeros((90, 160, 3), np.uint8)
    jpeg = cv2.imencode(".jpg", image)[1]
    return [{"timestamp": float(t), "image": image, "full_jpeg": jpeg, "burst": [image] * 8, "noise_variance": 0} for t in range(3)]


class FakeModel:
    """answers like gemini would. broken is the schema that fails, tool is what the specialists ask for"""

    def __init__(self, score, send_back="nobody", broken=None, tool=None):
        self.score, self.send_back, self.broken, self.tool, self.asked = score, send_back, broken, tool, []

    def ask(self, parts, schema, usage, first_model=0, quick=False, models=None, answered_by=None):
        self.asked.append((schema, parts))
        usage["llm_calls"] = usage.get("llm_calls", 0) + 1
        if schema is self.broken:
            raise llm.LLMUnavailableError("down")
        if schema is team.Plan:
            return team.Plan(first_impression="a room", assignments=[{"specialist": "motion", "question": "does it move well?"}])
        if schema is team.Critique:
            return team.Critique(reviews=[], summary="not sure", send_back=self.send_back, question="is the hand steady?")
        if schema is team.Watched:
            answered_by.append("model a")
            return team.Watched(summary="seen", impossible_detail=0, overall_look=self.score, fake_probability=self.score)
        calls = [{"tool": self.tool, "timestamp": 0}] if self.tool else []
        return team.Opinion(summary="seen", impossible_detail=0, overall_look=0, fake_probability=self.score, claim="unclear", frame_notes=[], tool_calls=calls)


def check(model, model_score=0.05, metadata=None):
    """one whole run of the team"""
    measured = {"name": "test", "score": model_score, "text": ""}
    specialists = {name: {**spec, "measure": lambda case: measured} for name, spec in team.SPECIALISTS.items()}
    face = [(50, np.array([[80, 45]]))]
    with patch.object(llm, "ask", model.ask), patch.object(team, "SPECIALISTS", specialists), \
            patch.object(faces, "find_faces", return_value=face), \
            patch.object(team, "watch", lambda q, case, usage, before=None: watched(model, usage)):
        return run_pipeline(make_frames(), metadata or {})


def watched(model, usage):
    names = []
    return {**model.ask([], team.Watched, usage, answered_by=names).as_finding(), "model": names[0]}


class TeamTest(unittest.TestCase):
    def test_everyone_says_real(self):
        report = check(FakeModel(REAL))
        self.assertEqual(report["verdict"], "AUTHENTIC")
        self.assertFalse(report["is_partial_analysis"])

    def test_everyone_says_ai(self):
        self.assertEqual(check(FakeModel(FAKE), model_score=0.95)["verdict"], "AI_GENERATED")

    def test_broken_agents_dont_stop_the_others(self):
        for broken in (team.Plan, team.Watched, team.Opinion, team.Critique):
            with self.subTest(broken=broken.__name__):
                self.assertIn(check(FakeModel(FAKE, broken=broken), model_score=0.95)["verdict"], judge.LABELS)

    def test_without_any_answer_it_is_uncertain(self):
        with patch.object(FakeModel, "ask", side_effect=llm.LLMUnavailableError("down")):
            report = check(FakeModel(REAL))
        self.assertEqual(report["verdict"], "UNCERTAIN")
        self.assertTrue(report["is_partial_analysis"])

    def test_only_one_second_look(self):
        # the skeptic always wants to send someone back, but the graph only allows it once
        model = FakeModel(FAKE, send_back="motion", tool="consecutive_frames")
        report = check(model)
        self.assertEqual(sum("second_look" in finding for finding in report["team"]["findings"].values()), 1)
        self.assertEqual(sum(schema is team.Critique for schema, _ in model.asked), 1)
        self.assertLessEqual(report["performance"]["llm_calls"], 10)

    def test_unknown_tools_are_ignored(self):
        report = check(FakeModel(REAL, tool="delete_files"))
        self.assertEqual(report["team"]["findings"]["motion"]["tools"], [])

    def test_a_signed_ai_label_needs_no_language_model(self):
        model = FakeModel(REAL)
        report = check(model, metadata={"provenance": {"c2pa_ai_generated": True, "c2pa_signature_valid": True}})
        self.assertEqual((report["verdict"], model.asked), ("AI_GENERATED", []))

    def test_one_agent_has_limited_power(self):
        for kind, limit in judge.LIMIT.items():
            self.assertEqual(judge._points(kind, 0.999, 100, 100), limit)


class ModelCallTest(unittest.TestCase):
    def test_the_rules_go_with_every_call_and_every_call_is_written_down(self):
        client = MagicMock()
        answer = client.models.generate_content
        answer.return_value.text = '{"summary": "a", "impossible_detail": 1, "overall_look": 2, "fake_probability": 3}'
        answer.return_value.usage_metadata = MagicMock(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=0)
        broken = Exception("not json")
        answer.side_effect = [broken, answer.return_value]
        usage = {}
        with patch.object(llm, "_gemini", return_value=client), patch.dict("os.environ", {"GEMINI_API_KEY": "x"}):
            llm.ask(["look"], team.Watched, usage, models=["model a", "model b"])
        self.assertEqual(answer.call_args.kwargs["config"].system_instruction, llm.RULES)
        self.assertEqual([(c["model"], c["tokens"], c["error"]) for c in usage["calls"]],
                         [("model a", 0, "no usable answer"), ("model b", 15, "")])


if __name__ == "__main__":
    unittest.main()

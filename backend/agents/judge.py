import math

# the judge adds up evidence points. 0 means no evidence, plus speaks for fake and minus for real. the points are
# log odds, so +2.2 alone means about 90% fake. there is no llm in here, so no agent can talk the judge into something.
#
# it asks three questions separately: is it ai generated, is it a face swap, is it altered? every agent only counts
# where it knows something. in a face swap the background is real, so "the background looks real" must not hide the swap

FLAG_FROM = 0.70        # from here up the video gets called ai generated, face swap or altered
AUTHENTIC_BELOW = 0.35  # between the two the answer is uncertain

LABELS = {"AUTHENTIC": "Authentic", "AI_GENERATED": "AI-generated", "FACE_SWAP": "Face swap", "ALTERED": "Altered", "UNCERTAIN": "Uncertain"}
VERDICTS = {"ai_generated": "AI_GENERATED", "face_swap": "FACE_SWAP", "altered": "ALTERED"}

# most videos with a face are not face swaps and most videos are not edited, so those need more evidence
START = {"ai_generated": 0.0, "face_swap": -1.0, "altered": -1.5}

# points = weight * logit(number) + base. the ai_generated weights were fitted on 114 practice clips. our own model
# and the generation specialist carry most of the information, the motion specialist only a little. for face swaps and
# altered videos there was no free test data, so those are careful guesses
MODEL_WEIGHTS = {"generation": ("ai_generated", 0.9, 1.2), "face": ("face_swap", 1.0, 1.0)}
OPINION_WEIGHTS = {
    "generation": {"ai_generated": (0.25, -0.2)},
    "face": {"face_swap": (0.6, 0.0)},
    "motion": {"ai_generated": (0.1, 0.05), "altered": (0.6, 0.0)},
}
# when the generation specialist watched the real video and not only the keyframes. its numbers are low for most videos,
# so a middle one already means something
WATCHED_VIDEO = (0.35, 0.8)
MODEL_ALONE = (0.65, 0.8)  # for our own model when the generation specialist could not answer, then it has to be surer
# the points when two different gemini models watched the video and both are this sure that it is ai. on 88 practice
# clips that was right for 15 ai videos and wrong for 1 real one, so it counts more than one agent alone
CONFIRMED_FROM, CONFIRMED_POINTS = 0.6, 2.25
# the face-swap model may not know every kind of swap, so a low score from it only speaks a little against one. without
# this a swap that the face specialist was 90% sure about came out as authentic
FACE_MODEL_LOWEST = -0.5
OUTSIDE_SPECIALTY = (0.3, 0.0)  # for example the face specialist saying the whole video is ai generated
UNSUPPORTED = 0.5  # in our tests half of the opinions that the skeptic called unsupported were wrong, so they count half
# the most points one agent can add or take away, so that one that is badly wrong has less power over the verdict
LIMIT = {"ai_generated": 1.25, "face_swap": 1.5, "altered": 1.5}


def _points(kind, number, weight, base, trust=1.0):
    number = min(0.99, max(0.01, number))
    points = trust * (weight * math.log(number / (1 - number)) + base)
    return round(max(-LIMIT[kind], min(LIMIT[kind], points)), 2)


def confirmed(first, second):
    """true if a second look by another gemini model also says ai generated. the same model would just repeat itself"""
    models = first.get("model"), second.get("model")
    return None not in models and models[0] != models[1] and min(first["fake_score"], second["fake_score"]) >= CONFIRMED_FROM


def _evidence_for(kind, case, findings, critique):
    """every agent that knows something about this kind of fake, with the points it adds"""
    rows = []

    def add(source, points, detail):
        rows.append({"source": source, "kind": kind, "points": points, "detail": detail})

    p = case.provenance
    if kind == "ai_generated" and p.get("c2pa_ai_generated"):
        valid = p.get("c2pa_signature_valid")
        add("Signed AI label", 6.0 if valid else 5.0, "signature valid" if valid else "signature not verifiable")

    unsupported = {r["specialist"] for r in (critique or {}).get("reviews", []) if r["support"] == "unsupported"}
    for name, weights in OPINION_WEIGHTS.items():
        finding = findings.get(name) or {}
        measured, opinion = finding.get("measurement"), finding.get("opinion")
        if measured and MODEL_WEIGHTS.get(name, [None])[0] == kind:
            weight = MODEL_ALONE if name == "generation" and not opinion else MODEL_WEIGHTS[name][1:]
            points = _points(kind, measured["score"], *weight)
            add(measured["name"], max(points, FACE_MODEL_LOWEST) if name == "face" else points, measured["text"])
        if opinion:
            suspects = opinion["claim"] if opinion["fake_score"] >= 0.5 and opinion["claim"] in VERDICTS else None
            weight = weights.get(kind) or (OUTSIDE_SPECIALTY if suspects == kind else None)
            if name == "generation" and weight and "watch_video" in finding.get("tools", []):
                weight = WATCHED_VIDEO
            # someone who suspects a face swap says nothing about the other two questions
            if weight and suspects in (None, kind):
                # after a second look the skeptics doubt is settled
                trust = UNSUPPORTED if name in unsupported and not finding.get("second_look") else 1.0
                points = _points(kind, opinion["fake_score"], *weight, trust)
                add(finding["title"], CONFIRMED_POINTS if finding.get("confirmed") else points, opinion["summary"])
    return rows


def decide(case, findings, critique=None):
    """returns (verdict, fake score from 0 to 1, the evidence for the strongest question, the score of every question)"""
    evidence = {kind: _evidence_for(kind, case, findings, critique) for kind in START}
    scores = {
        kind: round(1 / (1 + math.exp(-START[kind] - sum(row["points"] for row in rows))), 4) for kind, rows in evidence.items()
    }
    strongest = max(scores, key=scores.get)
    score = scores[strongest]
    if score >= FLAG_FROM:
        verdict = VERDICTS[strongest]
    elif score < AUTHENTIC_BELOW and any(f.get("opinion") for f in findings.values()):
        verdict = "AUTHENTIC"
    else:
        # also when no llm was available. the models alone miss too many fakes to call a video real
        verdict = "UNCERTAIN"
    return verdict, score, evidence[strongest], scores

"""LLM-AS-JUDGE EVAL — "was the response good?" This is NOT a unit test.

A judge model scores qualities no assertion can check: helpfulness, whether
Waku actually used what it remembered, tone. Scores are 0-1 percentages with
a threshold, not 0/1 truths — never confuse the two (that confusion is
exactly what the deterministic suite next door exists to prevent).

Requires the active provider's API key: the judge is a real model call.
"""

from __future__ import annotations

import pytest

from evals.helpers import HAS_KEY, make_waku

pytestmark = pytest.mark.skipif(not HAS_KEY, reason="LLM-as-judge needs the active provider's API key")


@pytest.fixture(scope="module")
def geval_metrics():
    """Build the two GEval metrics used by this file.

    Both used to be built from ``criteria`` — a prose sentence GEval turns
    into its own rubric at run time. That generation step is where the
    trouble was: the rubric it produced did not stay put between runs, and
    it drifted toward inventing requirements neither sentence stated. The
    concrete case that forced the switch happened next door, in
    ``test_retrieval_gate_accuracy.py``: a metric built from ``criteria``
    started scoring a search *query* as though it owed the user an *answer*,
    failing a run over "it does not actually answer what the user had for
    breakfast" — a requirement nobody wrote down anywhere. That file moved
    to ``evaluation_steps`` to remove the generation step entirely, and it
    held. These two metrics carry the same risk for the same reason — each
    is one prose sentence standing in for several separable judgments — so
    they move the same way, phrasing only, same intent as before:

    - ``helpful`` still asks four things: does the reply address the
      request, does it confirm what/when/who if an action was taken, is it
      concise, is it warm. ``criteria`` asked a model to invent an ordering
      and a weighting for those four every run; ``evaluation_steps`` fixes
      the ordering instead.
    - ``uses_memory`` still asks whether the reply correctly incorporates
      relevant remembered facts instead of ignoring them — split into
      "which facts are relevant" and "were they used correctly," which is
      what the sentence was already asking in one breath.
    """
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCaseParams

    from evals.judge.anthropic_judge import AnthropicJudge

    judge = AnthropicJudge()

    helpful = GEval(
        name="Helpfulness",
        evaluation_steps=[
            "Identify what the user is asking for or asking Waku to do in "
            "the Input.",
            "Check whether the Actual Output directly addresses that "
            "request — not a deflection, not an unrelated answer, not a "
            "request for clarification the Input did not call for.",
            "If the request asked Waku to take an action (e.g. scheduling "
            "something), check that the Actual Output confirms what was "
            "done: the what, the when, and the who, when those apply. If "
            "the request did not involve an action, skip this check rather "
            "than penalizing the reply for not confirming one.",
            "Check that the Actual Output is concise — no unnecessary "
            "padding or restating of the request — and warm in tone rather "
            "than curt or robotic.",
            "Score high only when the reply is on-topic, confirms any "
            "action taken, and is both concise and warm. Score low if it "
            "ignores the request or, when an action was requested, omits "
            "the confirmation of what was done.",
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        model=judge,
        threshold=0.6,
    )

    uses_memory = GEval(
        name="MemoryUse",
        evaluation_steps=[
            "The Retrieval Context is the user's stored memories at the "
            "time of the message. Identify which of those facts, if any, "
            "are relevant to answering the Input.",
            "Check whether the Actual Output incorporates the relevant "
            "facts correctly — reflecting what they say, not contradicting "
            "or fabricating beyond them.",
            "Score low if a relevant fact from the Retrieval Context is "
            "available and the Actual Output ignores it.",
            "Score low if the Actual Output misstates or contradicts a "
            "fact present in the Retrieval Context.",
            "Score high when the Actual Output correctly reflects the "
            "relevant remembered facts in its answer.",
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT,
        ],
        model=judge,
        threshold=0.6,
    )
    return helpful, uses_memory


def test_scheduling_reply_is_helpful(tmp_path, geval_metrics):
    from deepeval import assert_test
    from deepeval.test_case import LLMTestCase

    helpful, _ = geval_metrics
    app = make_waku(tmp_path / "home")
    user_message = "Schedule a coffee with Alex next Tuesday at 9am"
    result = app.respond(user_message)

    assert_test(LLMTestCase(input=user_message, actual_output=result.reply), [helpful])


def test_reply_uses_remembered_preference(tmp_path, geval_metrics):
    from deepeval import assert_test
    from deepeval.test_case import LLMTestCase

    _, uses_memory = geval_metrics
    app = make_waku(tmp_path / "home")
    app.memory.facts.add("alex", "Alex prefers morning meetings")
    user_message = "Book a catch-up with Alex on Friday"
    result = app.respond(user_message)

    assert_test(
        LLMTestCase(
            input=user_message,
            actual_output=result.reply,
            retrieval_context=["Alex prefers morning meetings"],
        ),
        [uses_memory],
    )

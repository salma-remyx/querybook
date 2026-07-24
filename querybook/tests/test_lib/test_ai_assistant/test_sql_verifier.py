"""Tests for the LLM-as-a-Verifier SQL verifier and its TEXT_TO_SQL wiring.

These tests exercise the integration through the existing call-site module
``lib.ai_assistant.base_ai_assistant`` (plus the verifier's own math) using a
fake logprobs-capable LLM, so they run without network access or an API key.
"""

from langchain_core.messages import AIMessage

from const.ai_assistant import AICommandType
from lib.ai_assistant.base_ai_assistant import BaseAIAssistant
from lib.ai_assistant.sql_verifier import (
    SQLVerifier,
    build_scale,
    discrete_fallback,
    expected_score,
)


class _FakeScoringLLM:
    """Stand-in for a logprobs-capable chat model (e.g. ChatOpenAI).

    Returns a fixed scoring response with a synthetic top_logprobs distribution
    at the first generated token, mirroring the langchain-openai message shape.
    """

    def __init__(self, top_logprobs, content="5\nJoins the correct tables."):
        self._top_logprobs = top_logprobs
        self._content = content

    def bind(self, **kwargs):
        return self

    def invoke(self, messages, **kwargs):
        return AIMessage(
            content=self._content,
            additional_kwargs={
                "logprobs": {
                    "content": [
                        {
                            "token": "5",
                            "logprob": 0.0,
                            "top_logprobs": self._top_logprobs,
                        }
                    ]
                }
            },
        )


class _FakeGenLLM:
    """Stand-in that returns a JSON generation (for the wiring test)."""

    def bind(self, **kwargs):
        return self

    def invoke(self, prompt_text, **kwargs):
        return AIMessage(content='{"query": "SELECT 1"}')


class _RecordingSocket:
    def __init__(self):
        self.sent = []

    def send_data(self, data):
        self.sent.append(data)

    def close(self):
        pass


class _ConcreteAssistant(BaseAIAssistant):
    """Minimal concrete BaseAIAssistant whose LLM is injected for tests."""

    @property
    def name(self):
        return "test"

    def _get_token_count(self, ai_command, prompt):
        return len(prompt)

    def _get_context_length_by_model(self, model_name):
        return 10_000

    def _get_llm(self, ai_command, prompt_length):
        return self._fake_llm


# --- verifier math (unit checks on the new module) ---


def test_expected_score_renormalizes_over_candidate_tokens():
    scale = build_scale(2)  # {"1": 0.5, "2": 1.0}
    # Equal logprobs -> midpoint of the two candidate values = 0.75.
    score = expected_score(
        [{"token": "1", "logprob": -1.0}, {"token": "2", "logprob": -1.0}], scale
    )
    assert abs(score - 0.75) < 1e-9


def test_expected_score_is_none_without_candidate_tokens():
    assert expected_score([{"token": "x", "logprob": -1.0}], build_scale(5)) is None


def test_discrete_fallback_uses_first_line():
    assert discrete_fallback("4\nLooks fine.", build_scale(5)) == 0.8
    assert discrete_fallback("no number here", build_scale(5)) is None


# --- integration through the existing call-site module ---


def test_verify_sql_query_uses_continuous_expected_score():
    top_logprobs = [
        {"token": "5", "logprob": -0.2},
        {"token": "4", "logprob": -1.5},
    ]
    scale = build_scale(5)
    expected = round(expected_score(top_logprobs, scale), 4)

    assistant = _ConcreteAssistant()
    assistant.set_config({"text_to_sql": {"model_args": {"model_name": "x"}}})
    assistant._fake_llm = _FakeScoringLLM(top_logprobs)

    result = assistant._verify_sql_query(
        dialect="hive",
        question="how many users",
        table_schemas="users(id INT)",
        query="SELECT COUNT(*) FROM users",
    )

    assert result is not None
    # The continuous score is the expected value over the logit distribution,
    # not the discrete "5" the model emitted.
    assert result["score"] == expected
    assert "correctness" in result["criteria_scores"]
    assert result["score"] != build_scale(5)["5"]
    assert result["feedback"]


def test_verify_sql_query_returns_none_on_failure():
    class _BoomLLM:
        def bind(self, **kwargs):
            raise RuntimeError("no logprobs support")

        def invoke(self, messages, **kwargs):
            raise RuntimeError("boom")

    assistant = _ConcreteAssistant()
    assistant.set_config({"default": {"model_args": {"model_name": "x"}}})
    assistant._fake_llm = _BoomLLM()

    assert (
        assistant._verify_sql_query(
            dialect="hive",
            question="q",
            table_schemas="t(a)",
            query="SELECT 1",
        )
        is None
    )


def test_run_prompt_and_send_applies_on_response_wiring():
    assistant = _ConcreteAssistant()
    assistant.set_config({"default": {"model_args": {"model_name": "x"}}})
    assistant._fake_llm = _FakeGenLLM()
    socket = _RecordingSocket()

    def attach_verification(response):
        response["verification"] = {"score": 0.9}
        return response

    assistant._run_prompt_and_send(
        socket=socket,
        command=AICommandType.TEXT_TO_SQL,
        llm=assistant._fake_llm,
        prompt_text="ignored",
        on_response=attach_verification,
    )

    sent = socket.sent[-1]
    assert sent["query"] == "SELECT 1"
    assert sent["verification"] == {"score": 0.9}


def test_run_prompt_and_send_is_unchanged_without_on_response():
    assistant = _ConcreteAssistant()
    assistant.set_config({"default": {"model_args": {"model_name": "x"}}})
    assistant._fake_llm = _FakeGenLLM()
    socket = _RecordingSocket()

    assistant._run_prompt_and_send(
        socket=socket,
        command=AICommandType.TEXT_TO_SQL,
        llm=assistant._fake_llm,
        prompt_text="ignored",
    )

    assert socket.sent[-1] == {"query": "SELECT 1"}


def test_verifier_decomposes_criteria_and_averages_evaluations():
    top_logprobs = [{"token": "5", "logprob": 0.0}]
    llm = _FakeScoringLLM(top_logprobs)

    verifier = SQLVerifier(
        llm=llm,
        granularity=5,
        criteria=["correctness", "efficiency"],
        num_evaluations=2,
    )
    result = verifier.verify(
        dialect="hive",
        question="q",
        table_schemas="t(a)",
        query="SELECT 1",
    )

    assert set(result.criteria_scores) == {"correctness", "efficiency"}
    assert result.score == 1.0
    assert result.num_evaluations == 2

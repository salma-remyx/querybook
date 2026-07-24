"""Training-free SQL verification via LLM-as-a-Verifier scoring.

Adapted from "LLM-as-a-Verifier: A General-Purpose Verification Framework"
(arXiv:2607.05391). The paper's core contribution is a *training-free*
verifier that, instead of prompting an LLM to emit a *discrete* judgement,
computes a *continuous* score as the expectation over the distribution of
scoring-token logits. That probabilistic, continuous scoring separates good
from bad candidates far more finely than a discrete judge, and it scales
along three orthogonal axes:

  1. score granularity      - more candidate score tokens -> finer separation
  2. repeated evaluation    - averaging multiple samples -> variance reduction
  3. criteria decomposition - scoring per criterion then combining
                              -> complexity reduction

This module ports that core mechanism onto Querybook's AI-generated SQL.
Given a generated query and its context, it asks the assistant LLM to emit a
single scoring token, reads back the logit distribution over the candidate
score tokens (``logprobs`` / ``top_logprobs``), and returns a calibrated
continuous quality score plus a feedback sentence.

Intentionally out of scope (cut as separate/downstream work): the paper's
benchmark leaderboards (Terminal-Bench / SWE-Bench style evaluation) and the
RL feedback-loop results. Evaluation against human ratings belongs in a
follow-up PR; this module provides the verifier capability itself.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from langchain_core.messages import HumanMessage

from .prompts.sql_verify_prompt import SQL_VERIFY_PROMPT


def build_scale(granularity: int) -> Dict[str, float]:
    """Map ``1..granularity`` score tokens onto continuous values in (0, 1].

    Finer granularity is the paper's first scaling axis: more candidate score
    tokens yield a more separated, calibrated continuous score.
    """
    return {str(level): level / granularity for level in range(1, granularity + 1)}


def expected_score(
    top_logprobs: Optional[List[dict]], scale: Dict[str, float]
) -> Optional[float]:
    """Continuous score = E[value] over the renormalized scoring-token distribution.

    ``top_logprobs`` is the model's top-K logit distribution at the scoring
    position (``[{token, logprob}, ...]``). We restrict to the candidate score
    tokens, renormalize their probabilities, and take the expectation of their
    mapped values. Returns None when no candidate score token is present (the
    caller then falls back to the discrete emitted token).
    """
    pairs = []
    for entry in top_logprobs or []:
        token = (entry.get("token") or "").strip()
        logprob = entry.get("logprob")
        if token in scale and logprob is not None:
            pairs.append((float(logprob), scale[token]))

    if not pairs:
        return None

    max_logprob = max(logprob for logprob, _ in pairs)
    weights = [math.exp(logprob - max_logprob) for logprob, _ in pairs]
    total = sum(weights)
    return sum(weight * value for weight, (_, value) in zip(weights, pairs)) / total


def first_token_top_logprobs(message) -> List[dict]:
    """Return the top_logprobs of the first generated (scoring) token.

    Reads defensively from both ``additional_kwargs`` (where langchain-openai
    places them) and ``response_metadata`` so the verifier is robust across
    providers/versions.
    """
    logprobs = (message.additional_kwargs.get("logprobs") or {}).get("content") or []
    if not logprobs:
        metadata = message.response_metadata.get("logprobs") or {}
        logprobs = metadata.get("content") or []
    if not logprobs:
        return []
    return logprobs[0].get("top_logprobs") or []


def discrete_fallback(content: str, scale: Dict[str, float]) -> Optional[float]:
    """Naive discrete judge: the first score token found on the first line.

    This is exactly the discrete scoring the paper improves upon; it is only
    used when logprobs are unavailable (e.g. a provider without logit access).
    """
    first_line = content.split("\n", 1)[0]
    for token, value in scale.items():
        if token in first_line:
            return value
    return None


@dataclass
class VerificationResult:
    score: Optional[float]
    criteria_scores: Dict[str, float] = field(default_factory=dict)
    feedback: str = ""
    granularity: int = 5
    num_evaluations: int = 1

    def to_dict(self) -> dict:
        return {
            "score": self.score,
            "criteria_scores": self.criteria_scores,
            "feedback": self.feedback,
            "granularity": self.granularity,
            "num_evaluations": self.num_evaluations,
        }


class SQLVerifier:
    """Training-free verifier producing a continuous score + feedback for SQL.

    Args:
        llm: a LangChain chat model (e.g. ``ChatOpenAI``). Logprobs are enabled
            via ``llm.bind(logprobs=True, top_logprobs=...)`` wherever the model
            supports it; providers without logit access degrade gracefully to
            discrete scoring.
        granularity: number of candidate score tokens (scaling axis 1).
        criteria: verification criteria scored independently and averaged
            (scaling axis 3: criteria decomposition).
        num_evaluations: samples averaged per criterion (scaling axis 2:
            repeated evaluation).
        top_logprobs: how many alternative tokens to read back per position.
    """

    def __init__(
        self,
        llm,
        granularity: int = 5,
        criteria: Optional[List[str]] = None,
        num_evaluations: int = 1,
        top_logprobs: int = 20,
    ):
        self._llm = llm
        self._granularity = granularity
        self._criteria = criteria or ["correctness"]
        self._num_evaluations = num_evaluations
        self._top_logprobs = top_logprobs

    def verify(
        self,
        *,
        dialect: str,
        question: str,
        table_schemas,
        query: str,
    ) -> VerificationResult:
        scale = build_scale(self._granularity)
        criteria_scores: Dict[str, float] = {}
        feedbacks: List[str] = []

        for criterion in self._criteria:
            prompt = SQL_VERIFY_PROMPT.format(
                dialect=dialect,
                question=question,
                table_schemas=table_schemas,
                query=query,
                criterion=criterion,
                max_score=self._granularity,
            )
            scores: List[float] = []
            criterion_feedback = ""
            for _ in range(self._num_evaluations):
                message = self._invoke_with_logprobs(prompt)
                score, feedback = self._extract(message, scale)
                if score is not None:
                    scores.append(score)
                if feedback and not criterion_feedback:
                    criterion_feedback = feedback

            if scores:
                criteria_scores[criterion] = round(sum(scores) / len(scores), 4)
            if criterion_feedback:
                feedbacks.append(f"{criterion}: {criterion_feedback}")

        overall = (
            round(sum(criteria_scores.values()) / len(criteria_scores), 4)
            if criteria_scores
            else None
        )
        return VerificationResult(
            score=overall,
            criteria_scores=criteria_scores,
            feedback=" | ".join(feedbacks),
            granularity=self._granularity,
            num_evaluations=self._num_evaluations,
        )

    def _invoke_with_logprobs(self, prompt: str):
        """Invoke the LLM with logprobs enabled, degrading gracefully if unsupported."""
        messages = [HumanMessage(content=prompt)]
        try:
            bound = self._llm.bind(logprobs=True, top_logprobs=self._top_logprobs)
        except Exception:
            bound = self._llm
        try:
            return bound.invoke(messages)
        except Exception:
            # Provider/kwargs do not support logprobs -> discrete fallback path.
            return self._llm.invoke(messages)

    @staticmethod
    def _extract(message, scale: Dict[str, float]):
        content = message.content if isinstance(message.content, str) else ""
        _, _, rest = content.partition("\n")
        feedback = rest.strip()

        score = expected_score(first_token_top_logprobs(message), scale)
        if score is None:
            score = discrete_fallback(content, scale)
        return score, feedback

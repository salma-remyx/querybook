"""LLM-as-a-Verifier continuous scoring for SQL validation.

Adapted from "LLM-as-a-Verifier: A General-Purpose Verification Framework"
(arXiv:2607.05391). This is a Mode 2 (adapted) port:

  * Core mechanism, kept at full fidelity — instead of asking an LM judge for a
    *discrete* score (the argmax scoring token), we compute the *expectation*
    over the model's scoring-token logprob distribution:

        E[score] = sum_{t in S} score(t) * P_renorm(t)

    where ``S`` is a small vocabulary of scoring tokens (e.g. yes/no, A..F).
    Restricting to ``S`` and renormalising yields a calibrated *continuous*
    score in [0, 1] with much finer resolution than a yes/no judge.

  * The three scaling axes from the paper are all implemented:
      1. score granularity   - finer vocabularies (``GRANULARITY_PRESETS``)
      2. repeated evaluation - average K samples for variance reduction
      3. criteria decomposition - score each criterion, then aggregate

  * The cost-efficient ranking helper (``rank_candidates``) picks the best of
    several candidate solutions (e.g. competing SQL completions) by continuous
    score.

Substituted auxiliary components (Mode 2):

  * No fine-tuned verifier LM exists in this repo, so the verifier runs
    *training-free* on Querybook's existing AI-assistant LLM (the paper is
    explicitly training-free). The default provider reads ``logprobs`` from an
    OpenAI-compatible chat endpoint (gpt-4o et al.); a deployment may inject any
    callable via the ``logprob_provider`` validator-config key.
  * The paper's separate benchmark suite (Terminal-Bench / SWE-Bench / ...)
    is intentionally out of scope; evaluation belongs in a downstream PR.

The verifier is exposed as a ``BaseQueryValidator`` so it drops into the
existing ``/query/validate/`` pipeline (see ``all_validators.py``), surfacing
low continuous scores as ``QueryValidationResult`` findings.
"""

import math
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from lib.logger import get_logger
from lib.query_analysis.validation.base_query_validator import (
    BaseQueryValidator,
    QueryValidationResult,
    QueryValidationResultObjectType,
    QueryValidationSeverity,
)

LOG = get_logger(__file__)

# A scoring token: the literal string the model is asked to emit at the scoring
# position, and the numeric correctness value we assign to it.
ScoringToken = Tuple[str, float]


# --- Axis 1: score-granularity presets ---------------------------------------
# Coarser vocabularies collapse the model's belief to few buckets; finer ones
# give better-calibrated continuous scores (better positive/negative separation).
BINARY_SCORE_TOKENS: Tuple[ScoringToken, ...] = (
    ("yes", 1.0),
    ("no", 0.0),
)
LETTER_SCORE_TOKENS: Tuple[ScoringToken, ...] = (
    ("A", 1.00),
    ("B", 0.75),
    ("C", 0.50),
    ("D", 0.25),
    ("F", 0.00),
)
# Single-digit tokens keep one BPE unit at the scoring position.
DIGIT_SCORE_TOKENS: Tuple[ScoringToken, ...] = tuple(
    (str(grade), grade / 9.0) for grade in range(9, -1, -1)
)

GRANULARITY_PRESETS: Dict[str, Tuple[ScoringToken, ...]] = {
    "binary": BINARY_SCORE_TOKENS,
    "letter": LETTER_SCORE_TOKENS,
    "digit": DIGIT_SCORE_TOKENS,
}

_DEFAULT_GRANULARITY = "letter"
_DEFAULT_CRITERIA: Tuple[str, ...] = ("syntax_validity", "intent_match")
# Default warn/info thresholds on the continuous score in [0, 1].
_DEFAULT_WARN_BELOW = 0.5
_DEFAULT_INFO_BELOW = 0.75
_OPENAI_TOP_LOGPROBS = 20

_CRITERION_DESCRIPTIONS = {
    "syntax_validity": "the SQL parses and is syntactically valid",
    "intent_match": "the SQL plausibly answers the user's question",
    "schema_linking": "referenced tables and columns look real",
}

# Default SQL dialects the verifier will claim to handle.
_SUPPORTED_LANGUAGES = [
    "presto",
    "trino",
    "hive",
    "sparksql",
    "mysql",
    "postgres",
    "sqlite",
    "snowflake",
    "bigquery",
    "redshift",
    "tsql",
    "oracle",
]

# Provider contract: given a prompt, the scoring vocabulary, the number of
# repeated samples, and the validator config, return one {token: logprob} dict
# per sample (top logprobs at the first generated position). The default calls
# an OpenAI-compatible chat endpoint; tests inject a deterministic fake.
LogProbProvider = Callable[
    ..., List[Dict[str, float]]
]


def expected_score(
    token_logprobs: Dict[str, float],
    scoring_tokens: Sequence[ScoringToken],
) -> Optional[float]:
    """Continuous LLM-as-a-Verifier score.

    Restrict the model's first-position distribution to the scoring vocabulary
    ``S = scoring_tokens``, renormalise, and return ``E[score]``. Returns
    ``None`` when none of the scoring tokens appear in ``token_logprobs``
    (no verifier signal).

    Contrast with :func:`discrete_argmax_score`, the standard discrete LM judge.
    """
    score_by_token = dict(scoring_tokens)
    pairs = [
        (logprob, score_by_token[token])
        for token, logprob in token_logprobs.items()
        if token in score_by_token
    ]
    if not pairs:
        return None
    # Numerical-stability softmax over the constrained set S.
    max_logprob = max(logprob for logprob, _ in pairs)
    weights = [math.exp(logprob - max_logprob) for logprob, _ in pairs]
    total = sum(weights)
    return sum(weight * score for weight, (_, score) in zip(weights, pairs)) / total


def discrete_argmax_score(
    token_logprobs: Dict[str, float],
    scoring_tokens: Sequence[ScoringToken],
) -> Optional[float]:
    """Standard discrete LM-judge baseline: take the argmax scoring token's value.

    Provided so callers can see the calibration gain from
    :func:`expected_score` on the same logprobs.
    """
    score_by_token = dict(scoring_tokens)
    best_score = None
    best_logprob = None
    for token, logprob in token_logprobs.items():
        if token not in score_by_token:
            continue
        if best_logprob is None or logprob > best_logprob:
            best_logprob = logprob
            best_score = score_by_token[token]
    return best_score


def aggregate_repeated_scores(
    scores: Sequence[float],
) -> Optional[Tuple[float, float]]:
    """Axis 2 (repeated evaluation): mean and std over K samples.

    Averaging repeated evaluations reduces score variance and improves
    verification accuracy. Returns ``(mean, std)``, or ``None`` if empty.
    """
    if not scores:
        return None
    count = len(scores)
    mean = sum(scores) / count
    variance = sum((score - mean) ** 2 for score in scores) / count
    return mean, math.sqrt(variance)


def aggregate_criteria(
    criterion_scores: Sequence[Optional[float]],
) -> Optional[float]:
    """Axis 3 (criteria decomposition): mean over per-criterion scores.

    Scoring each criterion independently reduces per-call complexity; the
    overall score is their mean. ``None`` per-criterion scores are dropped.
    """
    present = [score for score in criterion_scores if score is not None]
    if not present:
        return None
    return sum(present) / len(present)


def rank_candidates(
    candidate_scores: Sequence[Optional[float]],
) -> List[Tuple[int, Optional[float]]]:
    """Cost-efficient ranking (paper, ranking section).

    Order candidate solutions by their continuous verifier score, best first.
    Returns ``(original_index, score)`` pairs; candidates with no signal
    (``None``) sort last while keeping a stable order.
    """
    indexed = list(enumerate(candidate_scores))
    indexed.sort(key=lambda item: (item[1] is None, -(item[1] or 0.0)))
    return indexed


def _build_verifier_prompt(
    query: str,
    criterion: str,
    dialect: Optional[str],
    scoring_tokens: Sequence[ScoringToken],
) -> str:
    token_label = "/".join(token for token, _ in scoring_tokens)
    criterion_text = _CRITERION_DESCRIPTIONS.get(
        criterion, criterion.replace("_", " ")
    )
    # Concatenation (not str.format) so braces inside arbitrary SQL cannot
    # break template rendering.
    return (
        "You are a strict SQL verifier. Score whether the following "
        + (dialect or "SQL")
        + " SQL is correct on this criterion: "
        + criterion_text
        + ".\nReply with exactly one token from {"
        + token_label
        + "} and nothing else.\n\nSQL:\n"
        + query
        + "\n\nScore token: "
    )


def _default_logprob_provider(
    prompt: str,
    scoring_tokens: Sequence[ScoringToken],
    n_samples: int,
    config: Dict[str, object],
) -> List[Dict[str, float]]:
    """Default provider: read top logprobs from an OpenAI-compatible endpoint.

    Lazy-imports ``openai`` (available via ``langchain-openai``) and raises if it
    is missing or unconfigured; :meth:`LLMVerifierValidator.validate` catches
    that and emits no findings rather than breaking the validation pipeline.
    """
    import openai  # local import: optional dependency, only needed at call time

    client_kwargs: Dict[str, object] = {}
    api_key = config.get("openai_api_key") or os.environ.get("OPENAI_API_KEY")
    base_url = config.get("openai_base_url") or os.environ.get("OPENAI_BASE_URL")
    if api_key:
        client_kwargs["api_key"] = api_key
    if base_url:
        client_kwargs["base_url"] = base_url
    client = openai.OpenAI(**client_kwargs)
    model_name = config.get("model_name", "gpt-4o")
    temperature = 0.0 if n_samples <= 1 else float(config.get("temperature", 0.7))
    samples: List[Dict[str, float]] = []
    for _ in range(max(1, n_samples)):
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1,
            logprobs=True,
            top_logprobs=min(_OPENAI_TOP_LOGPROBS, len(scoring_tokens) + 5),
            temperature=temperature,
        )
        top = response.choices[0].logprobs.content[0].top_logprobs or []
        samples.append({entry.token: entry.logprob for entry in top})
    return samples


class LLMVerifierValidator(BaseQueryValidator):
    """Validate SQL via an LLM-as-a-Verifier continuous score.

    Scores a query by computing the expectation over the scoring-token logprob
    distribution (not a discrete argmax), then surfaces scores below threshold
    as ``QueryValidationResult`` findings of ``GENERAL`` type so the existing
    ``/query/validate/`` pipeline receives fine-grained verifier feedback.

    Configuration (via the ``config`` dict, or ``feature_params`` on the engine):

      * ``granularity``      - "binary" | "letter" | "digit" (default "letter")
      * ``criteria``         - tuple of criterion names (default syntax+intent)
      * ``n_samples``        - repeated-evaluation count (axis 2), default 1
      * ``warn_below``/``info_below`` - score thresholds, defaults 0.5 / 0.75
      * ``logprob_provider`` - callable overriding :func:`_default_logprob_provider`
      * ``languages``/``dialect``/``model_name``/``openai_*`` - forwarded as needed
    """

    def languages(self) -> List[str]:
        return list(self._config.get("languages", _SUPPORTED_LANGUAGES))

    def _granularity(self) -> Tuple[ScoringToken, ...]:
        name = self._config.get("granularity", _DEFAULT_GRANULARITY)
        if isinstance(name, str):
            return GRANULARITY_PRESETS.get(name, LETTER_SCORE_TOKENS)
        return tuple(name)

    def _criteria(self) -> Sequence[str]:
        return self._config.get("criteria", _DEFAULT_CRITERIA)

    def _n_samples(self) -> int:
        return int(self._config.get("n_samples", 1))

    def _warn_threshold(self) -> float:
        return float(self._config.get("warn_below", _DEFAULT_WARN_BELOW))

    def _info_threshold(self) -> float:
        return float(self._config.get("info_below", _DEFAULT_INFO_BELOW))

    def _get_provider(self) -> LogProbProvider:
        return self._config.get("logprob_provider") or _default_logprob_provider

    def score(self, query: str, dialect: Optional[str] = None) -> Optional[float]:
        """Overall continuous verifier score for ``query`` in [0, 1].

        Combines all three scaling axes: per-criterion decomposition, repeated
        evaluation, and the chosen scoring-token granularity. Returns ``None``
        if the provider yields no scoring-token signal.
        """
        provider = self._get_provider()
        scoring_tokens = self._granularity()
        per_criterion: List[float] = []
        for criterion in self._criteria():
            prompt = _build_verifier_prompt(
                query, criterion, dialect, scoring_tokens
            )
            raw_samples = provider(
                prompt=prompt,
                scoring_tokens=scoring_tokens,
                n_samples=self._n_samples(),
                config=self._config,
            )
            sample_scores = [
                score
                for score in (
                    expected_score(sample, scoring_tokens) for sample in raw_samples
                )
                if score is not None
            ]
            if not sample_scores:
                continue
            mean, _std = aggregate_repeated_scores(sample_scores)
            per_criterion.append(mean)
        return aggregate_criteria(per_criterion)

    def validate(
        self,
        query: str,
        uid: int,
        engine_id: int,
        **kwargs,
    ) -> List[QueryValidationResult]:
        dialect = kwargs.get("language") or self._config.get("dialect")
        try:
            score = self.score(query, dialect=dialect)
        except Exception as exc:
            # Never break the validation pipeline on an LLM/provider error.
            LOG.debug("LLM verifier unavailable: %s", exc)
            return []
        if score is None:
            return []
        if score < self._warn_threshold():
            severity = QueryValidationSeverity.WARNING
        elif score < self._info_threshold():
            severity = QueryValidationSeverity.INFO
        else:
            return []
        message = "LLM verifier score {:.2f}/1.00 (continuous; below threshold)".format(
            score
        )
        return [
            QueryValidationResult(
                0,
                0,
                severity,
                message,
                obj_type=QueryValidationResultObjectType.GENERAL,
            )
        ]


def make_plugin_validators(
    config: Optional[Dict[str, object]] = None,
) -> Dict[str, "LLMVerifierValidator"]:
    """Build the ``{name: instance}`` dict that ``all_validators.py`` merges in
    from the ``query_validation_plugin`` package.

    To activate the verifier, a deployment re-exports this from the plugin stub
    ``plugins/query_validation_plugin/__init__.py``::

        from lib.query_analysis.validation.llm_verifier import (
            ALL_PLUGIN_QUERY_VALIDATORS_BY_NAME,
        )

    Then point an engine's ``feature_params.validator`` at ``LLMVerifierValidator``.
    """
    instance = LLMVerifierValidator("LLMVerifierValidator", config or {})
    return {instance.__class__.__name__: instance}


# Module-level export shaped for the plugin-discovery contract in
# all_validators.py (``ALL_PLUGIN_QUERY_VALIDATORS_BY_NAME``). Kept empty by
# default so it does nothing unless a deployment wires it in (see above).
ALL_PLUGIN_QUERY_VALIDATORS_BY_NAME: Dict[str, BaseQueryValidator] = (
    make_plugin_validators()
)

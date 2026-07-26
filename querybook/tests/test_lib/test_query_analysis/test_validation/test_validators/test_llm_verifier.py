import math
from unittest import TestCase

from lib.query_analysis.validation import all_validators
from lib.query_analysis.validation.base_query_validator import (
    BaseQueryValidator,
    QueryValidationResultObjectType,
    QueryValidationSeverity,
)
from lib.query_analysis.validation.llm_verifier import (
    ALL_PLUGIN_QUERY_VALIDATORS_BY_NAME,
    BINARY_SCORE_TOKENS,
    DIGIT_SCORE_TOKENS,
    GRANULARITY_PRESETS,
    LETTER_SCORE_TOKENS,
    LLMVerifierValidator,
    aggregate_criteria,
    aggregate_repeated_scores,
    discrete_argmax_score,
    expected_score,
    make_plugin_validators,
    rank_candidates,
)


def _provider_returning(sample):
    """Build a deterministic logprob provider that always returns `sample`."""

    def provider(prompt, scoring_tokens, n_samples, config):
        return [sample for _ in range(max(1, n_samples))]

    return provider


class ExpectedScoreTestCase(TestCase):
    def test_binary_expectation_matches_hand_computation(self):
        # P(yes) = e^-0.4 / (e^-0.4 + e^-1.2); E[score] = P(yes) * 1 + P(no) * 0.
        token_logprobs = {"yes": -0.4, "no": -1.2}
        p_yes = math.exp(-0.4) / (math.exp(-0.4) + math.exp(-1.2))
        self.assertAlmostEqual(
            expected_score(token_logprobs, BINARY_SCORE_TOKENS), p_yes, places=6
        )

    def test_expected_score_is_continuous_unlike_discrete_judge(self):
        # The discrete judge collapses a 69% "yes" belief to a hard 1.0; the
        # continuous LLM-as-a-Verifier score keeps the calibration.
        token_logprobs = {"yes": -0.4, "no": -1.2}
        self.assertEqual(discrete_argmax_score(token_logprobs, BINARY_SCORE_TOKENS), 1.0)
        continuous = expected_score(token_logprobs, BINARY_SCORE_TOKENS)
        self.assertLess(continuous, 1.0)
        self.assertGreater(continuous, 0.5)

    def test_non_scoring_tokens_are_dropped(self):
        base = {"yes": -0.4, "no": -1.2}
        with_noise = dict(base, maybe=-0.1, perhaps=0.0)
        self.assertAlmostEqual(
            expected_score(base, BINARY_SCORE_TOKENS),
            expected_score(with_noise, BINARY_SCORE_TOKENS),
            places=6,
        )

    def test_missing_signal_returns_none(self):
        self.assertIsNone(expected_score({"foo": 0.0}, BINARY_SCORE_TOKENS))

    def test_granularity_changes_the_continuous_score(self):
        # The same first-position logprobs, scored under a coarser vs. finer
        # vocabulary, yield different continuous scores (axis 1: granularity).
        token_logprobs = {
            "yes": -0.4,
            "no": -1.2,
            "A": -0.2,
            "B": -0.6,
            "C": -1.0,
            "D": -2.0,
            "F": -3.0,
        }
        binary = expected_score(token_logprobs, BINARY_SCORE_TOKENS)
        letter = expected_score(token_logprobs, LETTER_SCORE_TOKENS)
        self.assertIsNotNone(binary)
        self.assertIsNotNone(letter)
        self.assertNotAlmostEqual(binary, letter, places=3)

    def test_granularity_presets_are_monotonic_in_resolution(self):
        self.assertEqual(len(GRANULARITY_PRESETS["binary"]), 2)
        self.assertGreater(
            len(GRANULARITY_PRESETS["digit"]), len(GRANULARITY_PRESETS["letter"])
        )
        # digit scores evenly span [0, 1].
        digit_scores = [score for _, score in DIGIT_SCORE_TOKENS]
        self.assertEqual(min(digit_scores), 0.0)
        self.assertEqual(max(digit_scores), 1.0)


class AggregationTestCase(TestCase):
    def test_repeated_evaluation_reports_mean_and_std(self):
        mean, std = aggregate_repeated_scores([0.2, 0.4, 0.6])
        self.assertAlmostEqual(mean, 0.4, places=6)
        # population std of [0.2, 0.4, 0.6]
        self.assertAlmostEqual(std, math.sqrt(0.08 / 3), places=6)

    def test_repeated_evaluation_empty(self):
        self.assertIsNone(aggregate_repeated_scores([]))

    def test_criteria_decomposition_drops_missing(self):
        self.assertAlmostEqual(
            aggregate_criteria([0.8, None, 0.6]), 0.7, places=6
        )

    def test_criteria_decomposition_all_missing(self):
        self.assertIsNone(aggregate_criteria([None, None]))


class RankCandidatesTestCase(TestCase):
    def test_ranks_best_first_and_pushes_none_last(self):
        ranked = rank_candidates([0.2, 0.9, 0.5, None])
        self.assertEqual(
            ranked, [(1, 0.9), (2, 0.5), (0, 0.2), (3, None)]
        )


class LLMVerifierValidatorTestCase(TestCase):
    def _validator(self, sample, **config):
        defaults = {
            "granularity": "binary",
            "criteria": ("syntax_validity",),
            "n_samples": 1,
            "logprob_provider": _provider_returning(sample),
        }
        defaults.update(config)
        return LLMVerifierValidator("LLMVerifierValidator", defaults)

    def test_is_a_base_query_validator(self):
        self.assertIsInstance(self._validator({"yes": 0.0}), BaseQueryValidator)

    def test_to_dict_advertises_languages(self):
        rendered = self._validator({"yes": 0.0}).to_dict()
        self.assertEqual(rendered["name"], "LLMVerifierValidator")
        self.assertIn("presto", rendered["languages"])

    def test_validate_warns_when_score_is_low(self):
        # Strong "no" belief -> continuous score near 0 -> WARNING finding.
        validator = self._validator({"no": 0.0, "yes": -5.0})
        results = validator.validate("SELECT FROM", uid=1, engine_id=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].severity, QueryValidationSeverity.WARNING)
        self.assertEqual(results[0].type, QueryValidationResultObjectType.GENERAL)

    def test_validate_infos_in_mid_band(self):
        # ~57% "yes" -> score in [0.5, 0.75) -> INFO finding.
        validator = self._validator({"yes": -0.2, "no": -0.5})
        results = validator.validate("SELECT 1", uid=1, engine_id=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].severity, QueryValidationSeverity.INFO)

    def test_validate_silent_when_score_is_high(self):
        validator = self._validator({"yes": 0.0, "no": -5.0})
        self.assertEqual(
            validator.validate("SELECT 1", uid=1, engine_id=1), []
        )

    def test_validate_never_raises_on_provider_error(self):
        def raising_provider(prompt, scoring_tokens, n_samples, config):
            raise RuntimeError("LLM endpoint down")

        validator = LLMVerifierValidator(
            "LLMVerifierValidator",
            {
                "granularity": "binary",
                "criteria": ("syntax_validity",),
                "logprob_provider": raising_provider,
            },
        )
        self.assertEqual(
            validator.validate("SELECT 1", uid=1, engine_id=1), []
        )

    def test_score_uses_repeated_evaluation_and_criteria(self):
        # Two criteria, two samples: the overall score is the mean across
        # criteria, each of which is the mean across repeated samples.
        validator = LLMVerifierValidator(
            "LLMVerifierValidator",
            {
                "granularity": "binary",
                "criteria": ("syntax_validity", "intent_match"),
                "n_samples": 2,
                "logprob_provider": _provider_returning({"yes": -0.4, "no": -1.2}),
            },
        )
        expected = math.exp(-0.4) / (math.exp(-0.4) + math.exp(-1.2))
        self.assertAlmostEqual(validator.score("SELECT 1"), expected, places=6)


class PluginRegistryIntegrationTestCase(TestCase):
    """Exercises the wiring through the existing (non-new) all_validators
    module: the plugin-discovery dict shape and get_validator_by_name lookup
    that query_execution.py consumes at the /query/validate/ call site."""

    def setUp(self):
        # Snapshot the module-global registry so the test cannot leak state.
        self._saved = dict(all_validators.ALL_QUERY_VALIDATORS_BY_NAME)

    def tearDown(self):
        all_validators.ALL_QUERY_VALIDATORS_BY_NAME.clear()
        all_validators.ALL_QUERY_VALIDATORS_BY_NAME.update(self._saved)

    def test_make_plugin_validators_shape(self):
        registry = make_plugin_validators()
        self.assertEqual(list(registry), ["LLMVerifierValidator"])
        self.assertIsInstance(
            registry["LLMVerifierValidator"], BaseQueryValidator
        )

    def test_validator_is_found_through_existing_lookup(self):
        # This is exactly how all_validators merges a plugin dict and how
        # query_execution.perform_query_syntax_check resolves a validator.
        all_validators.ALL_QUERY_VALIDATORS_BY_NAME.update(
            ALL_PLUGIN_QUERY_VALIDATORS_BY_NAME
        )
        found = all_validators.get_validator_by_name("LLMVerifierValidator")
        self.assertIs(found, ALL_PLUGIN_QUERY_VALIDATORS_BY_NAME["LLMVerifierValidator"])
        self.assertIsInstance(found, BaseQueryValidator)

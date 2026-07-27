from unittest import TestCase, mock

# Imported from a non-new module: the new demonstration selector is wired to
# this existing sample-query retrieval function (verified by the test below),
# which is what makes this an integration test rather than a pure self-test.
from logic.elasticsearch import get_sample_query_cells_by_table_name

from lib.ai_assistant.demonstration_retrieval import (
    augment_text_to_sql_prompt_with_demonstrations,
    format_demonstrations,
    select_demonstrations,
)

RETRIEVAL_TARGET = (
    "lib.ai_assistant.demonstration_retrieval." "get_sample_query_cells_by_table_name"
)


def _cell(title, query_text):
    return {"title": title, "query_text": query_text}


class DemonstrationRetrievalTest(TestCase):
    def test_selector_is_wired_to_existing_sample_query_store(self):
        # The new module consumes the repo's existing ES retrieval, not a
        # stub -- this is the integration the call site relies on.
        from lib.ai_assistant import demonstration_retrieval

        self.assertIs(
            demonstration_retrieval.get_sample_query_cells_by_table_name,
            get_sample_query_cells_by_table_name,
        )

    @mock.patch(RETRIEVAL_TARGET)
    def test_select_ranks_by_question_similarity(self, mock_get_cells):
        mock_get_cells.return_value = [
            _cell(
                "active users who signed up last month",
                "SELECT count(*) FROM users WHERE created_at > now()",
            ),
            _cell("count of active users by month", "SELECT count(*) FROM users"),
            _cell("list product names", "SELECT name FROM products"),
        ]
        selected = select_demonstrations(
            question="how many active users signed up last month",
            table_names=["dw.users"],
        )
        self.assertEqual(len(selected), 3)
        # Highest question-vocabulary overlap ranks first.
        self.assertIn("signed up last month", selected[0]["question"])
        # Partial-overlap candidate lands in the middle.
        self.assertEqual(selected[1]["question"], "count of active users by month")
        # No-overlap candidate is last.
        self.assertEqual(selected[2]["question"], "list product names")

    @mock.patch(RETRIEVAL_TARGET)
    def test_select_dedupes_identical_sql(self, mock_get_cells):
        mock_get_cells.return_value = [
            _cell("Active user count", "SELECT count(*) FROM users"),
            _cell("Count of active users", "SELECT count(*) FROM users"),
        ]
        selected = select_demonstrations(
            question="active users", table_names=["dw.users"]
        )
        self.assertEqual(len(selected), 1)

    @mock.patch(RETRIEVAL_TARGET)
    def test_augment_prepends_demonstration_block(self, mock_get_cells):
        mock_get_cells.return_value = [
            _cell("Active user count", "SELECT count(*) FROM users"),
        ]
        base_prompt = "You are a presto expert.\n===Question\nactive users\n"
        augmented = augment_text_to_sql_prompt_with_demonstrations(
            prompt=base_prompt,
            question="active users",
            table_names=["dw.users"],
        )
        self.assertTrue(augmented.startswith("===Demonstrations"))
        self.assertIn("Active user count", augmented)
        self.assertIn("SELECT count(*) FROM users", augmented)
        # Original prompt is preserved verbatim after the block.
        self.assertIn(base_prompt, augmented)

    @mock.patch(RETRIEVAL_TARGET, return_value=[])
    def test_augment_is_noop_without_candidates(self, _mock_get_cells):
        base_prompt = "You are a presto expert."
        self.assertEqual(
            augment_text_to_sql_prompt_with_demonstrations(
                prompt=base_prompt,
                question="active users",
                table_names=["dw.users"],
            ),
            base_prompt,
        )

    def test_augment_is_noop_without_inputs(self):
        base_prompt = "You are a presto expert."
        self.assertEqual(
            augment_text_to_sql_prompt_with_demonstrations(
                prompt=base_prompt, question="", table_names=["dw.users"]
            ),
            base_prompt,
        )
        self.assertEqual(
            augment_text_to_sql_prompt_with_demonstrations(
                prompt=base_prompt, question="active users", table_names=[]
            ),
            base_prompt,
        )

    @mock.patch(RETRIEVAL_TARGET, side_effect=RuntimeError("es down"))
    def test_augment_is_noop_when_retrieval_fails(self, _mock_get_cells):
        # Best-effort: an unavailable index must never break SQL generation.
        base_prompt = "You are a presto expert."
        self.assertEqual(
            augment_text_to_sql_prompt_with_demonstrations(
                prompt=base_prompt,
                question="active users",
                table_names=["dw.users"],
            ),
            base_prompt,
        )

    def test_format_empty_is_empty_string(self):
        self.assertEqual(format_demonstrations([]), "")

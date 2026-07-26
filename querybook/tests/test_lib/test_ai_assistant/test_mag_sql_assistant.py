from unittest import mock

from lib.ai_assistant.all_ai_assistants import get_ai_assistant_class
from lib.ai_assistant.assistants.mag_sql_assistant import MagSqlAssistant

# Importing the plugin package exercises the registration wiring edit in
# plugins/ai_assistant_plugin/__init__.py (ALL_PLUGIN_AI_ASSISTANTS).
import ai_assistant_plugin  # noqa: F401


TABLE_SCHEMA = {
    "table_name": "sales.orders",
    "table_description": "Customer orders.",
    "latest_partitions": None,
    "column_info": None,
    "tags": [],
    "columns": [
        {"name": "order_id", "type": "integer", "description": None},
        {"name": "customer_id", "type": "integer", "description": None},
        {"name": "amount", "type": "decimal", "description": "Order amount"},
        {"name": "created_at", "type": "timestamp", "description": None},
    ],
}


class _FakeChain:
    """Returns the next scripted JSON response each time invoke() is called."""

    def __init__(self, responses):
        self._responses = responses

    def invoke(self, prompt):
        return self._responses.pop(0)


class _FakeLLM:
    """Stand-in for a langchain chat model: `llm | parser` yields a fake chain
    that drains a shared list of scripted responses across pipeline steps."""

    def __init__(self, responses):
        self._responses = responses

    def __or__(self, other):
        return _FakeChain(self._responses)


class _FakeSocket:
    def __init__(self):
        self.sent = []
        self.closed = False

    def send_data(self, data):
        self.sent.append(data)

    def send_tables_for_sql_gen(self, data):
        self.sent.append(("tables", data))

    def close(self):
        self.closed = True


def test_mag_sql_assistant_is_registered_and_selectable():
    # Wiring: the plugin __init__ registers MagSqlAssistant under "mag_sql",
    # so get_ai_assistant_class (the repo's selection path) resolves it.
    assistant = get_ai_assistant_class("mag_sql")
    assert assistant.name == "mag_sql"
    assert isinstance(assistant, MagSqlAssistant)


def test_format_decomposition_renders_linked_columns_and_plan():
    decomp = {
        "selected_columns": [{"table": "sales.orders", "column": "amount"}],
        "targets": ["total amount per customer"],
        "conditions": ["year is 2024"],
    }
    rendered = MagSqlAssistant._format_decomposition(decomp)
    assert "- sales.orders.amount" in rendered["selected_columns"]
    assert "total amount per customer" in rendered["targets"]
    assert "year is 2024" in rendered["conditions"]


def test_generate_sql_query_runs_linking_generation_and_refinement(monkeypatch):
    # Shared response queue: link+decompose -> generate -> refine (in call order).
    responses = [
        {
            "selected_columns": [{"table": "sales.orders", "column": "amount"}],
            "targets": ["total amount per customer"],
            "conditions": ["year is 2024"],
        },
        {"query": "SELECT amount FROM sales.orders", "explanation": ""},
        {
            "query": (
                "-- total amount per customer in 2024\n"
                "SELECT customer_id, SUM(amount) FROM sales.orders "
                "WHERE YEAR(created_at) = 2024 GROUP BY customer_id"
            ),
            "explanation": "added group by + filter",
        },
    ]

    monkeypatch.setattr(
        MagSqlAssistant,
        "_get_llm",
        lambda self, ai_command, prompt_length: _FakeLLM(responses),
    )
    monkeypatch.setattr(
        "lib.ai_assistant.assistants.mag_sql_assistant.get_table_schemas_by_names",
        lambda **kwargs: [TABLE_SCHEMA],
    )

    assistant = MagSqlAssistant()
    assistant.set_config({"default": {"model_args": {"model_name": "gpt-4o"}}})

    engine = mock.MagicMock()
    engine.language = "presto"
    engine.metastore_id = 1
    socket = _FakeSocket()

    assistant._generate_sql_query(
        query_engine=engine,
        tables=["sales.orders"],
        question="total amount per customer in 2024",
        socket=socket,
        # truthy session -> @with_session passes through without opening a DB
        # session (get_table_schemas_by_names is mocked above anyway).
        session=object(),
    )

    # All three pipeline steps ran (link+decompose, generate, refine).
    assert responses == []
    # Final payload is the *refined* query, sent once and socket closed.
    assert socket.closed is True
    assert len(socket.sent) == 1
    payload = socket.sent[0]
    assert payload["query"].startswith("-- total amount per customer in 2024")
    assert "GROUP BY customer_id" in payload["query"]
    assert payload["explanation"] == "added group by + filter"


def test_generate_sql_query_falls_back_to_generated_query_when_refinement_fails(
    monkeypatch,
):
    responses = [
        {"selected_columns": [], "targets": [], "conditions": []},
        {"query": "SELECT 1", "explanation": "ok"},
    ]

    call_count = {"n": 0}

    def fail_on_third_call(self, ai_command, prompt_length):
        # First two _get_llm calls (link+decompose, generate) succeed; the
        # third (refinement) blows up. _get_llm runs before the chain pops a
        # response, so count calls rather than inspecting the response queue.
        call_count["n"] += 1
        if call_count["n"] == 3:
            raise RuntimeError("refinement model unavailable")
        return _FakeLLM(responses)

    monkeypatch.setattr(MagSqlAssistant, "_get_llm", fail_on_third_call)
    monkeypatch.setattr(
        "lib.ai_assistant.assistants.mag_sql_assistant.get_table_schemas_by_names",
        lambda **kwargs: [TABLE_SCHEMA],
    )

    assistant = MagSqlAssistant()
    assistant.set_config({"default": {"model_args": {"model_name": "gpt-4o"}}})

    engine = mock.MagicMock()
    engine.language = "presto"
    engine.metastore_id = 1
    socket = _FakeSocket()

    assistant._generate_sql_query(
        query_engine=engine,
        tables=["sales.orders"],
        question="select one",
        socket=socket,
        session=object(),
    )

    # Refinement failed, so the generated query is returned unchanged.
    assert socket.closed is True
    assert socket.sent == [{"query": "SELECT 1", "explanation": "ok"}]

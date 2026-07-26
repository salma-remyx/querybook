from typing import Optional

from app.db import with_session
from const.ai_assistant import AICommandType
from langchain_core.output_parsers import JsonOutputParser

from lib.ai_assistant.assistants.openai_assistant import OpenAIAssistant
from lib.ai_assistant.prompts.mag_sql_generation_prompt import MAG_SQL_GENERATION_PROMPT
from lib.ai_assistant.prompts.schema_linking_prompt import SCHEMA_LINKING_PROMPT
from lib.ai_assistant.prompts.sql_refine_prompt import SQL_REFINE_PROMPT
from lib.ai_assistant.tools.table_schema import (
    get_slimmed_table_schemas,
    get_table_schemas_by_names,
)
from lib.logger import get_logger
from models.admin import QueryEngine

LOG = get_logger(__file__)


class MagSqlAssistant(OpenAIAssistant):
    """Text-to-SQL assistant that adapts the MAG-SQL pipeline
    (https://arxiv.org/abs/2408.07930) onto Querybook's AI-assistant plugin.

    Mode 2 (adapted port). The paper's three contributions are kept while the
    multi-agent orchestration and BIRD benchmark evaluation are dropped:

      1. Soft schema linking -- an LLM selects the columns most relevant to the
         question. This is a parameter-free proxy for the paper's learned
         schema-linking module, used instead of feeding the model every column
         of every candidate table.
      2. Targets/conditions decomposition -- the question is decomposed into the
         data targets (SELECT/aggregations) and conditions (filters/joins)
         before SQL is generated, so intermediate reasoning is supervised rather
         than asked for in one shot.
      3. Iterative Sub-SQL refinement -- the generated query is verified against
         the linked schema and the decomposition plan and corrected in a final pass.

    Steps 1 and 2 are fused into a single LLM call because they inform each
    other; that substitution, plus dropping the separate benchmark/eval
    framework, is the adaptation. The assistant is API-only and reuses the
    inherited _get_llm (ChatOpenAI), the existing table-schema retrieval and the
    AI-socket dispatch, leaving OpenAIAssistant intact. Select it by setting
    AI_ASSISTANT_PROVIDER=mag_sql.

    Trade-off: a text-to-SQL request issues up to three sequential LLM calls
    (link+decompose, generate, refine) instead of one, trading latency and
    tokens for better-grounded SQL.
    """

    @property
    def name(self) -> str:
        return "mag_sql"

    # -- prompt rendering -----------------------------------------------------

    def _render_prompt(self, template, table_schemas, **fields) -> str:
        """Render a prompt template, switching to slimmed table schemas when the
        prompt would exceed the model's usable context window (mirrors the
        token-aware slimming in BaseAIAssistant._get_text_to_sql_prompt)."""
        command = AICommandType.TEXT_TO_SQL.value
        prompt = template.format(table_schemas=table_schemas, **fields)
        context_limit = self._get_usable_token_count(command)
        if self._get_token_count(command, prompt) > context_limit:
            prompt = template.format(
                table_schemas=get_slimmed_table_schemas(table_schemas), **fields
            )
        return prompt

    @staticmethod
    def _format_decomposition(decomposition: dict) -> dict:
        selected = decomposition.get("selected_columns") or []
        selected_str = (
            "\n".join(f"- {c.get('table')}.{c.get('column')}" for c in selected)
            or "(none)"
        )
        targets = decomposition.get("targets") or []
        conditions = decomposition.get("conditions") or []
        return {
            "selected_columns": selected_str,
            "targets": "; ".join(targets) or "(none)",
            "conditions": "; ".join(conditions) or "(none)",
        }

    # -- pipeline steps -------------------------------------------------------

    def _schema_link_and_decompose(
        self, dialect: str, question: str, table_schemas: list
    ) -> dict:
        """Step 1 + 2 (soft schema linking and targets/conditions decomposition)."""
        prompt = self._render_prompt(
            SCHEMA_LINKING_PROMPT, table_schemas, dialect=dialect, question=question
        )
        llm = self._get_llm(
            AICommandType.TEXT_TO_SQL.value,
            self._get_token_count(AICommandType.TEXT_TO_SQL.value, prompt),
        )
        result = (llm | JsonOutputParser()).invoke(prompt) or {}
        return {
            "selected_columns": result.get("selected_columns") or [],
            "targets": result.get("targets") or [],
            "conditions": result.get("conditions") or [],
        }

    def _generate_grounded_sql(
        self,
        dialect: str,
        question: str,
        table_schemas: list,
        decomposition: dict,
        original_query: Optional[str],
    ) -> dict:
        """Generate SQL grounded in the linked schema and decomposition plan."""
        prompt = self._render_prompt(
            MAG_SQL_GENERATION_PROMPT,
            table_schemas,
            dialect=dialect,
            question=question,
            original_query=original_query or "",
            **self._format_decomposition(decomposition),
        )
        llm = self._get_llm(
            AICommandType.TEXT_TO_SQL.value,
            self._get_token_count(AICommandType.TEXT_TO_SQL.value, prompt),
        )
        return (llm | JsonOutputParser()).invoke(prompt) or {}

    def _refine_sql(
        self,
        dialect: str,
        question: str,
        table_schemas: list,
        decomposition: dict,
        generated: dict,
    ) -> dict:
        """Step 3: iterative Sub-SQL refinement. Best-effort -- callers fall
        back to the generated query if this raises."""
        query = (generated or {}).get("query") or ""
        if not query:
            return generated or {}
        prompt = self._render_prompt(
            SQL_REFINE_PROMPT,
            table_schemas,
            dialect=dialect,
            question=question,
            query=query,
            **self._format_decomposition(decomposition),
        )
        llm = self._get_llm(
            AICommandType.TEXT_TO_SQL.value,
            self._get_token_count(AICommandType.TEXT_TO_SQL.value, prompt),
        )
        refined = (llm | JsonOutputParser()).invoke(prompt) or {}
        return {
            "query": refined.get("query") or query,
            "explanation": refined.get("explanation")
            or (generated or {}).get("explanation")
            or "",
        }

    # -- call site ------------------------------------------------------------

    @with_session
    def _generate_sql_query(
        self,
        *,
        query_engine: QueryEngine,
        tables: list[str],
        question: str,
        original_query: Optional[str] = None,
        socket,
        session=None,
    ):
        """MAG-SQL grounded text-to-SQL. Overrides BaseAIAssistant._generate_sql_query
        to insert schema linking + decomposition before generation and an
        iterative refinement pass after it."""
        if not tables:
            # No tables provided: reuse the base discovery / "ask for tables" flow.
            return super()._generate_sql_query(
                query_engine=query_engine,
                tables=tables,
                question=question,
                original_query=original_query,
                socket=socket,
                session=session,
            )

        table_schemas = get_table_schemas_by_names(
            metastore_id=query_engine.metastore_id,
            full_table_names=tables,
            should_skip_column=self._should_skip_column,
            session=session,
        )
        dialect = query_engine.language

        decomposition = self._schema_link_and_decompose(
            dialect, question, table_schemas
        )
        generated = self._generate_grounded_sql(
            dialect, question, table_schemas, decomposition, original_query
        )
        try:
            result = self._refine_sql(
                dialect, question, table_schemas, decomposition, generated
            )
        except Exception as e:
            LOG.error(e, exc_info=True)
            result = generated

        # Same payload shape as the base implementation: {query, explanation}.
        socket.send_data(result)
        socket.close()

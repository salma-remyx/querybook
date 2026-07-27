"""Few-shot demonstration retrieval for Text-to-SQL prompts.

Adapted from ODIS: "Selective Demonstrations for Cross-domain Text-to-SQL"
(Liu et al., 2023; arXiv:2310.06302). ODIS shows that retrieving past
question/SQL pairs similar to the user's question and injecting them into
the Text-to-SQL prompt as few-shot demonstrations meaningfully improves
generated SQL quality -- without in-domain fine-tuning, and for any LLM
including strong zero-shot models.

This module ports that *demonstration-selection* mechanism onto Querybook's
existing sample-query store (the Elasticsearch ``query_cell`` index, already
used for table summaries). It is a Mode 2 (adapted) port:

* The paper's learned similarity estimator is substituted with a
  parameter-free vocabulary-overlap proxy (Jaccard over content tokens) --
  same signal (shared question/schema vocabulary), no external model.
* The candidate corpus is Querybook's own indexed sample query cells rather
  than the paper's curated demo set.
* The paper's Spider/Cross-domain benchmark evaluation is intentionally out
  of scope here; evaluation belongs in a downstream harness.

The public entry point :func:`augment_text_to_sql_prompt_with_demonstrations`
is prompt-in, augmented-prompt-out: the zero-shot path is preserved exactly
when no usable demonstrations are found, and the end-to-end contract
(question + tables -> SQL) is unchanged.
"""

from typing import List

from logic.elasticsearch import get_sample_query_cells_by_table_name

# Deliberately small bounds so the augmented prompt cannot grow unbounded.
DEFAULT_DEMONSTRATION_COUNT = 3
DEFAULT_CANDIDATE_POOL = 20
MAX_DEMONSTRATION_SQL_CHARS = 400

_STOPWORDS = frozenset(
    """
    a an the of to in on at by for with from into and or is are was were be
    been being this that these those it its as how many count per each show
    list get give me i we you they please query sql select where group order
    """.split()
)


def _question_terms(question: str) -> set:
    """Lowercase alphanumeric content tokens of a question, minus stopwords."""
    tokens = set()
    for raw in (question or "").lower().split():
        token = "".join(ch for ch in raw if ch.isalnum())
        if token and token not in _STOPWORDS:
            tokens.add(token)
    return tokens


def _similarity(candidate_question: str, query_terms: set) -> float:
    """Vocabulary-overlap proxy for the paper's learned question similarity.

    Jaccard over content tokens: parameter-free, needs no external model, and
    is monotone in shared question/schema vocabulary -- the same signal the
    paper's retriever exploits when picking in-domain demonstrations.
    """
    candidate_terms = _question_terms(candidate_question)
    if not candidate_terms or not query_terms:
        return 0.0
    intersection = len(candidate_terms & query_terms)
    union = len(candidate_terms | query_terms)
    return intersection / union


def select_demonstrations(
    question: str,
    table_names: List[str],
    k: int = DEFAULT_DEMONSTRATION_COUNT,
    candidate_pool: int = DEFAULT_CANDIDATE_POOL,
) -> List[dict]:
    """Return up to ``k`` past question/SQL pairs most similar to *question*.

    Candidates are gathered from the sample query cells already indexed for
    the given tables, de-duplicated by SQL, then ranked by question-to-
    question vocabulary overlap (the paper's similarity signal, approximated
    without a learned model). Sample-query retrieval is best-effort: a missing
    or empty index for a table never breaks the selection.
    """
    query_terms = _question_terms(question)
    candidates = []
    seen_sql = set()
    for table_name in table_names or []:
        try:
            cells = get_sample_query_cells_by_table_name(
                table_name=table_name, k=candidate_pool
            )
        except Exception:
            # Best-effort: an unconfigured/empty index must not break SQL gen.
            continue
        for cell in cells:
            sql = (cell.get("query_text") or "").strip()
            title = (cell.get("title") or "").strip()
            if not sql or not title or sql in seen_sql:
                continue
            seen_sql.add(sql)
            candidates.append({"question": title, "sql": sql})

    candidates.sort(
        key=lambda candidate: _similarity(candidate["question"], query_terms),
        reverse=True,
    )
    return candidates[:k]


def format_demonstrations(demonstrations: List[dict]) -> str:
    """Render demonstrations as a few-shot block for the Text-to-SQL prompt.

    Returns an empty string when there is nothing to show, so callers can
    treat the block as optional context.
    """
    if not demonstrations:
        return ""
    lines = [
        "===Demonstrations",
        "Similar past questions and the queries that answered them:",
    ]
    for index, demo in enumerate(demonstrations, start=1):
        sql = demo["sql"]
        if len(sql) > MAX_DEMONSTRATION_SQL_CHARS:
            sql = sql[:MAX_DEMONSTRATION_SQL_CHARS].rstrip() + " ..."
        lines.append(f"{index}. Question: {demo['question']}")
        lines.append(f"   Query: {sql}")
    return "\n".join(lines)


def augment_text_to_sql_prompt_with_demonstrations(
    prompt: str,
    question: str,
    table_names: List[str],
    k: int = DEFAULT_DEMONSTRATION_COUNT,
) -> str:
    """Prepend ODIS-style few-shot demonstrations to a Text-to-SQL prompt.

    A no-op (returns *prompt* unchanged) when *question*/*table_names* are
    empty or no usable demonstrations are found, so the verified zero-shot
    path is preserved exactly. Only the prompt is enriched -- the downstream
    LLM call and the (question + tables -> SQL) contract are unchanged.
    """
    if not question or not table_names:
        return prompt
    block = format_demonstrations(select_demonstrations(question, table_names, k=k))
    if not block:
        return prompt
    return f"{block}\n\n{prompt}"

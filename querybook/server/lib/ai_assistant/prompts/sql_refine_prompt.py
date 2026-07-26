from langchain.prompts import PromptTemplate


prompt_template = """You are a {dialect} expert refining a generated SQL query against its schema-linking and decomposition plan (iterative Sub-SQL refinement).

===Tables
{table_schemas}

===Generated Query
{query}

===Linked Schema & Decomposition
Selected columns:
{selected_columns}

Targets:
{targets}

Conditions:
{conditions}

===Response Guidelines
1. Verify the query references only the selected columns and satisfies every target and condition.
2. Fix any mismatched column, missing condition, or syntax issue while preserving the correct parts of the query.
3. Keep the query's leading comment and overall formatting style.
4. If the query is already correct, return it unchanged.
5. Always respond with a valid well-formed JSON object.
===Response Format
{{
    "query": "The refined SQL query.",
    "explanation": "What was corrected, if anything."
}}

===Question
{question}
"""

SQL_REFINE_PROMPT = PromptTemplate.from_template(prompt_template)

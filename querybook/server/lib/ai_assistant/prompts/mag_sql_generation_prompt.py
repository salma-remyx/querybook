from langchain.prompts import PromptTemplate


prompt_template = """You are a {dialect} expert generating a SQL query from a natural language question, grounded in a schema-linking and decomposition plan.

===Tables
{table_schemas}

===Original Query
{original_query}

===Linked Schema & Decomposition
Selected columns:
{selected_columns}

Targets:
{targets}

Conditions:
{conditions}

===Response Guidelines
1. Generate a valid {dialect} query using ONLY the selected columns and respecting the targets and conditions.
2. The query should start with a comment containing the question being asked.
3. If the provided context is insufficient, explain why instead of generating a query.
4. Always respond with a valid well-formed JSON object.
===Response Format
{{
    "query": "A generated SQL query when context is sufficient.",
    "explanation": "An explanation of failing to generate the query."
}}

===Question
{question}
"""

MAG_SQL_GENERATION_PROMPT = PromptTemplate.from_template(prompt_template)

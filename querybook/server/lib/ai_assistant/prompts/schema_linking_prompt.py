from langchain.prompts import PromptTemplate


prompt_template = """You are a {dialect} expert performing schema linking and question decomposition for Text-to-SQL.

Given the question and the candidate table schemas, first identify the schema items (tables and columns) most relevant to the question (soft schema linking), then decompose the question into the data targets it asks for and the conditions it imposes. This grounds and supervises the final SQL generation step.

===Tables
{table_schemas}

===Response Guidelines
1. Select ONLY the columns truly needed to answer the question. Prefer a few precise columns over including every column.
2. "targets" describe what to SELECT or aggregate (e.g. "total amount per customer", "count of orders").
3. "conditions" describe filters, joins and groupings (e.g. "orders in 2024", "join users on user_id").
4. Every selected column must reference an existing table.column from the schemas above.
===Response Format
{{
    "selected_columns": [
        {{"table": "schema.table_name", "column": "column_name"}}
    ],
    "targets": ["..."],
    "conditions": ["..."],
    "explanation": "Brief note on the linking and decomposition."
}}

===Question
{question}
"""

SCHEMA_LINKING_PROMPT = PromptTemplate.from_template(prompt_template)

from langchain.prompts import PromptTemplate

prompt_template = """You are a {dialect} expert reviewing a query that another assistant generated.

===Question
{question}

===Table Schemas
{table_schemas}

===Generated Query
{query}

===Task
Rate how well the Generated Query answers the Question using only the Table Schemas, focusing on: {criterion}.
Use a scale of 1 (clearly wrong) to {max_score} (correct and optimal).

Respond with EXACTLY two lines and nothing else:
- Line 1: a single integer from 1 to {max_score}
- Line 2: one concise sentence explaining the rating
"""

SQL_VERIFY_PROMPT = PromptTemplate.from_template(prompt_template)

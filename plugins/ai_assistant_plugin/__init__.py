ALL_PLUGIN_AI_ASSISTANTS = []

# Example to add openai assistant
#
# from lib.ai_assistant.assistants.openai_assistant import OpenAIAssistant
#
# ALL_PLUGIN_AI_ASSISTANTS = [OpenAIAssistant()]

# MAG-SQL grounded text-to-SQL assistant (adapted from arxiv:2408.07930).
# Adds soft schema linking + targets/conditions decomposition + iterative
# refinement on top of the OpenAI assistant. Select via AI_ASSISTANT_PROVIDER=mag_sql.
from lib.ai_assistant.assistants.mag_sql_assistant import MagSqlAssistant

ALL_PLUGIN_AI_ASSISTANTS = [MagSqlAssistant()]

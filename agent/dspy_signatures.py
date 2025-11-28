import dspy
from typing import Literal


class RouterSignature(dspy.Signature):
    """
    Classify retail analytics questions by data source needed.
    
    RAG: Questions about policies, definitions, campaigns, or catalog information (found in documents)
    SQL: Questions asking for counts, totals, lists, or rankings (require database queries)
    HYBRID: Questions that need both document context AND database calculations
    """
    
    question = dspy.InputField(desc="User's analytics question")
    
    # Add examples in the description to guide the model
    route: Literal["rag", "sql", "hybrid"] = dspy.OutputField(
        desc=(
            "Choose exactly ONE:\n"
            "- 'rag': Policy questions, return windows, campaign dates, KPI definitions, category lists\n"
            "- 'sql': Count orders, total revenue, top products, customer lists\n"
            "- 'hybrid': Revenue during campaigns, AOV in specific periods, category performance in date ranges\n"
            "Output ONLY the word: rag, sql, or hybrid"
        )
    )


class PlannerSignature(dspy.Signature):
    """Extract constraints and entities from question and retrieved docs."""
    
    question = dspy.InputField(desc="User's question")
    retrieved_docs = dspy.InputField(desc="Retrieved document chunks with content")
    constraints = dspy.OutputField(desc="Extracted constraints: date ranges, categories, KPI formulas, filters")


class NL2SQLSignature(dspy.Signature):
    """Generate valid SQLite query from natural language question."""
    
    db_schema = dspy.InputField(desc="Database schema with table and column definitions")
    question = dspy.InputField(desc="Analytics question to answer")
    constraints = dspy.InputField(desc="Extracted constraints like date ranges, categories")
    sql_query = dspy.OutputField(
        desc="ONLY the SQL query without any explanations. Generate valid SQLite syntax. "
             "Use exact table/column names from schema. No markdown, no code blocks, just pure SQL."
             'IMPORTANT: If a table name has spaces (like: Order Details), you MUST enclose it in double quotes (e.g. "Order Details").'
    )

# class NL2SQLSignature(dspy.Signature):
#     """Generate valid SQLite query from natural language question."""

#     # --- Inputs ---
#     db_schema = dspy.InputField(
#         desc=(
#             "Database schema describing all tables and columns. "
#             "Format: a dictionary mapping table names to their columns."
#         )
#     )
#     question = dspy.InputField(desc="Natural-language analytics question")
#     constraints = dspy.InputField(desc="Extracted constraints such as date ranges or filters")

    # New for error repair
    # sqlite_rules = dspy.InputField(desc="Strict SQLite dialect rules to enforce")
    # previous_sql = dspy.InputField(desc="Previous SQL attempt (if repairing)", default="")
    # previous_error = dspy.InputField(desc="Error message from previous SQL execution", default="")
    # attempt = dspy.InputField(desc="Attempt number (1, 2, 3...)", default=1)

    # --- Output ---
    # sql_query = dspy.OutputField(
    #     desc=(
    #         "Return ONLY the SQL query. No explanations, no natural language, "
    #         "no markdown, no code blocks.\n"
    #         "Rules:\n"
    #         "- Must be valid SQLite syntax.\n"
    #         "- Use exact table/column names from schema.\n"
    #         "- If a table name includes spaces (e.g. Order Details), enclose it "
    #         'in double quotes: "Order Details".\n'
    #         "- Use IFNULL(x, y) for null handling.\n"
    #         "- No PostgreSQL syntax: no ::casts, ILIKE, RETURNING, JSON ops.\n"
    #     )
    # )



class SynthesizerSignature(dspy.Signature):
    """Synthesize final answer with proper format and citations."""
    
    question = dspy.InputField(desc="Original user question")
    format_hint = dspy.InputField(desc="Expected output format: int, float, str, dict, or list")
    sql_result = dspy.InputField(desc="SQL query execution result with columns and rows")
    retrieved_docs = dspy.InputField(desc="Document chunks used with their IDs")
    answer = dspy.OutputField(desc="Final answer matching the format_hint exactly")
    explanation = dspy.OutputField(desc="Brief explanation in 1-2 sentences")
    citations = dspy.OutputField(desc="List of table names and doc chunk IDs used")
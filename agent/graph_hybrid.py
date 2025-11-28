"""
LangGraph workflow for hybrid retail analytics agent.
Implements: Router -> Retriever -> Planner -> SQL Generator -> Executor -> Synthesizer
With repair loop for SQL errors.
"""

from typing import TypedDict, Annotated, Literal, List, Dict, Any
from langgraph.graph import StateGraph, END, START
import operator
import dspy
import re

from agent.dspy_signatures import (
    RouterSignature,
    PlannerSignature,
    NL2SQLSignature,
    SynthesizerSignature
)
from agent.rag.retrieval import TFIDFRetriever
from agent.tools.sqlite_tool import SQLiteTool


class AgentState(TypedDict):
    """State that flows through the graph."""
    # Input
    question: str
    format_hint: str
    
    # Routing
    route: str  # rag, sql, or hybrid
    
    # RAG
    retrieved_docs: List[Dict[str, Any]]  # [{id, content, score}, ...]
    
    # Planning
    constraints: str
    
    # SQL
    sql_query: str
    sql_result: Dict[str, Any]  # {success, data, columns, error}
    sql_error: str
    sql_attempts: int
    
    # Output
    final_answer: Any
    explanation: str
    citations: List[str]
    confidence: float
    
    # Trace for debugging
    trace: Annotated[List[str], operator.add]



class HybridRetailGraph:
    """LangGraph workflow for retail analytics."""
    
    def __init__(self, db_path: str, docs_dir: str = "docs", max_sql_repairs: int = 2):
        self.retriever = TFIDFRetriever(docs_dir)
        self.sql_tool = SQLiteTool(db_path)
        self.max_sql_repairs = max_sql_repairs
        
        # Initialize DSPy modules
        self.router = dspy.ChainOfThought(RouterSignature)
        self.planner = dspy.ChainOfThought(PlannerSignature)
        self.nl2sql = dspy.ChainOfThought(NL2SQLSignature)
        self.synthesizer = dspy.ChainOfThought(SynthesizerSignature)
        
        # Build graph
        self.graph = self._build_graph()
    
    def _build_graph(self):
        """Construct the LangGraph workflow."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("route", self._route_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("plan", self._plan_node)
        workflow.add_node("generate_sql", self._generate_sql_node)
        workflow.add_node("execute_sql", self._execute_sql_node)
        workflow.add_node("synthesize", self._synthesize_node)
        
        # Define flow
        workflow.add_edge(START, "route")
        
        # After routing, always retrieve (even for SQL, might need doc context)
        workflow.add_edge("route", "retrieve")
        
        # After retrieval, plan
        workflow.add_edge("retrieve", "plan")
        
        # After planning, decide if we need SQL
        workflow.add_conditional_edges(
            "plan",
            self._needs_sql,
            {
                "yes": "generate_sql",
                "no": "synthesize"
            }
        )
        
        # SQL generation -> execution
        workflow.add_edge("generate_sql", "execute_sql")
        
        # After SQL execution, check if repair needed
        workflow.add_conditional_edges(
            "execute_sql",
            self._should_repair_sql,
            {
                "repair": "generate_sql",  # Loop back
                "continue": "synthesize"
            }
        )
        
        # Synthesize -> END
        workflow.add_edge("synthesize", END)
        
        return workflow.compile()
    
   
    def _route_node(self, state: AgentState) -> Dict:
        """Route question to rag/sql/hybrid."""
        result = self.router(question=state["question"])
        
        # Clean up the route output (sometimes LLMs add extra text)
        route = result.route.strip().lower()
        if "rag" in route:
            route = "rag"
        elif "sql" in route:
            route = "sql"
        elif "hybrid" in route:
            route = "hybrid"
        else:
            route = "hybrid"  # Default to hybrid if unclear
        
        return {
            "route": route,
            "trace": [f"Routed to: {route}"]
        }
    
    def _retrieve_node(self, state: AgentState) -> Dict:
        """Retrieve relevant documents."""
        results = self.retriever.search(state["question"], top_k=3)
        
        docs = []
        for doc, score in results:
            docs.append({
                "id": doc.chunk_id,
                "content": doc.content,
                "source": doc.source,
                "score": score
            })
        
        return {
            "retrieved_docs": docs,
            "trace": [f"Retrieved {len(docs)} documents"]
        }
    
    def _plan_node(self, state: AgentState) -> Dict:
        """Extract constraints from question and docs."""
        # Format docs for planner
        docs_text = "\n\n".join([
            f"[{doc['id']}]: {doc['content']}"
            for doc in state["retrieved_docs"]
        ])
        
        result = self.planner(
            question=state["question"],
            retrieved_docs=docs_text if docs_text else "No documents retrieved"
        )
        
        return {
            "constraints": result.constraints,
            "trace": [f"Extracted constraints"]
        }
    
    # def _generate_sql_node(self, state: AgentState) -> Dict:
    #     """Generate SQL query."""
    #     schema_info = self.sql_tool.get_schema()
        
    #     result = self.nl2sql(
    #         db_schema=schema_info,
    #         question=state["question"],
    #         constraints=state.get("constraints", "")
    #     )
        
    #     # Clean up SQL (remove markdown code blocks if present)
    #     sql = result.sql_query.strip()
    #     if "```" in sql:
    #         # Extract SQL from markdown code block
    #         lines = sql.split("\n")
    #         sql_lines = []
    #         in_block = False
    #         for line in lines:
    #             if line.strip().startswith("```"):
    #                 in_block = not in_block
    #                 continue
    #             if in_block or not line.strip().startswith("```"):
    #                 sql_lines.append(line)
    #         sql = "\n".join(sql_lines).strip()
        
    #     attempts = state.get("sql_attempts", 0) + 1
        
    #     return {
    #         "sql_query": sql,
    #         "sql_attempts": attempts,
    #         "trace": [f"Generated SQL (attempt {attempts})"]
    #     }
    # Import re at the top of the file if not present

    def _generate_sql_node(self, state: AgentState) -> Dict:
        """Generate SQL query with robust cleaning."""
        schema = self.sql_tool.get_schema()
        
        # 1. Generate Raw Output
        result = self.nl2sql(
            db_schema=schema,
            question=state["question"],
            constraints=state.get("constraints", "")
        )
        
        raw_output = result.sql_query
        
        # 2. Extract SQL using Regex (Fixes "Chatty Model" / JSON errors)
        # Look for code blocks first: ```sql ... ```
        code_block_pattern = r"```(?:sql)?\s*(.*?)```"
        match = re.search(code_block_pattern, raw_output, re.DOTALL | re.IGNORECASE)
        
        if match:
            sql = match.group(1).strip()
        else:
            # If no markdown, try to capture from SELECT to the semicolon
            select_pattern = r"(SELECT\s+.*?;)"
            match_select = re.search(select_pattern, raw_output, re.DOTALL | re.IGNORECASE)
            if match_select:
                sql = match_select.group(1).strip()
            else:
                # Fallback: take the whole string
                sql = raw_output.strip()

        # 3. Specific Fix for Northwind "Order Details" Table
        # Small models often forget to quote tables with spaces. We force it here.
        # This turns: FROM Order Details -> FROM "Order Details"
        if "Order Details" in sql and '"Order Details"' not in sql:
             sql = sql.replace("Order Details", '"Order Details"')

        # 4. Final Cleanup
        sql = sql.replace("\n", " ").strip()
        
        attempts = state.get("sql_attempts", 0) + 1
        
        return {
            "sql_query": sql,
            "sql_attempts": attempts,
            "trace": [f"Generated SQL (attempt {attempts})"]
        }

        # 3. Safety Cleanup
        # Remove any leading "SQL Query:" or similar prefixes if they survived
        sql = re.sub(r'^SQL Query:\s*', '', sql, flags=re.IGNORECASE)
        
        attempts = state.get("sql_attempts", 0) + 1
        
        return {
            "sql_query": sql,
            "sql_attempts": attempts,
            "trace": [f"Generated SQL (attempt {attempts})"]
        }
    
    def _execute_sql_node(self, state: AgentState) -> Dict:
        """Execute SQL query."""
        result = self.sql_tool.execute_query(state["sql_query"])
        
        error_msg = ""
        if not result["success"]:
            error_msg = result["error"]
        
        return {
            "sql_result": result,
            "sql_error": error_msg,
            "trace": [f"Executed SQL: {'success' if result['success'] else 'failed'}"]
        }
    
    def _synthesize_node(self, state: AgentState) -> Dict:
        """Synthesize final answer."""
        # Format SQL result
        sql_result_text = "No SQL query executed"
        if state.get("sql_result"):
            result = state["sql_result"]
            if result["success"]:
                sql_result_text = f"Columns: {result['columns']}\nRows: {result['data']}"
            else:
                sql_result_text = f"SQL Error: {result['error']}"
        
        # Format docs
        docs_text = "\n".join([
            f"[{doc['id']}]: {doc['content'][:200]}..."
            for doc in state["retrieved_docs"]
        ])
        
        result = self.synthesizer(
            question=state["question"],
            format_hint=state.get("format_hint", "str"),
            sql_result=sql_result_text,
            retrieved_docs=docs_text if docs_text else "No documents used"
        )
        
        # Extract citations
        citations = self._extract_citations(state)
        
        # Parse answer based on format_hint
        final_answer = self._parse_answer(result.answer, state.get("format_hint", "str"))
        
        # Calculate confidence (simple heuristic)
        confidence = self._calculate_confidence(state)
        
        return {
            "final_answer": final_answer,
            "explanation": result.explanation,
            "citations": citations,
            "confidence": confidence,
            "trace": ["Synthesized final answer"]
        }
    
   
    def _needs_sql(self, state: AgentState) -> Literal["yes", "no"]:
        """Determine if SQL query is needed."""
        route = state.get("route", "hybrid")
        if route in ["sql", "hybrid"]:
            return "yes"
        return "no"
    
    def _should_repair_sql(self, state: AgentState) -> Literal["repair", "continue"]:
        """Determine if SQL needs repair."""
        result = state.get("sql_result", {})
        attempts = state.get("sql_attempts", 0)
        
        # If successful, continue
        if result.get("success"):
            return "continue"
        
        # If failed but haven't exceeded max attempts, repair
        if attempts < self.max_sql_repairs:
            return "repair"
        
        # Give up and continue with error
        return "continue"
    
 
    def _extract_citations(self, state: AgentState) -> List[str]:
        """Extract all citations from state."""
        citations = set()
        
        # Add document citations
        for doc in state.get("retrieved_docs", []):
            citations.add(doc["id"])
        
        # Add table citations
        if state.get("sql_query"):
            # Extract table names from SQL
            sql = state["sql_query"].upper()
            for table in self.sql_tool.get_table_names():
                if table.upper() in sql:
                    citations.add(table)
        
        return sorted(list(citations))
    
    def _parse_answer(self, answer: str, format_hint: str) -> Any:
        """Parse answer string into the expected format."""
        answer = answer.strip()
        
        try:
            if format_hint == "int":
                # Extract first number
                import re
                match = re.search(r'-?\d+', answer)
                return int(match.group()) if match else 0
            
            elif format_hint == "float":
                # Extract first float
                import re
                match = re.search(r'-?\d+\.?\d*', answer)
                return float(match.group()) if match else 0.0
            
            elif format_hint.startswith("{"):
                # Parse as dict
                import json
                # Try to find JSON in the answer
                if "{" in answer and "}" in answer:
                    start = answer.index("{")
                    end = answer.rindex("}") + 1
                    return json.loads(answer[start:end])
                return {}
            
            elif format_hint.startswith("list"):
                # Parse as list
                import json
                if "[" in answer and "]" in answer:
                    start = answer.index("[")
                    end = answer.rindex("]") + 1
                    return json.loads(answer[start:end])
                return []
            
            else:
                # Return as string
                return answer
        
        except:
            # If parsing fails, return as-is
            return answer
    
    def _calculate_confidence(self, state: AgentState) -> float:
        """Calculate confidence score based on various factors."""
        confidence = 0.5  # Base confidence
        
        # Boost if SQL succeeded
        if state.get("sql_result", {}).get("success"):
            confidence += 0.3
        
        # Boost if documents were retrieved with good scores
        docs = state.get("retrieved_docs", [])
        if docs:
            avg_score = sum(d["score"] for d in docs) / len(docs)
            confidence += avg_score * 0.2
        
        # Penalize if SQL failed
        if state.get("sql_error"):
            confidence -= 0.2
        
        # Penalize if many repair attempts
        attempts = state.get("sql_attempts", 0)
        if attempts > 1:
            confidence -= (attempts - 1) * 0.1
        
        return max(0.0, min(1.0, confidence))
    

    def run(self, question: str, format_hint: str = "str") -> Dict[str, Any]:
        """Run the agent on a single question."""
        initial_state = {
            "question": question,
            "format_hint": format_hint,
            "route": "",
            "retrieved_docs": [],
            "constraints": "",
            "sql_query": "",
            "sql_result": {},
            "sql_error": "",
            "sql_attempts": 0,
            "final_answer": None,
            "explanation": "",
            "citations": [],
            "confidence": 0.0,
            "trace": []
        }
        
        result = self.graph.invoke(initial_state)
        return result
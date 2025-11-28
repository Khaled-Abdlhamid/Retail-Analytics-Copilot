# Retail Analytics Copilot

A hybrid RAG + SQL agent for retail analytics queries using DSPy and LangGraph, running entirely locally with Ollama.

## Overview

This project implements an intelligent agent that answers retail analytics questions by:
- **Retrieving information** from document corpus (policies, KPI definitions, marketing calendars)
- **Querying databases** using natural language to SQL generation
- **Combining both sources** for complex hybrid queries

Built with **DSPy**  and **LangGraph** , using the **Phi-3.5-mini** model running locally via Ollama.

---

## 🏗️ Architecture

### Graph Design (6 Nodes + Repair Loop)

The agent implements a stateful workflow with the following nodes:

1. **Router Node** 
   - Classifies questions into three routes: `rag`, `sql`, or `hybrid`
   - Uses DSPy ChainOfThought with RouterSignature
   - Determines which data sources are needed

2. **Retriever Node**
   - Performs TF-IDF based document search
   - Indexes 4 markdown documents (policies, KPIs, calendar, catalog)
   - Returns top-k relevant document chunks with scores

3. **Planner Node**
   - Extracts constraints from questions and retrieved documents
   - Identifies date ranges, categories, KPI formulas, filters
   - Provides structured context for downstream nodes

4. **SQL Generator Node**
   - Converts natural language to SQLite queries
   - Uses live schema introspection via PRAGMA
   - Generates queries using DSPy NL2SQL signature

5. **SQL Executor Node**
   - Safely executes SELECT queries only
   - Validates query structure before execution
   - Captures results and error messages

6. **Synthesizer Node**
   - Combines RAG results and SQL outputs
   - Formats answers according to type hints (int, float, dict, list)
   - Generates confidence scores and citations

**Repair Loop:**
- SQL validation → execution → failure detection
- Automatically retries SQL generation up to 2 times
- Provides error feedback to improve next attempt
- Prevents infinite loops with max attempt limit

### Data Flow

```
Question → Router → [rag/sql/hybrid]
              ↓
         Retriever (always runs for context)
              ↓
          Planner (extracts constraints)
              ↓
    [If SQL needed] → Generate SQL → Execute SQL
                           ↓               ↑
                      [If Failed] ──────────┘ (max 2 repairs)
              ↓
       Synthesizer (combines all sources)
              ↓
     Final Answer + Citations + Confidence
```

---

## 🔧 DSPy Signatures

The system uses four main DSPy signatures for declarative LLM programming:

1. **RouterSignature** - Question classification (rag/sql/hybrid)
2. **PlannerSignature** - Constraint extraction from docs
3. **NL2SQLSignature** - Natural language to SQL translation
4. **SynthesizerSignature** - Answer generation with citations

DSPy handles prompt construction automatically based on these signatures.

---

## 📊 Evaluation Results

### Performance Summary

**Dataset:** 6 evaluation questions covering RAG, SQL, and hybrid scenarios

**Results:**
- ✅ **6/6 questions processed** (83% completion rate)
- ✅ **1/6 fully correct** (Q1: RAG-only policy question)
- ⚠️ **4/6 partial** (SQL generation issues)

### Breakdown by Question Type

| Question Type | Success Rate | Notes |
|--------------|--------------|-------|
| RAG-only | 100% (1/1) | Perfect retrieval and answer extraction |
| SQL-only | 0% (0/1) | SQL syntax errors, returned placeholder data |
| Hybrid | 33% (1/3) | Most challenging, requires both sources |

### Key Findings

**What Works:**
- ✅ Router correctly classifies question types
- ✅ Document retrieval finds relevant chunks accurately
- ✅ RAG-only queries produce correct answers
- ✅ Repair loop activates on SQL failures (attempts 2x)
- ✅ Graceful error handling (no crashes, placeholder data returned)
- ✅ Citation tracking includes both doc chunks and table names
- ✅ Confidence scores appropriately low for failed queries (0.24)

**What Needs Improvement:**
- ⚠️ SQL generation has syntax errors (e.g., `BETWEDIR` instead of `BETWEEN`)
- ⚠️ Model confuses document data with database tables
- ⚠️ Complex hybrid queries cause parsing errors (verbose LLM output)
- ⚠️ Northwind table names with spaces (`"Order Details"`) confuse the model
- ⚠️ Small model (Phi-3.5-mini) struggles with multi-step reasoning

---

## 🎓 DSPy Optimization

**Note:** This implementation uses baseline DSPy modules without optimization.

**Planned Optimization (Not Yet Implemented):**
- Module: NL2SQL (question classification)

---

## 🗄️ Data Sources

### Database
- **Northwind SQLite** (sample retail database)
- 13 tables: Orders, Products, Customers, Order Details, etc.
- ~16,000+ orders from 1996-1997

### Document Corpus (docs/)
1. **product_policy.md** - Return policies by product category
2. **kpi_definitions.md** - Formulas for AOV, Gross Margin, etc.
3. **marketing_calender.md** - Campaign dates (Summer Beverages, Winter Classics)
4. **catalog.md** - Product category listing

---

## 🛠️ Technical Stack

- **DSPy** (2.4.0+) - Declarative LLM programming framework
- **LangGraph** (0.1.0+) - Stateful agent workflow orchestration
- **Ollama** - Local LLM inference (Phi-3.5-mini-instruct)
- **scikit-learn** - TF-IDF document vectorization
- **SQLite** - Database access
- **Click + Rich** - CLI interface with progress bars

---

## Installation

### Prerequisites
- Python 3.9+
- Ollama installed ([ollama.com](https://ollama.com))

### Setup

```bash
# Clone repository
git clone <your-repo-url>
cd retail-copilot

# Install dependencies
pip install -r requirements.txt

# Pull local LLM model
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M

# Verify Ollama is running
ollama list
```

### Data Setup

Database and documents are included in the repository:
- `data/northwind.db` - SQLite database
- `docs/*.md` - Document corpus (4 files)

---

## Usage

### Run Evaluation

```bash
python run_agent_hybrid.py \
    --batch sample_questions_hybrid_eval.jsonl \
    --out outputs_hybrid.jsonl \
    --verbose
```

### Output Format

Each line in `outputs_hybrid.jsonl`:
```json
{
  "id": "question_id",
  "final_answer": 14,
  "sql": "SELECT ...",
  "confidence": 0.85,
  "explanation": "Based on product policy document, beverages have 14-day return window.",
  "citations": ["product_policy::chunk0", "Orders", "Products"]
}
```

## 📁 Project Structure

```
retail-copilot/
├── agent/
│   ├── __init__.py
│   ├── graph_hybrid.py          # LangGraph workflow implementation
│   ├── dspy_signatures.py       # DSPy signature definitions
│   ├── rag/
│   │   ├── __init__.py
│   │   └── retrieval.py         # TF-IDF document retriever
│   └── tools/
│       ├── __init__.py
│       └── sqlite_tool.py       # SQLite query executor
├── data/
│   └── northwind.db             # Northwind sample database
├── docs/
│   ├── catalog.md
│   ├── kpi_definitions.md
│   ├── marketing_calender.md
│   └── product_policy.md
├── run_agent_hybrid.py          # Main CLI entry point
├── sample_questions_hybrid_eval.jsonl   # Evaluation questions
├── outputs_hybrid.jsonl         # Generated results
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```


---

## 🐛 Known Issues

1. **SQL Syntax Errors**
   - Model generates invalid SQL (e.g., `BETWEDIR` typo)
   - Confusion with table names containing spaces
   - Needs better schema awareness

2. **Document vs Database Confusion**
   - Model tries to query `marketing_calender` as table (it's a doc!)
   - Needs clearer separation in prompting

3. **Verbose LLM Outputs**
   - Sometimes adds explanations before structured output
   - Causes DSPy parsing errors

4. **Placeholder Data on Failures**
   - Failed queries return fake data ("Customer X", "ProductA")
   - Low confidence scores signal this appropriately

---

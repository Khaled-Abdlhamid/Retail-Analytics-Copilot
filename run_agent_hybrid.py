import json
import click
import dspy
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from agent.graph_hybrid import HybridRetailGraph


console = Console()


def setup_dspy(model_name: str = "ollama/phi3.5:3.8b-mini-instruct-q4_K_M"):
    """Configure DSPy with local Ollama model."""
    try:
        lm = dspy.LM(
            model=model_name,
            max_tokens=1000,
            temperature=0.0  # Deterministic for evaluation
        )
        dspy.settings.configure(lm=lm)
        console.print(f"✅ DSPy configured with {model_name}", style="green")
    except Exception as e:
        console.print(f"❌ Failed to configure DSPy: {e}", style="red")
        console.print("\nMake sure Ollama is running and the model is pulled:", style="yellow")
        console.print(f"  ollama pull {model_name}", style="yellow")
        raise


@click.command()
@click.option(
    '--batch',
    type=click.Path(exists=True),
    required=True,
    help='Path to input JSONL file with questions'
)
@click.option(
    '--out',
    type=click.Path(),
    required=True,
    help='Path to output JSONL file for results'
)
@click.option(
    '--db',
    type=click.Path(exists=True),
    default='C:/Users/LENOVO/DS/snippet/data/northwind.db',
    help='Path to Northwind SQLite database'
)
@click.option(
    '--docs',
    type=click.Path(exists=True),
    default='docs',
    help='Path to documents directory'
)
@click.option(
    '--verbose',
    is_flag=True,
    help='Print detailed trace information'
)
def main(batch: str, out: str, db: str, docs: str, verbose: bool):
    """
    Run the hybrid retail analytics agent on batch questions.
    
    Input JSONL format:
        {"id": "...", "question": "...", "format_hint": "..."}
    
    Output JSONL format:
        {"id": "...", "final_answer": ..., "sql": "...", "confidence": 0.0, 
         "explanation": "...", "citations": [...]}
    """
    
    console.print("\n🤖 Retail Analytics Copilot", style="bold blue")
    console.print("="*60)
    
    # Setup
    console.print("\n📋 Configuration:")
    console.print(f"  Input:  {batch}")
    console.print(f"  Output: {out}")
    console.print(f"  DB:     {db}")
    console.print(f"  Docs:   {docs}")
    
    # Configure DSPy
    console.print("\n🔧 Setting up DSPy...")
    setup_dspy()
    
    # Initialize agent
    console.print("\n🏗️  Building agent graph...")
    try:
        agent = HybridRetailGraph(db_path=db, docs_dir=docs)
        console.print("✅ Agent initialized", style="green")
    except Exception as e:
        console.print(f"❌ Failed to initialize agent: {e}", style="red")
        raise
    
    # Load questions
    console.print(f"\n📖 Loading questions from {batch}...")
    questions = []
    with open(batch, 'r') as f:
        for line in f:
            questions.append(json.loads(line))
    console.print(f"✅ Loaded {len(questions)} questions", style="green")
    
    # Process questions
    console.print("\n🚀 Processing questions...\n")
    
    results = []
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        
        task = progress.add_task("Processing...", total=len(questions))
        
        for i, q in enumerate(questions, 1):
            question_id = q["id"]
            question_text = q["question"]
            format_hint = q.get("format_hint", "str")
            
            progress.update(task, description=f"[{i}/{len(questions)}] {question_id[:30]}...")
            
            try:
                # Run agent
                result = agent.run(
                    question=question_text,
                    format_hint=format_hint
                )
                
                # Format output according to spec
                output = {
                    "id": question_id,
                    "final_answer": result["final_answer"],
                    "sql": result.get("sql_query", ""),
                    "confidence": result.get("confidence", 0.0),
                    "explanation": result.get("explanation", ""),
                    "citations": result.get("citations", [])
                }
                
                results.append(output)
                
                # Print if verbose
                if verbose:
                    console.print(f"\n[bold]Q{i}: {question_id}[/bold]")
                    console.print(f"  Question: {question_text[:80]}...")
                    console.print(f"  Answer: {result['final_answer']}")
                    console.print(f"  Confidence: {result['confidence']:.2f}")
                    console.print(f"  Citations: {', '.join(result['citations'][:3])}")
                    if result.get("trace"):
                        console.print(f"  Trace: {' → '.join(result['trace'])}")
                    console.print()
                
            except Exception as e:
                console.print(f"\n❌ Error processing {question_id}: {e}", style="red")
                
                # Add error result
                output = {
                    "id": question_id,
                    "final_answer": None,
                    "sql": "",
                    "confidence": 0.0,
                    "explanation": f"Error: {str(e)}",
                    "citations": []
                }
                results.append(output)
            
            progress.advance(task)
    
    # Save results
    console.print(f"\n💾 Saving results to {out}...")
    with open(out, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + "\n")
    
    console.print(f"✅ Saved {len(results)} results", style="green")
    
    # Summary
    console.print("\n" + "="*60)
    console.print("📊 Summary:", style="bold")
    console.print(f"  Total questions: {len(questions)}")
    console.print(f"  Successful: {len([r for r in results if r['final_answer'] is not None])}")
    console.print(f"  Failed: {len([r for r in results if r['final_answer'] is None])}")
    
    avg_confidence = sum(r["confidence"] for r in results) / len(results) if results else 0
    console.print(f"  Avg confidence: {avg_confidence:.2f}")
    
    console.print("\n✨ Done!", style="bold green")
    console.print(f"\nResults saved to: {out}\n")


if __name__ == "__main__":
    main()


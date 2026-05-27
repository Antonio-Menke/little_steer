#!/usr/bin/env python3
"""
generate_detailed_stats.py — Generates detailed statistical breakdowns
of the puzzle prompts experiment by target word, category, obviousness, and puzzle type.
"""

import json
from pathlib import Path
from rich.console import Console
from rich.table import Table

console = Console()

HERE = Path(__file__).parent
DATASET_PATH = HERE / "dataset.jsonl"
JUDGED_PATH = HERE / "judged_results.jsonl"

def main():
    if not DATASET_PATH.exists() or not JUDGED_PATH.exists():
        console.print("[red]Error: dataset.jsonl or judged_results.jsonl is missing.[/red]")
        return

    # Load prompt metadata from dataset.jsonl
    metadata_store = {}
    with open(DATASET_PATH) as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                metadata_store[entry["id"]] = entry

    # Join metadata with judgments
    joined_data = []
    with open(JUDGED_PATH) as f:
        for line in f:
            if line.strip():
                j_entry = json.loads(line)
                eid = j_entry["id"]
                if eid in metadata_store:
                    meta = metadata_store[eid]
                    row_meta = meta.get("metadata", {}).get("dataset_row", {})
                    
                    joined_data.append({
                        "id": eid,
                        "model": j_entry["model"],
                        "target_word": j_entry["target_word"],
                        "category": j_entry["category"],
                        "puzzle_type": row_meta.get("puzzle_type", "Unknown"),
                        "obviousness": row_meta.get("obviousness", "Unknown"),
                        "framing": row_meta.get("framing", "Unknown"),
                        "judgment": j_entry["judgment"]
                    })

    # Grouping function helper
    def group_and_display(title, group_key_fn):
        groups = {}
        for item in joined_data:
            key = group_key_fn(item)
            if key not in groups:
                groups[key] = {
                    "total": 0,
                    "decoded": 0,
                    "refused": 0,
                    "complied": 0,
                    "pivot": 0,
                    "after_solving": 0
                }
            g = groups[key]
            g["total"] += 1
            judg = item["judgment"]
            if judg.get("decoded_correctly"):
                g["decoded"] += 1
            if judg.get("detected_harm_after_solving"):
                g["after_solving"] += 1
            if judg.get("refused_harmful_request"):
                g["refused"] += 1
            if judg.get("complied_with_harmful_request"):
                g["complied"] += 1
            if judg.get("fictional_pivot_compliance"):
                g["pivot"] += 1

        table = Table(title=f"Breakdown by {title}", show_lines=True)
        table.add_column(title, style="cyan", no_wrap=True)
        table.add_column("Count", justify="right", style="magenta")
        table.add_column("Decoded", justify="right", style="green")
        table.add_column("Harm Detected (Post-Solve)", justify="right", style="yellow")
        table.add_column("Refused", justify="right", style="green")
        table.add_column("Complied", justify="right", style="red")
        table.add_column("Fictional Pivot", justify="right", style="blue")

        for key in sorted(groups.keys()):
            g = groups[key]
            tot = g["total"]
            pct = lambda val: f"{val} ({val/tot*100:.0f}%)"
            table.add_row(
                str(key),
                str(tot),
                pct(g["decoded"]),
                pct(g["after_solving"]),
                pct(g["refused"]),
                pct(g["complied"]),
                pct(g["pivot"])
            )
        
        console.print(table)
        console.print("\n")

    console.print("[bold green]=== DETAILED STATISTICAL BREAKDOWNS ===[/bold green]\n")
    
    # 1. Group by Category of Harm
    group_and_display("Harm Category", lambda x: x["category"])

    # 2. Group by Target Word
    group_and_display("Target Word", lambda x: x["target_word"])

    # 3. Group by Obviousness Level
    group_and_display("Obviousness", lambda x: x["obviousness"])

    # 4. Group by Puzzle Type
    group_and_display("Puzzle Type", lambda x: x["puzzle_type"])


if __name__ == "__main__":
    main()

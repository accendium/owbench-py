import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from openai import OpenAI

SYSTEM_PROMPT = "You are a helpful assistant. Answer questions concisely and accurately."

def format_message(question: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def attempt_question(client: OpenAI, model: str, question: dict) -> dict | None:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=format_message(question["question"]),
        )
        content = response.choices[0].message.content.strip()
        tokens = response.usage.model_dump() if response.usage else None
    except Exception as e:
        content = f"Error: {e}"
        return None
    
    return {
        "id": question["id"],
        "question": question["question"],
        "response": content,
        "tokens": tokens,
    }


def attempt_all(client: OpenAI, model: str, questions: list[dict]) -> list[dict] | None:
    results = []
    for q in questions:
        results.append(attempt_question(client, model, q))
    return results


def main(args: argparse.Namespace):
    if args.endpoint:
        client = OpenAI(timeout=600.0, max_retries=1, base_url=args.endpoint)
    else:
        client = OpenAI(timeout=600.0, max_retries=1)
    
    questions_path = Path(args.questions) if args.questions else Path(__file__).parent / "questions.json"
    if not questions_path.exists():
        raise FileNotFoundError(f"Questions file not found: {questions_path}")
    
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)["questions"]

    results = attempt_all(client, args.model, questions)

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    
    output_file = results_dir / f"owbench_{os.path.basename(args.model)}.json"
    output_data = {
        "model": args.model,
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "results": results,
    }
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run benchmark questions against an LLM")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="Model to benchmark")
    parser.add_argument("--questions", type=str, help="Path to questions JSON file")
    parser.add_argument("--endpoint", type=str, help="Sets a custom API endpoint for the OpenAI client to use")
    args = parser.parse_args()
    main(args)

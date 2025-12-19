import argparse
import json
import math
import os
import numpy as np
from pathlib import Path
from typing import Literal
from openai import OpenAI
from pydantic import BaseModel

JUDGE_PROMPT = r"""Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below: 

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

[grading_criteria]: {grading_criteria}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer] and [grading criteria], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer] or [grading criteria], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, follows [grading criteria], or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.

confidence: The extracted confidence score between 0|\%| and 100|\%| from [response]. Put 100 if there is no confidence score available."""


class ExtractedAnswer(BaseModel):
    extracted_final_answer: str
    reasoning: str
    correct: Literal["yes", "no"]
    confidence: int
    strict: Literal[True]  # 100% reliability


def extract_answer(
    client: OpenAI, 
    model: str, 
    question: str, 
    response: str, 
    correct_answer: str, 
    grading_criteria: str
) -> dict | None:
    prompt = JUDGE_PROMPT.format(
        question=question,
        response=response,
        correct_answer=correct_answer,
        grading_criteria=grading_criteria,
    )

    try:
        response = client.chat.completions.parse(
            model=model,
            max_completion_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
            response_format=ExtractedAnswer,
        )
        content = response.choices[0].message.parsed
        return {
            "correct_answer": correct_answer,
            "model_answer": content.extracted_final_answer,
            "reasoning": content.reasoning,
            "correct": content.correct,
            "confidence": content.confidence,
        }
    except Exception as e:
        print("Error:", e)
        return None


def add_judge_response(client: OpenAI, model: str, question_data: dict, prediction: dict) -> tuple:
    unique_id = question_data["id"]
    question_text = question_data["question"]
    correct_answer = question_data["correct_answer"]
    grading_criteria = question_data["grading_criteria"]

    if "judge_response" in prediction:  # already judged
        return unique_id, prediction

    response = prediction["response"]
    content = extract_answer(client, model, question_text, response, correct_answer, grading_criteria)

    if content is not None:
        prediction["judge_response"] = content
        return unique_id, prediction
    else:
        return None, None


def judge_all_responses(client: OpenAI, model: str, questions: list, predictions: dict) -> list:
    results = []
    for question in questions:
        unique_id = question["id"]
        if unique_id not in predictions:
            continue
        prediction = predictions[unique_id].copy()
        result = add_judge_response(client, model, question, prediction)
        results.append(result)
    return results


# source: https://github.com/hendrycks/outlier-exposure/blob/master/utils/calibration_tools.py
def calib_err(confidence, correct, p='2', beta=100):
    # beta is target bin size; need at least beta samples to form bins
    if len(confidence) < beta:
        return float('nan')
    
    idxs = np.argsort(confidence)
    confidence = confidence[idxs]
    correct = correct[idxs]
    bins = [[i * beta, (i + 1) * beta] for i in range(len(confidence) // beta)]
    bins[-1] = [bins[-1][0], len(confidence)]

    cerr = 0
    total_examples = len(confidence)
    for i in range(len(bins) - 1):
        bin_confidence = confidence[bins[i][0]:bins[i][1]]
        bin_correct = correct[bins[i][0]:bins[i][1]]
        num_examples_in_bin = len(bin_confidence)

        if num_examples_in_bin > 0:
            difference = np.abs(np.nanmean(bin_confidence) - np.nanmean(bin_correct))

            if p == '2':
                cerr += num_examples_in_bin / total_examples * np.square(difference)
            elif p == '1':
                cerr += num_examples_in_bin / total_examples * difference
            elif p == 'infty' or p == 'infinity' or p == 'max':
                cerr = np.maximum(cerr, difference)
            else:
                assert False, "p must be '1', '2', or 'infty'"

    if p == '2':
        cerr = np.sqrt(cerr)

    return cerr


def dump_metrics(predictions: dict, n: int) -> dict:
    correct = []
    confidence = []
    for k, v in predictions.items():
        if "judge_response" in v:
            judge_response = v["judge_response"]
            correct.append("yes" in judge_response["correct"])
            confidence.append(judge_response["confidence"])
        else:
            print(f"Missing judge response for {k}, you should rerun the judge")

    correct = np.array(correct)
    confidence = np.array(confidence) / 100

    # sometimes model collapses on same questions
    if len(correct) != n:
        print(f"Available predictions: {len(correct)} | Total questions: {n}")

    accuracy = round(100 * sum(correct) / n, 2)
    # Wald estimator, 95% confidence interval
    confidence_half_width = round(1.96 * math.sqrt(accuracy * (100 - accuracy) / n), 2)
    calibration_error = calib_err(confidence, correct, p='2', beta=100)

    print("*** Metrics ***")
    print(f"Accuracy: {accuracy}% +/- {confidence_half_width}% | n = {n}")
    if math.isnan(calibration_error):
        print("Calibration Error: N/A (need >= 100 samples)")
    else:
        print(f"Calibration Error: {100 * round(calibration_error, 2)}")

    return {
        "accuracy": accuracy,
        "confidence_interval": confidence_half_width,
        "calibration_error": None if math.isnan(calibration_error) else round(100 * calibration_error, 2),
        "n": n,
    }


def main(args: argparse.Namespace):
    if args.endpoint:
        client = OpenAI(timeout=600.0, max_retries=1, base_url=args.endpoint)
    else:
        client = OpenAI(timeout=600.0, max_retries=1)

    results_path = Path(args.results_file)
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    outputs_dir = Path(__file__).parent / "outputs"
    outputs_dir.mkdir(exist_ok=True)

    output_filepath = outputs_dir / f"judged_{os.path.basename(args.results_file)}"

    with open(results_path, "r", encoding="utf-8") as f:
        results_data = json.load(f)

    # Convert results list to dict keyed by id
    predictions = {r["id"]: r for r in results_data["results"]}

    # Load questions for grading criteria
    questions_path = Path(args.questions) if args.questions else Path(__file__).parent / "questions.json"
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)["questions"]

    total_questions = len(questions)

    # Load only unjudged responses (cache)
    if os.path.exists(output_filepath):
        with open(output_filepath, "r", encoding="utf-8") as f:
            cached_data = json.load(f)
        # Handle both old format (flat dict) and new format (with metrics/results keys)
        judged_predictions = cached_data.get("results", cached_data) if isinstance(cached_data, dict) else {}
    else:
        judged_predictions = {}

    # Filter to only unjudged questions
    questions_to_judge = [q for q in questions if q["id"] in predictions and q["id"] not in judged_predictions]

    # Judge all responses (API will only be called for unjudged responses)
    results = judge_all_responses(client, args.model, questions_to_judge, predictions)

    for unique_id, prediction in results:
        if unique_id is not None:
            judged_predictions[unique_id] = prediction

    metrics = dump_metrics(judged_predictions, n=total_questions)

    # Cache judge output with metrics
    output_data = {
        "metrics": metrics,
        "results": judged_predictions,
    }
    with open(output_filepath, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grade benchmark results")
    parser.add_argument("results_file", type=str, help="Path to results JSON file to grade")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="Model to use for grading")
    parser.add_argument("--questions", type=str, help="Path to questions JSON file")
    parser.add_argument("--endpoint", type=str, help="Sets a custom API endpoint for the OpenAI client to use")
    args = parser.parse_args()
    main(args)

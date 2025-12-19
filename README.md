# owbench - Simple LLM Benchmark

A simple QnA-style benchmark for evaluating LLM accuracy using a grader AI.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```bash
# Set your API key
export OPENAI_API_KEY="sk-..."

# Run the benchmark
python -m owbench.benchmark
```

### Custom Endpoint

```bash
# Using environment variable
export OPENAI_BASE_URL="https://custom-endpoint.com/v1"
python -m owbench.benchmark

# Using CLI argument
python -m owbench.benchmark --base-url "https://custom-endpoint.com/v1"
```

### All Options

```bash
python -m owbench.benchmark --help
```

| Argument | Description | Default |
|----------|-------------|---------|
| `--base-url` | OpenAI API base URL | `OPENAI_BASE_URL` env var |
| `--api-key` | OpenAI API key | `OPENAI_API_KEY` env var |
| `--model` | Model to benchmark | `gpt-4o-mini` |
| `--grader-model` | Model for grading | Same as `--model` |
| `--questions` | Path to custom questions JSON | Bundled questions |
| `--output` | Path to save results JSON | None |
| `--quiet` | Suppress verbose output | False |

### Examples

```bash
# Benchmark GPT-4o
python -m owbench.benchmark --model gpt-4o

# Use different grader model
python -m owbench.benchmark --model gpt-3.5-turbo --grader-model gpt-4o

# Save results to file
python -m owbench.benchmark --output results.json

# Use custom questions
python -m owbench.benchmark --questions my_questions.json
```

## Custom Questions

Create a JSON file with the following structure:

```json
{
  "questions": [
    {
      "id": 1,
      "question": "What is the capital of France?",
      "expected_answer": "Paris",
      "grading_criteria": "Answer must correctly identify Paris as the capital"
    }
  ]
}
```

## Output

```
Running LLM Benchmark (10 questions)
Model: gpt-4o-mini
Grader: gpt-4o-mini
Endpoint: https://api.openai.com/v1
--------------------------------------------------

[1/10] What is the capital of France?
  Response: "The capital of France is Paris."
  Score: 1.0 (Correct)
  Reason: The response correctly identifies Paris as the capital of France.

...

==================================================
=== Results ===
Total Score: 10/10 (100.0%)
==================================================
```


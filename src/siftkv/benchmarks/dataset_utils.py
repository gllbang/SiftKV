import json
import logging
from pathlib import Path
from typing import List, Dict, Any
from datasets import load_dataset, Dataset

logger = logging.getLogger(__name__)

def load_dataset_for_benchmarking(
    dataset_name: str,
    split: str,
    limit: int = None,
    prompt_field: str = None,
    answer_field: str = None,
    subset: str = None
) -> List[Dict[str, Any]]:
    """
    Loads and formats a dataset for benchmarking.

    Args:
        dataset_name: The name of the dataset on Hugging Face Hub.
        split: The dataset split to use (e.g., 'test').
        limit: The maximum number of samples to return.
        prompt_field: The field name containing the problem/question.
        answer_field: The field name containing the answer/solution.
        subset: Optional subset name for datasets with multiple configurations.

    Returns:
        A list of formatted problems.
    """
    logger.info(f"Loading dataset {dataset_name} (split: {split}, subset: {subset})")
    dataset_path = Path(dataset_name)
    if dataset_path.is_file():
        dataset = _load_local_records(dataset_path)
    else:
        try:
            if subset:
                dataset = load_dataset(dataset_name, name=subset, split=split)
            else:
                dataset = load_dataset(dataset_name, split=split)
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            raise

    # Determine field names if not provided
    if prompt_field is None:
        prompt_field = _find_prompt_field(dataset)
    if answer_field is None:
        answer_field = _find_answer_field(dataset)

    logger.info(f"Using prompt field: {prompt_field}, answer field: {answer_field}")

    formatted_problems = []
    for i, example in enumerate(dataset):
        if limit and i >= limit:
            break
        
        # Extract prompt and answer
        if prompt_field in example and answer_field in example:
            prompt = example[prompt_field]
            answer = example[answer_field]
        else:
            logger.warning(f"Skipping example {i} due to missing fields. Available: {example.keys()}")
            continue

        formatted_id = next(
            (
                example[key]
                for key in ("task_id", "id", "index")
                if key in example and example[key] is not None
            ),
            f"{dataset_path.stem if dataset_path.is_file() else dataset_name}-{split}-{i}",
        )
        formatted_problems.append({
            "id": formatted_id,
            "prompt": prompt,
            "reference_answer": answer,
        })
        
    logger.info(f"Loaded {len(formatted_problems)} problems.")
    return formatted_problems


def _load_local_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        records = [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]
    elif path.suffix.lower() == ".json":
        payload = json.loads(path.read_text())
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            for key in ("data", "examples", "records", "test"):
                if isinstance(payload.get(key), list):
                    records = payload[key]
                    break
            else:
                raise ValueError(f"local dataset {path} has no record list")
        else:
            raise ValueError(f"local dataset {path} must contain a list or object")
    else:
        raise ValueError(f"local dataset must be JSON or JSONL: {path}")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError(f"local dataset {path} contains a non-object record")
    return records

def _column_names(dataset) -> list[str]:
    if hasattr(dataset, "column_names"):
        return list(dataset.column_names)
    names: set[str] = set()
    for record in dataset:
        names.update(record)
    return sorted(names)


def _find_prompt_field(dataset) -> str:
    """Find the field name containing the problem/question."""
    prompt_fields = ["prompt", "problem", "question"]
    for field in prompt_fields:
        if field in _column_names(dataset):
            return field
    raise ValueError(f"Could not find prompt field. Available columns: {_column_names(dataset)}")

def _find_answer_field(dataset) -> str:
    """Find the field name containing the answer/solution."""
    answer_fields = ["answer", "canonical_solution", "solution", "reference_answer"]
    for field in answer_fields:
        if field in _column_names(dataset):
            return field
    raise ValueError(f"Could not find answer field. Available columns: {_column_names(dataset)}")

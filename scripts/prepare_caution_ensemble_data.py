import json
from pathlib import Path


CAUTION_ROOT = Path.home() / "workplace" / "Caution"

PROJECT_ROOT = (
    Path.home() / "workplace" / "caution_based_ensemble"
)

INPUT_PATH = (
    CAUTION_ROOT
    / "outputs/repro_v2"
    / "repro_v2_rnd_gsm8k_s42_20260825_025440_responses"
    / "all_responses.jsonl"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs/caution_ensemble/data/train_responses.jsonl"
)

EXPECTED_COUNT = 5000


def main():
    records = []
    seen_ids = set()

    with INPUT_PATH.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            item = json.loads(line)

            # Original generation output format
            if isinstance(item.get("request"), dict):
                request = item["request"]
                response = item["response"]

                if "error" in response:
                    raise ValueError(
                        f"Generation error at line {line_num}"
                    )

                prompt = request["prompt"]
                text = response["generated_text"]
                uuid = request["uuid"]

            # Already flattened format
            else:
                prompt = item["prompt"]
                text = item["response"]
                uuid = item["uuid"]

            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Invalid prompt: {line_num}")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Invalid response: {line_num}")

            if uuid in seen_ids:
                raise ValueError(f"Duplicate UUID: {uuid}")

            seen_ids.add(uuid)

            records.append({
                "uuid": uuid,
                "prompt": prompt,
                "response": text,
            })

    if len(records) != EXPECTED_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_COUNT} records, "
            f"found {len(records)}"
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print(f"Input : {INPUT_PATH}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Total : {len(records)}")


if __name__ == "__main__":
    main()
import json
import os

dataset_dir = os.path.join(os.path.curdir, 'datasets')
def load_data() -> list[dict]:
    documents = []

    with open(os.path.join(dataset_dir, 'amharic_train.jsonl'), 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)

            documents.append({
                "text": data["text"],
                "summary": data["summary"]
            })

    print(f"Loaded {len(documents)} documents")
    return documents


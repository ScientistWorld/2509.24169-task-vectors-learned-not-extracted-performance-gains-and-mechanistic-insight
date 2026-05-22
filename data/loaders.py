"""
Data loading for LTV reproduction.
Dataset loading without `datasets` library to avoid numpy/pandas conflicts.
Datasets: SST-2 (from cached JSON), TREC (raw source files), Capital,
Antonym (small substitute lists).
"""
import json
import os
import random


# Pre-cached dataset directory
DATA_DIR = "/home/user/data"

# Prompt templates from the paper
PROMPT_TEMPLATES = {
    "sst2": {"template": "{sentence} Sentiment: {label}", "labels": ["positive", "negative"]},
    "trec": {
        "template": "Question: {sentence} Type: {label}",
        "labels": ["abbreviation", "entity", "description", "human", "location", "number"],
    },
    "antonym": {"template": "{word} Answer: {label}", "labels": None},
    "capital": {"template": "{country} Answer: {label}", "labels": None},
}

TREC_LABELS = {
    "ABBR": "abbreviation",
    "ENTY": "entity",
    "DESC": "description",
    "HUM": "human",
    "LOC": "location",
    "NUM": "number",
}


def load_sst2():
    """Load SST-2 from cached JSON."""
    json_path = os.path.join(DATA_DIR, "sst2.json")
    if os.path.exists(json_path):
        with open(json_path) as f:
            data = json.load(f)
        # Wrap in dict format for compatibility
        return {
            "train": data["train"],
            "validation": data["validation"],
            "test": data["test"],
        }
    raise FileNotFoundError(f"SST-2 JSON not found at {json_path}")


def _parse_trec_file(path):
    records = []
    with open(path, "rb") as f:
        for row in f:
            # Match the HuggingFace dataset script's handling of one bad byte.
            line = row.replace(b"\xf0", b" ").strip().decode("utf-8")
            fine_label, _, text = line.partition(" ")
            coarse = fine_label.split(":", 1)[0]
            records.append(
                {
                    "text": text,
                    "coarse_label": coarse,
                    "label-coarse": TREC_LABELS[coarse],
                    "fine_label": fine_label,
                }
            )
    return records


def load_trec():
    """Load TREC question classification from raw files downloaded by scripts/download.sh."""
    trec_dir = os.path.join(DATA_DIR, "downloads", "trec")
    train_path = os.path.join(trec_dir, "train_5500.label")
    test_path = os.path.join(trec_dir, "TREC_10.label")
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(
            f"TREC raw files not found under {trec_dir}; run scripts/download.sh first."
        )
    return {
        "train": _parse_trec_file(train_path),
        "test": _parse_trec_file(test_path),
    }


def create_capital_dataset():
    """Create the Capital dataset (country -> capital)."""
    return [
        ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
        ("Portugal", "Lisbon"), ("Netherlands", "Amsterdam"), ("Belgium", "Brussels"),
        ("Austria", "Vienna"), ("Switzerland", "Bern"), ("Poland", "Warsaw"),
        ("Czech Republic", "Prague"), ("Hungary", "Budapest"), ("Greece", "Athens"),
        ("Sweden", "Stockholm"), ("Norway", "Oslo"), ("Denmark", "Copenhagen"), ("Finland", "Helsinki"),
        ("Ireland", "Dublin"), ("China", "Beijing"), ("Japan", "Tokyo"), ("India", "New Delhi"),
        ("South Korea", "Seoul"), ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"), ("Indonesia", "Jakarta"),
        ("Singapore", "Singapore"), ("Australia", "Canberra"), ("Canada", "Ottawa"), ("Mexico", "Mexico City"),
        ("Brazil", "Brasilia"), ("Argentina", "Buenos Aires"), ("Egypt", "Cairo"), ("Turkey", "Ankara"),
        ("Israel", "Jerusalem"), ("Russia", "Moscow"), ("Saudi Arabia", "Riyadh"), ("Iran", "Tehran"),
        ("Pakistan", "Islamabad"), ("South Africa", "Pretoria"), ("Nigeria", "Abuja"),
        ("Romania", "Bucharest"), ("Bulgaria", "Sofia"), ("Croatia", "Zagreb"), ("Serbia", "Belgrade"),
        ("Ukraine", "Kyiv"), ("Iraq", "Baghdad"), ("Afghanistan", "Kabul"),
        ("Bangladesh", "Dhaka"), ("Sri Lanka", "Colombo"), ("Chile", "Santiago"), ("Colombia", "Bogota"),
        ("Peru", "Lima"), ("Venezuela", "Caracas"), ("Ecuador", "Quito"),
    ]


def create_antonym_dataset():
    """Create the Antonym dataset (word -> antonym)."""
    return [
        ("good", "bad"), ("bad", "good"), ("happy", "sad"), ("sad", "happy"),
        ("hot", "cold"), ("cold", "hot"), ("fast", "slow"), ("slow", "fast"),
        ("big", "small"), ("small", "big"), ("tall", "short"), ("short", "tall"),
        ("old", "young"), ("young", "old"), ("rich", "poor"), ("poor", "rich"),
        ("strong", "weak"), ("weak", "strong"), ("easy", "hard"), ("hard", "easy"),
        ("light", "dark"), ("dark", "light"), ("noisy", "quiet"), ("quiet", "noisy"),
        ("clean", "dirty"), ("dirty", "clean"), ("dry", "wet"), ("wet", "dry"),
        ("full", "empty"), ("empty", "full"), ("high", "low"), ("low", "high"),
        ("wide", "narrow"), ("narrow", "wide"), ("thick", "thin"), ("thin", "thick"),
        ("deep", "shallow"), ("shallow", "deep"), ("heavy", "light"), ("loud", "soft"),
        ("soft", "loud"), ("sharp", "dull"), ("dull", "sharp"), ("rough", "smooth"),
        ("smooth", "rough"), ("sweet", "sour"), ("sour", "sweet"), ("early", "late"),
        ("late", "early"), ("near", "far"), ("far", "near"), ("open", "closed"),
        ("closed", "open"), ("inside", "outside"), ("outside", "inside"),
        ("front", "back"), ("back", "front"), ("left", "right"), ("right", "left"),
        ("up", "down"), ("down", "up"), ("day", "night"), ("night", "day"),
        ("sunny", "cloudy"), ("cloudy", "sunny"), ("winter", "summer"), ("summer", "winter"),
        ("male", "female"), ("female", "male"), ("natural", "artificial"), ("artificial", "natural"),
        ("alive", "dead"), ("dead", "alive"), ("true", "false"), ("false", "true"),
        ("safe", "dangerous"), ("dangerous", "safe"), ("polite", "rude"), ("rude", "polite"),
        ("kind", "cruel"), ("cruel", "kind"), ("honest", "dishonest"), ("dishonest", "honest"),
        ("brave", "cowardly"), ("cowardly", "brave"), ("calm", "nervous"), ("nervous", "calm"),
        ("clever", "stupid"), ("stupid", "clever"), ("wise", "foolish"), ("foolish", "wise"),
        ("positive", "negative"), ("negative", "positive"), ("modern", "ancient"), ("ancient", "modern"),
        ("public", "private"), ("private", "public"), ("simple", "complex"), ("complex", "simple"),
        ("fair", "unfair"), ("unfair", "fair"), ("legal", "illegal"), ("illegal", "legal"),
        ("secure", "insecure"), ("insecure", "secure"), ("stable", "unstable"), ("unstable", "stable"),
        ("fresh", "stale"), ("stale", "fresh"), ("tight", "loose"), ("loose", "tight"),
        ("inner", "outer"), ("outer", "inner"), ("superior", "inferior"), ("inferior", "superior"),
        ("junior", "senior"), ("senior", "junior"), ("internal", "external"), ("external", "internal"),
        ("horizontal", "vertical"), ("vertical", "horizontal"), ("pure", "impure"), ("impure", "pure"),
    ]


def format_prompt(example, dataset_name, include_label=True):
    """Format a prompt from an example."""
    tmpl = PROMPT_TEMPLATES[dataset_name]["template"]

    if dataset_name == "sst2":
        sentence = example["sentence"]
        label = example["label"]  # 0=negative, 1=positive
        label_str = "positive" if label == 1 else "negative"
        if include_label:
            return tmpl.format(sentence=sentence, label=label_str)
        else:
            return tmpl.format(sentence=sentence, label="")

    elif dataset_name == "trec":
        sentence = example["text"]
        label_str = example["label-coarse"]
        if include_label:
            return tmpl.format(sentence=sentence, label=label_str)
        else:
            return tmpl.format(sentence=sentence, label="")

    elif dataset_name == "capital":
        country = example[0]
        capital = example[1]
        if include_label:
            return tmpl.format(country=country, label=capital)
        else:
            return tmpl.format(country=country, label="")

    elif dataset_name == "antonym":
        word = example[0]
        answer = example[1]
        if include_label:
            return tmpl.format(word=word, label=answer)
        else:
            return tmpl.format(word=word, label="")

    raise ValueError(f"Unknown dataset: {dataset_name}")


def compute_accuracy(predictions, references, dataset_name):
    """Compute accuracy given predictions and references."""
    correct = 0
    for pred, ref in zip(predictions, references):
        if dataset_name == "sst2":
            ref_str = "positive" if ref == 1 else "negative"
            match = pred.lower().strip() == ref_str.lower().strip()
        elif dataset_name == "trec":
            match = pred.strip().lower() == str(ref).strip().lower()
        elif dataset_name == "capital":
            match = pred.strip().lower() == str(ref).strip().lower()
        elif dataset_name == "antonym":
            match = pred.strip().lower() == str(ref).strip().lower()
        else:
            match = pred.strip() == str(ref).strip()
        if match:
            correct += 1
    return correct / len(predictions) if predictions else 0.0


def load_all_datasets():
    """Load all datasets and return as a dict."""
    datasets = {}

    # SST-2
    try:
        datasets["sst2"] = load_sst2()
        n_train = len(datasets["sst2"]["train"])
        n_val = len(datasets["sst2"]["validation"])
        n_test = len(datasets["sst2"]["test"])
        print(f"Loaded sst2: train={n_train}, val={n_val}, test={n_test}")
    except Exception as e:
        print(f"Failed to load sst2: {e}")

    try:
        datasets["trec"] = load_trec()
        print(
            f"Loaded trec: train={len(datasets['trec']['train'])}, "
            f"test={len(datasets['trec']['test'])}"
        )
    except Exception as e:
        print(f"Failed to load trec: {e}")

    # Synthetic datasets
    datasets["capital"] = create_capital_dataset()
    datasets["antonym"] = create_antonym_dataset()
    print(f"Created synthetic datasets: capital={len(datasets['capital'])}, antonym={len(datasets['antonym'])}")

    return datasets


if __name__ == "__main__":
    datasets = load_all_datasets()
    print("All datasets loaded successfully!")

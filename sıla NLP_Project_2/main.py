import csv
import time
import ollama
from pathlib import Path


# EXPERIMENT CONFIGURATION

MODEL = "qwen2.5:3b"
SEED = 42
TEMPERATURES = [0.2, 0.8, 1.5]

DATASET_PATH = "dataset_new.csv"
RESULTS_DIR = Path("results")


# LOAD TRANSLATION DATASET

def load_dataset():

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8-sig"
    ) as file:

        sample = file.read(4096)
        file.seek(0)

        dialect = csv.Sniffer().sniff(
            sample,
            delimiters="\t;,"
        )

        dataset = list(csv.DictReader(file, dialect=dialect))

    return dataset


# GENERATE TRANSLATION

def translate_sentence(source, temperature):

    prompt = f"""
Translate the following English sentence into Turkish.

Return only the Turkish translation.
Do not add explanations or comments.

English sentence:
{source}

Turkish translation:
"""

    start = time.perf_counter()

    prediction = ""
    error = ""

    try:

        response = ollama.chat(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={
                "temperature": temperature,
                "seed": SEED
            }
        )

        prediction = response["message"]["content"].strip()

        if not prediction:
            error = "Empty model response"

    except Exception as exc:

        error = str(exc)

    duration = round(time.perf_counter() - start, 2)

    return prediction, duration, error


# RUN A TEMPERATURE EXPERIMENT

def run_experiment(dataset, temperature):

    output_path = RESULTS_DIR / f"temperature_{temperature}.csv"

    experiment_start = time.perf_counter()
    error_count = 0
    response_times = []

    print("\n" + "=" * 55)
    print("Running experiment")
    print("Temperature:", temperature)
    print("=" * 55)

    with open(
        output_path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.writer(file, delimiter=";")

        writer.writerow([
            "id",
            "source",
            "reference",
            "prediction",
            "temperature",
            "response_time",
            "error"
        ])

        for index, row in enumerate(dataset, start=1):

            source = row["source"]
            reference = row["reference"]

            prediction, duration, error = translate_sentence(
                source,
                temperature
            )

            response_times.append(duration)

            if error:
                error_count += 1

            writer.writerow([
                row["id"],
                source,
                reference,
                prediction,
                temperature,
                duration,
                error
            ])

            file.flush()

            print(f"\nSentence {index}/{len(dataset)}")
            print("Source:", source)
            print("Reference:", reference)
            print("Translation:", prediction)
            print(f"Response time: {duration:.2f} seconds")

            if error:
                print("Error:", error)

    total_duration = time.perf_counter() - experiment_start

    average_duration = (
        sum(response_times) / len(response_times)
        if response_times else 0
    )

    print("\n" + "-" * 55)
    print("EXPERIMENT SUMMARY")
    print("Temperature:", temperature)
    print("Total sentences:", len(dataset))
    print("Successful responses:", len(dataset) - error_count)
    print("Errors:", error_count)
    print(f"Average response time: {average_duration:.2f} seconds")
    print(f"Total experiment time: {total_duration:.2f} seconds")
    print("Results saved:", output_path)


# MAIN PROGRAM

def main():

    RESULTS_DIR.mkdir(exist_ok=True)

    dataset = load_dataset()

    print("Model:", MODEL)
    print("Seed:", SEED)
    print("Dataset size:", len(dataset))
    print("Temperatures:", TEMPERATURES)

    if not dataset:
        print("Dataset is empty.")
        return

    total_start = time.perf_counter()

    for temperature in TEMPERATURES:

        run_experiment(dataset, temperature)

    total_time = time.perf_counter() - total_start

    print("\n" + "=" * 55)
    print("ALL EXPERIMENTS COMPLETED")
    print(f"Total execution time: {total_time:.2f} seconds")
    print("=" * 55)


if __name__ == "__main__":
    main()
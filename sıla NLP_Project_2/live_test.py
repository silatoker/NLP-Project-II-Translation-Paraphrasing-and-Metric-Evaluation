
import csv
from main import translate_sentence, MODEL, SEED
from evaluation import evaluate_sentence


def run_test(row, temperature):

    source = row["source"]
    reference = row["reference"]

    prediction, duration, error = translate_sentence(
        source, temperature
    )

    print("\n" + "-" * 50)
    print("Sentence ID:", row["id"])
    print("Temperature:", temperature)
    print("Source:", source)
    print("Reference:", reference)
    print("Prediction:", prediction)
    print("Response time:", duration, "seconds")

    if error:
        print("Error:", error)
        return None

    b, m, c = evaluate_sentence(reference, prediction)

    print(f"BLEU   : {b:.2f}")
    print(f"METEOR : {m:.2f}")
    print(f"chrF   : {c:.2f}")

    return [
        row["id"],
        row["type"],
        temperature,
        source,
        reference,
        prediction,
        round(b, 2),
        round(m, 2),
        round(c, 2)
    ]


def main():

    with open(
        "live_dataset.csv",
        "r",
        encoding="utf-8-sig"
    ) as file:

        dataset = list(
            csv.DictReader(file, delimiter=";")
        )

    existing = [
        row for row in dataset
        if row["type"] == "existing"
    ]

    unseen = [
        row for row in dataset
        if row["type"] == "unseen"
    ]

    results = []

    print("Model:", MODEL)
    print("Seed:", SEED)

    # LIVE TEST 1: TEMPERATURE COMPARISON

    print("\n===== LIVE TEST 1 =====")
    print("Existing sentences at two temperatures")

    for temperature in [0.2, 1.5]:

        for row in existing:

            result = run_test(row, temperature)

            if result is not None:
                results.append(result)

    # LIVE TEST 2: HUMAN-METRIC DISAGREEMENT

    print("\n===== LIVE TEST 2 =====")
    print("Human-Metric Disagreement")

    for result in results:

        if result[0] == "16" and result[2] == 0.2:

            print("Source:", result[3])
            print("Reference:", result[4])
            print("Prediction:", result[5])
            print("BLEU:", result[6])
            print("METEOR:", result[7])
            print("chrF:", result[8])

    # LIVE TEST 3: NEW SENTENCES

    print("\n===== LIVE TEST 3 =====")
    print("New sentences at temperature 0.8")

    for row in unseen:

        result = run_test(row, 0.8)

        if result is not None:
            results.append(result)

    # SAVE RESULTS

    with open(
        "live_results.csv",
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.writer(file, delimiter=";")

        writer.writerow([
            "id",
            "type",
            "temperature",
            "source",
            "reference",
            "prediction",
            "BLEU",
            "METEOR",
            "chrF"
        ])

        writer.writerows(results)

    print("\n===== LIVE TEST COMPLETED =====")
    print("Total attempts:", len(existing) * 2 + len(unseen))
    print("Evaluated responses:", len(results))
    print("Results saved: live_results.csv")


if __name__ == "__main__":
    main()

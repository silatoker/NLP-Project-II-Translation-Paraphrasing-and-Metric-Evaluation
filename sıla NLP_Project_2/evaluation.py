
import csv
from pathlib import Path
from sacrebleu.metrics import BLEU, CHRF
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import wordpunct_tokenize

# EXPERIMENT SETTINGS

TEMPERATURES = [0.2, 0.8, 1.5]
RESULTS_DIR = Path("results")

bleu = BLEU(tokenize="13a")
sentence_bleu = BLEU(tokenize="13a", effective_order=True)
chrf = CHRF()


# METEOR ADAPTATION FOR TURKISH

class IdentityStemmer:
    def stem(self, word):
        return word


class EmptyWordNet:
    def synsets(self, word):
        return []


def calculate_meteor(reference, prediction):
    return meteor_score(
        [wordpunct_tokenize(reference)],
        wordpunct_tokenize(prediction),
        stemmer=IdentityStemmer(),
        wordnet=EmptyWordNet()
    ) *100


# SENTENCE LEVEL EVALUATION

def evaluate_sentence(reference, prediction):

    bleu_value = sentence_bleu.sentence_score(
        prediction, [reference]
    ).score

    meteor_value = calculate_meteor(
        reference, prediction
    )

    chrf_value = chrf.sentence_score(
        prediction, [reference]
    ).score

    return bleu_value, meteor_value, chrf_value


# TEMPERATURE LEVEL EVALUATION

def evaluate_temperature(temperature):

    filename = RESULTS_DIR / f"temperature_{temperature}.csv"

    with open(filename, "r", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file, delimiter=";"))

    predictions = []
    references = []
    meteor_values = []
    sentence_results = []

    errors = 0

    for row in rows:

        reference = row["reference"]
        prediction = row["prediction"]

        if row["error"]:
            errors += 1
            continue

        predictions.append(prediction)
        references.append(reference)

        b, m, c = evaluate_sentence(reference, prediction)

        meteor_values.append(m)

        sentence_results.append([
            row["id"],
            temperature,
            row["source"],
            reference,
            prediction,
            round(b, 2),
            round(m, 2),
            round(c, 2)
        ])

    if not predictions:
        raise ValueError(
            f"No valid responses for temperature {temperature}"
        )

    corpus_bleu = bleu.corpus_score(
        predictions, [references]
    ).score

    corpus_chrf = chrf.corpus_score(
        predictions, [references]
    ).score

    average_meteor = sum(meteor_values) / len(meteor_values)

    summary = [
        temperature,
        len(predictions),
        errors,
        round(corpus_bleu, 2),
        round(average_meteor, 2),
        round(corpus_chrf, 2)
    ]

    print("\n" + "=" * 45)
    print("EVALUATION RESULTS")
    print("=" * 45)
    print("Temperature:", temperature)
    print("Total sentences:", len(rows))
    print("Evaluated sentences:", len(predictions))
    print("Runtime errors:", errors)
    print(f"BLEU   : {corpus_bleu:.2f}")
    print(f"METEOR : {average_meteor:.2f}")
    print(f"chrF   : {corpus_chrf:.2f}")

    return summary, sentence_results


# SAVE EVALUATION RESULTS

def save_results(summary, details):

    with open(
        RESULTS_DIR / "metric_summary.csv",
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.writer(file, delimiter=";")

        writer.writerow([
            "temperature",
            "evaluated",
            "errors",
            "BLEU",
            "METEOR",
            "chrF"
        ])

        writer.writerows(summary)

    with open(
        RESULTS_DIR / "sentence_scores.csv",
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.writer(file, delimiter=";")

        writer.writerow([
            "id",
            "temperature",
            "source",
            "reference",
            "prediction",
            "BLEU",
            "METEOR",
            "chrF"
        ])

        writer.writerows(details)


# MAIN PROGRAM

def main():

    all_summaries = []
    all_details = []

    for temperature in TEMPERATURES:

        summary, details = evaluate_temperature(temperature)

        all_summaries.append(summary)
        all_details.extend(details)

    save_results(all_summaries, all_details)

    print("\n" + "=" * 45)
    print("ALL EVALUATIONS COMPLETED")
    print("=" * 45)

    print("Summary: results/metric_summary.csv")
    print("Details: results/sentence_scores.csv")

    print("\nBLEU Signature:", bleu.get_signature())
    print("chrF Signature:", chrf.get_signature())


if __name__ == "__main__":
    main()

"""Rebuild public summary metrics from archived per-question scores, offline."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from evaluation_support import paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
METHODS = {'EviRoute', 'LightRAG', 'HippoRAG', 'T-RAG', 'B5'}
VARIANTS = {'Full', 'A_IR', 'A_UNIFIED_KGRAG', 'A_V'}
FIELDS = {'accuracy': 'Accuracy', 'evidence_recall': 'Evidence recall',
          'answer_faithfulness': 'Answer fidelity', 'misanswer_rate': 'Misanswer rate',
          'mean_latency_ms': 'Mean response time'}


def read(name):
    with (ROOT / 'results' / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, key):
    check(math.isclose(actual, float(expected), abs_tol=1e-9, rel_tol=1e-10),
          (key, actual, expected))


def summarize(rows):
    def average(field):
        return mean(float(x[field]) for x in rows)
    controls = [x for x in rows if int(x['control'])]
    check(len(controls) == len(rows) // 4, 'Wrong control count')
    result = dict(accuracy=average('correct'), evidence_recall=average('evidence_recall'),
                  answer_faithfulness=average('answer_faithfulness'),
                  misanswer_rate=mean(int(x['misanswer']) for x in controls),
                  mean_latency_ms=average('latency_ms'))
    matrix = Counter((x['expected_status'], x['predicted_status']) for x in rows)
    f1 = []
    for state, field in [('answered', 'answer_recall'), ('clarify', 'clarify_recall'),
                         ('abstain', 'abstain_recall')]:
        tp = matrix[state, state]
        actual = sum(n for (a, b), n in matrix.items() if a == state)
        predicted = sum(n for (a, b), n in matrix.items() if b == state)
        result[field] = tp / actual
        f1.append(2 * tp / (actual + predicted))
    result['response_macro_f1'] = mean(f1)
    return result


def main():
    main_rows = read('per_question.csv')
    ablation = read('ablation_per_question.csv')
    check(len(main_rows) == 3000 and len(ablation) == 2400, 'Unexpected row count')
    for domain, label in [('battery', 'Battery DFMEA'), ('wind', 'Floating wind FMEA')]:
        questions = (ROOT / 'data' / domain / 'questions.jsonl').read_text(encoding='utf8')
        ids = {json.loads(line)['qid'] for line in questions.splitlines()}
        check(len(ids) == 100, domain)
        grouped = {}
        for dataset, methods, column in [(main_rows, METHODS, 'method_key'),
                                         (ablation, VARIANTS, 'method')]:
            for method in sorted(methods):
                selected = [x for x in dataset if x['domain'] == domain and x[column] == method]
                keys = {(x['qid'], x['round']) for x in selected}
                check(len(selected) == 300 and keys == {(i, r) for i in ids for r in '123'}, method)
                summary = summarize(selected)
                if method in VARIANTS:
                    target, = [x for x in read('ablation.csv') if x['dataset'] == domain and x['method'] == method]
                    for key, value in summary.items():
                        name = 'mean_response_time_ms' if key == 'mean_latency_ms' else key
                        if target[name]:
                            compare(value, target[name], (method, name))
                else:
                    name = selected[0]['method']
                    grouped[name] = {i: [x for x in selected if x['qid'] == i] for i in ids}
                    target, = [x for x in read('main_comparison.csv') if x['Domain'] == label and x['Method'] == name]
                    rounds = []
                    for r in '123':
                        stats = summarize([x for x in selected if x['round'] == r])
                        ref, = [x for x in read('per_round.csv') if (x['domain'], x['method_key'], x['round']) == (domain, method, r)]
                        for field in FIELDS:
                            compare(stats[field], ref[field], (method, r, field))
                        rounds.append(stats)
                    for field, title in FIELDS.items():
                        compare(summary[field], target[title], (method, field))
                        compare(stdev(x[field] for x in rounds), target[title + '_sd'], field)
                print(domain, method, format(summary['accuracy'], '.2%'))
        pairs = [x for x in read('paired_confidence_intervals.csv') if x['domain'] == domain]
        check(len({(x['comparison'], x['metric']) for x in pairs}) == 12, domain)
        for row in pairs:
            left, right = row['comparison'].split(' - ')
            field = 'correct' if row['metric'] == 'accuracy' else row['metric']
            def values(method):
                return {i: [float(x[field]) for x in rows] for i, rows in grouped[method].items()}
            for key, value in paired_bootstrap(values(left), values(right)).items():
                compare(value, row[key], (domain, right, field, key))
    print('PASS: 5400 scored records, 30 main runs, 24 ablation runs, 24 paired intervals')


if __name__ == '__main__':
    main()

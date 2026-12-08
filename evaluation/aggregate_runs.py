"""Mean and sample standard deviation over the runs of one model.

Pass the summary.csv of each run (from evaluate_neptune.py, evaluate_cmil.py or
surface_metrics.py) of one model and one setting:

  python evaluation/aggregate_runs.py --metric F1 \
      eval/neptune/pact_uni/run{1,2,3}/tissue_footprint/summary.csv
"""
import argparse
import csv
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('summaries', nargs='+')
    parser.add_argument('--metric', default='F1', help='Column to aggregate (F1, Precision, Recall, HD95, MSD)')
    parser.add_argument('--output', help='Optional CSV to write')
    args = parser.parse_args()
    runs = []
    for path in args.summaries:
        with open(path, newline='') as stream:
            runs.append({row['Class']: float(row[args.metric]) for row in csv.DictReader(stream)})
    classes = [c for c in runs[0] if all(c in run for run in runs)]
    rows = []
    for name in classes:
        values = [run[name] for run in runs]
        sd = statistics.stdev(values) if len(values) > 1 else float('nan')
        rows.append(dict(Class=name, Runs=len(values), Mean=statistics.mean(values), SD=sd))
        print(f'{name:<24} {statistics.mean(values):.3f} ± {sd:.3f}  ({len(values)} runs)')
    if args.output:
        with open(args.output, 'w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()

"""Audit the shared coda identifiers in two published tables, preserving disagreements."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path


def index(path, key):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        indexed = {}
        for row in csv.DictReader(stream):
            value = row[key]
            if not value or value in indexed:
                raise ValueError(f'{path}: empty or duplicate {key}: {value}')
            indexed[value] = row
    return indexed


def audit(dominica, vowels, output):
    codas = index(dominica, 'codaNUM2018')
    annotated = index(vowels, 'codanum')
    with output.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['codanum', 'shared_id', 'duration_difference_s', 'type_agreement'])
        for key, row in annotated.items():
            match = codas.get(key)
            if match is None:
                writer.writerow([key, False, '', ''])
                continue
            diff = abs(Decimal(match['Duration']) - Decimal(row['Duration']))
            writer.writerow([key, True, diff, match['CodaType'] == row['codatype']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dominica', 'vowels', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.dominica, args.vowels, args.output)

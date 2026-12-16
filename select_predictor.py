#!/usr/bin/env python3
"""Combine top-ranked feature-selection frequencies from multiple strategies.

Example
-------
python select_predictor.py \
    --preselects both,left,right,mean,smaller,larger \
    --outfile selected_predictor.csv

For each strategy the output has three consecutive rows:
  1. predictor names (top 10 by descending Selected_folds)
  2. corresponding Selected_folds values
  3. corresponding Selection_percentage values (one decimal place)
The strategy name appears only on the first row of each group.
"""

import argparse
import csv
import os
import sys

COLUMNS = ("Predictor", "Selected_folds", "Selection_percentage")


def read_top_predictors(path, top_n):
    with open(path, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV file: {path}")
        missing = [column for column in COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing columns {missing} in {path}")
        records = []
        for line_number, row in enumerate(reader, start=2):
            try:
                folds = float(row["Selected_folds"])
            except (ValueError, TypeError) as error:
                raise ValueError(
                    f"Invalid Selected_folds on line {line_number} in {path}"
                ) from error
            records.append((folds, row))
    # Python's stable sort retains original CSV order for tied counts.
    records.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in records[:top_n]]


def main():
    parser = argparse.ArgumentParser(
        description="Arrange top selected predictors into a single comparison table."
    )
    parser.add_argument(
        "--preselects", required=True,
        help="Comma-separated strategies, e.g. both,left,right,mean,smaller,larger",
    )
    parser.add_argument(
        "--outfile", default="selected_predictor.csv",
        help="Output CSV filename (default: selected_predictor.csv)",
    )
    parser.add_argument("--input_dir", default="", help=".")
    parser.add_argument("--infile", default="feature_selection_frequency_overall.csv", help="Input CSV filename.")    
    args = parser.parse_args()
    preselects = [x.strip() for x in args.preselects.split(",") if x.strip()]
    if not preselects:
        parser.error("--preselects must contain at least one strategy")

    top_n = 10
    result = []
    for preselect in preselects:
        path = os.path.join(".", args.input_dir, preselect, args.infile)
        if not os.path.isfile(path):
            parser.error(f"Input file not found: {path}")
        try:
            rows = read_top_predictors(path, top_n)
        except (OSError, ValueError) as error:
            parser.error(str(error))

        def padded(column):
            return [row[column] for row in rows] + [""] * (top_n - len(rows))

        result.extend([
            [preselect, *padded("Predictor")],
            ["", *padded("Selected_folds")],
            ["", *[f"{float(value):.1f}" if value != "" else ""
                   for value in padded("Selection_percentage")]],
        ])

    with open(args.outfile, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["", *[f"Predictor_{i}" for i in range(1, top_n + 1)]])
        writer.writerows(result)
    print(f"Saved {args.outfile}: {len(preselects)} strategies, top {top_n} predictors each.")


if __name__ == "__main__":
    main()

"""Visible crops per jersey number in every split, and numbers missing from train or from NUMBERS."""
import csv
from collections import Counter

from src.constants import CROPS_DIR, NUMBERS, SPLITS

# split -> {jersey number: number of crops where it is visible}
visible_counts = {}
for split in SPLITS:
    counter = Counter()
    with open(CROPS_DIR / split / "labels.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["number_visible"] == "visible":
                counter[row["number"]] += 1
    visible_counts[split] = counter

all_numbers = set()
for counter in visible_counts.values():
    all_numbers.update(counter.keys())
all_numbers = sorted(all_numbers, key=int)

header = "number "
for split in SPLITS:
    header += f"{split:>8}"
print(header)
for number in all_numbers:
    line = f"#{number:<6}"
    for split in SPLITS:
        line += f"{visible_counts[split][number]:>8}"
    print(line)

missing_in_train = [number for number in all_numbers if visible_counts["train"][number] == 0]
missing_in_numbers = [number for number in all_numbers if number not in NUMBERS]
print("Not in train (model cannot learn them):", missing_in_train)
print("Not in NUMBERS (PlayerDataset raises ValueError):", missing_in_numbers)

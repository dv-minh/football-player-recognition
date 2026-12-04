import csv
from src.constants import CROPS_DIR, NUMBERS

def get_visible_numbers(split):
    with open(CROPS_DIR / split / "labels.csv", encoding="utf-8") as f:
        return [r["number"] for r in csv.DictReader(f) if r["number_visible"] == "visible"]

train_nums = set(get_visible_numbers("train"))
val_list = get_visible_numbers("val")
covered = sum(1 for n in val_list if n in train_nums)
print(f"Train has {len(train_nums)} unique numbers | Val: {covered}/{len(val_list)} ({covered/len(val_list):.1%}) images have a number seen in train")

all_nums = train_nums | set(val_list)
sorted_nums = sorted(all_nums, key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
missing_in_constants = [n for n in sorted_nums if n not in NUMBERS]

print(f"All unique jersey numbers ({len(sorted_nums)}): {sorted_nums}")
print(f"Min -> Max: {sorted_nums[0]} -> {sorted_nums[-1]}")
print(f"Numbers in the data but NOT in NUMBERS: {missing_in_constants}")
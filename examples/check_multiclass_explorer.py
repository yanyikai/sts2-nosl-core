"""Check the six-character offline explorer against its published paired CSV."""

import argparse
import csv
from itertools import combinations
import re
from html.parser import HTMLParser
import json
from pathlib import Path

from plot_multiclass_baselines import CHARACTER_NAMES
from summarize_instinct_multiclass import POLICIES, load_table


DOCS = Path(__file__).resolve().parents[1] / "docs"
PANEL_SIZE = 1000
DEATH_FIELDS = {"spirenet": "spireDeaths", "alphadefect": "alphaDeaths"}


class ExplorerResults(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks = []
        self.in_results = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id") == "results":
            if tag != "script" or attrs.get("type") != "application/json":
                raise ValueError("Expected #results to be an application/json script")
            self.in_results = True
            self.blocks.append([])

    def handle_data(self, data):
        if self.in_results:
            self.blocks[-1].append(data)

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_results = False


def csv_totals(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        contains_instinct = "instinct" in (csv.DictReader(stream).fieldnames or [])
    policies = POLICIES if contains_instinct else POLICIES[:2]
    table = load_table(path, policies)
    totals = {}
    order = ["spirenet", "alphadefect"] + (["instinct"] if contains_instinct else [])
    death_fields = {**DEATH_FIELDS, "instinct": "instinctDeaths"}
    for role in CHARACTER_NAMES:
        rows = [table[i, role] for i in range(PANEL_SIZE)]
        record = {}
        if contains_instinct:
            excluded = ("user_stopped", "not_started")
            record["excluded"] = [sum(row["instinct"] == status for row in rows) for status in excluded]
            rows = [row for row in rows if row["instinct"] not in excluded]
        for (left, right), field in zip(combinations(order, 2), ("pairs", "spireInstinct", "alphaInstinct")):
            pairs = [0, 0, 0, 0]
            for row in rows:
                slot = 2 * (row[left] != "win") + (row[right] != "win")
                pairs[slot] += 1
            record[field] = pairs
        for model in order:
            record[death_fields[model]] = [sum(row[model + "_death_act"] == str(act) for row in rows) for act in (1,2,3)]
        interruptions = [sum(row[model] not in ("win", "loss") for row in rows) for model in order]
        if contains_instinct or any(interruptions):
            record["interruptions"] = interruptions
        totals[role] = record
    return totals


def write_html(pairs, template, destination):
    expected = csv_totals(pairs)
    items = [dict(id=r, name=CHARACTER_NAMES[r], **expected[r]) for r in CHARACTER_NAMES]
    encoded = "[\n" + ",\n".join(" " + json.dumps(item, ensure_ascii=False, separators=(",", ":")) for item in items) + "\n]"
    before = template.read_text(encoding="utf-8")
    pattern = r'(<script type="application/json" id="results">)\s*.*?\s*(</script>)'
    after, count = re.subn(pattern, lambda m: m[1] + "\n" + encoded + "\n" + m[2], before, flags=re.S)
    if count != 1:
        raise ValueError("Expected exactly one data block in the HTML")
    # Read the same file end to end before updating the copy that readers open.
    if destination.exists() and destination.resolve() != template.resolve():
        raise FileExistsError(destination)
    check_data(expected, after)
    destination.write_text(after, encoding="utf-8", newline="\n")


def check_data(expected, html):
    parser = ExplorerResults()
    parser.feed(html)
    parser.close()
    if len(parser.blocks) != 1 or parser.in_results:
        raise ValueError("Expected one complete #results script in the explorer")
    records = json.loads("".join(parser.blocks[0]))
    if not isinstance(records, list):
        raise ValueError("Expected #results to contain a list of characters")
    seen = set()
    for record in records:
        role = record.get("id") if isinstance(record, dict) else None
        if not isinstance(role, str) or role not in expected or role in seen:
            raise ValueError(f"Unknown or duplicate character in the explorer: {role!r}")
        seen.add(role)
        if record.get("name") != CHARACTER_NAMES[role]:
            raise ValueError(f"{role}: expected character name {CHARACTER_NAMES[role]}")
        if set(record) != {"id", "name", *expected[role]}:
            raise ValueError(f"{role}: data fields differ from the input CSV")
        for field, counts in expected[role].items():
            actual = record.get(field)
            if actual != counts or any(type(value) is not int for value in actual):
                raise ValueError(f"{role} {field}: explorer {actual!r}, CSV {counts}")
    if seen != set(expected):
        raise ValueError(f"Missing characters in the explorer: {sorted(set(expected) - seen)}")
    return sum(sum(row["pairs"]) for row in expected.values())


def check(pairs, explorer):
    return check_data(csv_totals(pairs), explorer.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    current = DOCS / "multiclass-three-policy-pairs.csv"
    cli.add_argument("pairs", nargs="?", type=Path,
                     default=current if current.exists() else DOCS / "multiclass-baseline-pairs.csv")
    cli.add_argument("explorer", nargs="?", type=Path, default=DOCS / "multiclass-explorer.html")
    cli.add_argument("--write-html", type=Path, help="Inject CSV totals into a new or the selected HTML file")
    args = cli.parse_args()
    try:
        if args.write_html:
            write_html(args.pairs, args.explorer, args.write_html)
        count = check(args.pairs, args.write_html or args.explorer)
    except (ValueError, OSError, csv.Error) as error:
        cli.exit(1, f"{error}\n")
    print(f"Matched {count:,} paired results across {len(CHARACTER_NAMES)} characters.")

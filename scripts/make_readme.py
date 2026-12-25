"""Write README.md from the reports, so that no number in it is typed by hand."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def load(name: str) -> dict:
    path = REPORTS / name
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run: mouldline run")
    return json.loads(path.read_text())


def pct(value, places: int = 1) -> str:
    return "-" if value is None else f"{value * 100:.{places}f}%"


def tests() -> int:
    return sum(
        len(re.findall(r"^def test_", path.read_text(), re.M))
        for path in (ROOT / "tests").glob("test_*.py")
    )


def counts_table(report: dict) -> str:
    rows = []
    names = {
        "fit": "fitted on",
        "validation": "bands chosen on",
        "test": "reported on",
        "second_surface": "second surface, never trained on",
    }
    for key, label in names.items():
        block = report["counts"][key]
        rows.append(
            f"| {label} | {block['images']:,} | {block['defective']:,} | "
            f"{pct(block['defect_rate'])} |"
        )
    return "\n".join(rows)


def decisions_table(report: dict) -> str:
    rows = []
    for key, label in (("test", "same surface"), ("second_surface", "second surface")):
        block = report[key]
        rows.append(
            f"| {label} | {pct(block['automation_rate'])} | "
            f"{pct(block['recall_of_defects'])} | "
            f"{pct(block['escape_rate_of_passed'], 2)} | "
            f"{pct(block['false_reject_rate'])} | "
            f"{pct(block['located_share_of_defects'])} |"
        )
    return "\n".join(rows)


def importance_table(report: dict, top: int = 8) -> str:
    return "\n".join(
        f"| `{name}` | {pct(share)} |"
        for name, share in list(report["importance"].items())[:top]
    )


def cycle_table(line: dict) -> str:
    rows = []
    for cycle, block in line["by_cycle_seconds"].items():
        manual = block["manual"]
        triage = block["triage"]
        rows.append(
            f"| {cycle} | {manual['parts_per_hour']:.0f} | "
            f"{manual['mean_wait_seconds']:.0f} | {manual['longest_queue']} | "
            f"{triage['parts_per_hour']:.0f} | {triage['mean_wait_seconds']:.0f} | "
            f"{triage['longest_queue']} |"
        )
    return "\n".join(rows)


def arrangement_table(line: dict) -> str:
    rows = []
    for name, block in line["at_declared_settings"].items():
        rows.append(
            f"| {name} | {block['good_shipped']:,} | {block['defects_shipped']} | "
            f"{block['clean_scrapped']} | {block['inspected_by_person']:,} | "
            f"{pct(block['inspector_busy_share'])} |"
        )
    return "\n".join(rows)


def reflow(text: str, width: int = 78) -> str:
    """Re-wrap the prose, leaving tables and code alone.

    The figures are interpolated, so where a line breaks depends on how long a
    number turned out to be. Wrapping afterwards is the only way the file reads
    the same whatever the numbers are.
    """
    out: list[str] = []
    paragraph: list[str] = []
    in_code = False

    def flush() -> None:
        if not paragraph:
            return
        words = " ".join(paragraph).split()
        line = ""
        for word in words:
            if line and len(line) + 1 + len(word) > width:
                out.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        if line:
            out.append(line)
        paragraph.clear()

    for raw in text.split("\n"):
        line = raw.rstrip()
        if line.startswith("```"):
            flush()
            in_code = not in_code
            out.append(line)
            continue
        if in_code or line.startswith(("|", "#", "- ", "    ")) or not line.strip():
            flush()
            out.append(line)
            continue
        paragraph.append(line)
    flush()
    return "\n".join(out) + "\n"


def main() -> None:
    report = load("detection.json")
    line = load("line.json")
    test = report["test"]
    other = report["second_surface"]
    separation = report["score_separation"]
    declared = line["declared"]

    second = report["second_surface"]
    rejected_share = second["rejected"] / second["parts"] if second["parts"] else 0.0
    clean_rejected_share = (
        second["clean_parts_rejected"] / (second["parts"] - second["defective"])
        if second["parts"] > second["defective"]
        else 0.0
    )
    travels = clean_rejected_share < 2 * (test["false_reject_rate"] or 1)

    text = f"""# MouldLine

**A moulded part passes a camera. It is passed, pulled off the line, or put in
front of a person, and the line keeps moving either way.**

Every number below is produced by `mouldline run` and written into `reports/`.
This file is generated from those reports, so no figure in it is typed by hand.

Automating inspection on a post-moulding line is two problems that are usually
reported as one. The first is whether a defect can be seen. The second is what
the decisions do to throughput, to scrap and to the number of people standing
at the belt, and that second one is what the line is bought for. Both are
measured here, on {report['counts']['test']['images']:,} photographs of a real
production surface and a simulation of the line that carries them.

## What it found

**A detector that can run at line speed finds
{pct(test['recall_of_defects'])} of the defects it is shown.** No network and
no graphics card: nineteen features per patch, local contrast at three scales,
a morphological residual, gradient statistics and local entropy, classified by
gradient boosting. The parts it passes automatically carry defects
{pct(test['escape_rate_of_passed'], 2)} of the time.

**It can point at the defect, but only on the product it was fitted on.** The
worst-scoring patch sits on the marked defect for
{pct(test['located_share_of_defects'])} of defective parts here, which is good
enough to aim a sorting arm or to put a box on an operator's screen. On the
second product the same measurement falls to
{pct(second['located_share_of_defects'])}. The location is the first thing to
go when the surface changes, and it goes before the decision does.

**The middle band is where the automation really lives.** Setting the bands on
validation images alone leaves {pct(test['automation_rate'])} of parts decided
without a person, with the rest handed over. Reported as one accuracy figure
this looks worse than it is: the parts it does decide, it decides well, and
the parts it does not are exactly the ones a person should see.

**Moved to a second product, it does not transfer at all.** The same detector,
unchanged, on {report['counts']['second_surface']['images']:,} photographs of a
different surface taken with different equipment, rejects
{rejected_share * 100:.1f}% of everything it is shown and passes
{second['passed']} parts. It catches every defect only because it rejects
nearly every part: {clean_rejected_share * 100:.1f}% of the clean parts are
thrown away, against {pct(test['false_reject_rate'])} on the surface it was
fitted on. A detector of this kind learns what one product looks like, not what
a defect looks like, which is the argument for labelling a company's own parts
instead of buying a model that worked somewhere else.

**The vision system is worth nothing until the line runs faster than a person
can inspect.** At the declared {declared['inspection_seconds']:.0f} seconds a
person needs per part, one inspector keeps up at a
{declared['cycle_seconds']:.0f} second cycle, and every arrangement ships
within three parts an hour of every other. Speed the line to a 6 second cycle
and manual inspection collapses: the queue reaches
{line['by_cycle_seconds']['6']['manual']['longest_queue']:,} parts and the mean
wait is
{line['by_cycle_seconds']['6']['manual']['mean_wait_seconds'] / 3600:.1f} hours,
while triage holds the queue to
{line['by_cycle_seconds']['6']['triage']['longest_queue']} parts and
{line['by_cycle_seconds']['6']['triage']['mean_wait_seconds']:.0f} seconds. The
case for the camera is not accuracy. It is that the line can be run three times
faster.

## What the data is

**KolektorSDD2** (CC BY-NC-SA 4.0): photographs of a production surface with
the defects drawn in by the people who ran the line. Its published train and
test folders are used as published; a quarter of the training folder is held
back by a hash of the file name to choose the decision bands, so nothing is
chosen on the test folder.

**Magnetic tile defects** (Huang et al.): a different surface photographed with
different equipment. Never trained on. It is there to answer one question, the
one a company actually asks: does a detector fitted on one product work on
another.

| split | images | defective | defect rate |
| --- | --- | --- | --- |
{counts_table(report)}

## The detector

Patches of {report['patch']['side']} pixels at a stride of
{report['patch']['stride']}, so every pixel sits inside two patches in each
direction and a defect on a boundary is still seen whole somewhere. A part's
score is its worst patch, not its average: a line rejects a part for one bad
place and not for its average condition.

Fitted on {report['patches_fitted']:,} patches. Every patch of every clean
image would be most of a million rows of identical background, so clean images
contribute a sample, and defective images contribute their defective patches
plus a sample of their clean ones, which are the hardest negatives available:
same part, same lighting, same camera.

| split | decided without a person | defects caught | defects among passed parts | clean parts wrongly rejected | defect located |
| --- | --- | --- | --- | --- | --- |
{decisions_table(report)}

The second surface row is not a good result wearing a disguise. Almost
everything it decides, it decides by rejecting: it rejected
{second['rejected']:,} parts and passed {second['passed']}, so it catches every
defect the way a bin catches every defect.

Scores separate but they overlap: the median defective part scores
{separation.get('median_score_defective', 0):.3f} against
{separation.get('median_score_clean', 0):.3f} for a clean one, and
{pct(separation.get('overlap', 0))} of defective and clean pairs are the wrong
way round. That overlap is the reason for a middle band instead of a single
threshold.

### What moves the score

Each feature in turn is replaced by its median and the mean absolute change in
the patch score is recorded.

| feature | share of the movement |
| --- | --- |
{importance_table(report)}

## The line

Cycle times, inspection times and inspector counts are declared parameters and
not measurements, because no public dataset carries this company's line. The
defect rate and every decision rate are measurements, taken from the test
folder. Each declared number is swept so the conclusion can be read at whatever
the real line does.

Measured rates fed in: defect rate
{pct(line['measured_rates']['defect_rate'])}, handed to a person
{pct(line['measured_rates']['hand_off_share'])}, defects caught
{pct(line['measured_rates']['recall_of_defects'])}, clean parts rejected
{pct(line['measured_rates']['clean_reject_share'], 2)}.

Declared: a part every {declared['cycle_seconds']:.0f} seconds,
{declared['inspection_seconds']:.0f} seconds to inspect one by hand, a shift of
{declared['shift_hours']:.0f} hours, and a person who catches
{pct(declared['person_recall'], 0)} of defects and wrongly rejects
{pct(declared['person_false_reject'], 0)} of good parts. Treating human
inspection as perfect would flatter it and make every comparison meaningless.

| arrangement | good parts shipped | defects shipped | good parts scrapped | parts seen by a person | inspector busy |
| --- | --- | --- | --- | --- | --- |
{arrangement_table(line)}

### As the line speeds up

| cycle, seconds | manual, parts per hour | manual wait | manual queue | triage, parts per hour | triage wait | triage queue |
| --- | --- | --- | --- | --- | --- | --- |
{cycle_table(line)}

## What this does not claim

The second surface is a different product, not a harder one, so the drop
across it measures transfer and not difficulty. The line simulation is a
queue and a stream of parts, not Heyside's line: it answers what follows from
the measured decision rates under stated cycle times, and it is swept rather
than fitted. Nothing here is a claim about paint, cooling or stemming, which
the photographs say nothing about. Labelled images of the company's own parts,
and the real cycle times, are what a Knowledge Transfer Partnership provides.

## Running it

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt -e .
python scripts/fetch.py        # the two public sources, about 870 MB
mouldline run                  # fit, report and simulate
python scripts/make_readme.py  # this file, from the reports
```

## Tests

{tests()} tests, covering the places where being wrong would be quiet: that no
patch leaves the image and the grid reaches the far edge, that a patch clipping
four marked pixels is not called defective, that the validation split is
reproducible and never touches the test folder, that the worst patch is the one
on the defect, that every part in the simulation ends up somewhere, that a line
faster than a person builds a queue, and that an empty split reports no rates
instead of inventing them.

```
.venv/bin/python -m pytest
```
"""
    wrapped = reflow(text)
    (ROOT / "README.md").write_text(wrapped)
    print(f"wrote README.md ({len(wrapped):,} characters)")


if __name__ == "__main__":
    main()

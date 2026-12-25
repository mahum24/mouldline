# MouldLine

**A moulded part passes a camera. It is passed, pulled off the line, or put in
front of a person, and the line keeps moving either way.**

Every number below is produced by `mouldline run` and written into `reports/`.
This file is generated from those reports, so no figure in it is typed by
hand.

Automating inspection on a post-moulding line is two problems that are usually
reported as one. The first is whether a defect can be seen. The second is what
the decisions do to throughput, to scrap and to the number of people standing
at the belt, and that second one is what the line is bought for. Both are
measured here, on 1,004 photographs of a real production surface and a
simulation of the line that carries them.

## What it found

**A detector that can run at line speed finds 98.2% of the defects it is
shown.** No network and no graphics card: nineteen features per patch, local
contrast at three scales, a morphological residual, gradient statistics and
local entropy, classified by gradient boosting. The parts it passes
automatically carry defects 0.49% of the time.

**It can point at the defect, but only on the product it was fitted on.** The
worst-scoring patch sits on the marked defect for 93.6% of defective parts
here, which is good enough to aim a sorting arm or to put a box on an
operator's screen. On the second product the same measurement falls to 30.6%.
The location is the first thing to go when the surface changes, and it goes
before the decision does.

**The middle band is where the automation really lives.** Setting the bands on
validation images alone leaves 50.8% of parts decided without a person, with
the rest handed over. Reported as one accuracy figure this looks worse than it
is: the parts it does decide, it decides well, and the parts it does not are
exactly the ones a person should see.

**Moved to a second product, it does not transfer at all.** The same detector,
unchanged, on 1,344 photographs of a different surface taken with different
equipment, rejects 99.7% of everything it is shown and passes 0 parts. It
catches every defect only because it rejects nearly every part: 99.6% of the
clean parts are thrown away, against 21.2% on the surface it was fitted on. A
detector of this kind learns what one product looks like, not what a defect
looks like, which is the argument for labelling a company's own parts instead
of buying a model that worked somewhere else.

**The vision system is worth nothing until the line runs faster than a person
can inspect.** At the declared 12 seconds a person needs per part, one
inspector keeps up at a 20 second cycle, and every arrangement ships within
three parts an hour of every other. Speed the line to a 6 second cycle and
manual inspection collapses: the queue reaches 2,399 parts and the mean wait
is 4.0 hours, while triage holds the queue to 28 parts and 108 seconds. The
case for the camera is not accuracy. It is that the line can be run three
times faster.

## What the data is

**KolektorSDD2** (CC BY-NC-SA 4.0): photographs of a production surface with
the defects drawn in by the people who ran the line. Its published train and
test folders are used as published; a quarter of the training folder is held
back by a hash of the file name to choose the decision bands, so nothing is
chosen on the test folder.

**Magnetic tile defects** (Huang et al.): a different surface photographed
with different equipment. Never trained on. It is there to answer one
question, the one a company actually asks: does a detector fitted on one
product work on another.

| split | images | defective | defect rate |
| --- | --- | --- | --- |
| fitted on | 1,733 | 190 | 11.0% |
| bands chosen on | 598 | 56 | 9.4% |
| reported on | 1,004 | 110 | 11.0% |
| second surface, never trained on | 1,344 | 392 | 29.2% |

## The detector

Patches of 64 pixels at a stride of 32, so every pixel sits inside two patches
in each direction and a defect on a boundary is still seen whole somewhere. A
part's score is its worst patch, not its average: a line rejects a part for
one bad place and not for its average condition.

Fitted on 13,392 patches. Every patch of every clean image would be most of a
million rows of identical background, so clean images contribute a sample, and
defective images contribute their defective patches plus a sample of their
clean ones, which are the hardest negatives available: same part, same
lighting, same camera.

| split | decided without a person | defects caught | defects among passed parts | clean parts wrongly rejected | defect located |
| --- | --- | --- | --- | --- | --- |
| same surface | 50.8% | 98.2% | 0.49% | 21.2% | 93.6% |
| second surface | 99.7% | 100.0% | - | 70.8% | 30.6% |

The second surface row is not a good result wearing a disguise. Almost
everything it decides, it decides by rejecting: it rejected 1,340 parts and
passed 0, so it catches every defect the way a bin catches every defect.

Scores separate but they overlap: the median defective part scores 1.000
against 0.538 for a clean one, and 5.0% of defective and clean pairs are the
wrong way round. That overlap is the reason for a middle band instead of a
single threshold.

### What moves the score

Each feature in turn is replaced by its median and the mean absolute change in
the patch score is recorded.

| feature | share of the movement |
| --- | --- |
| `grad_mean` | 13.6% |
| `std` | 12.3% |
| `range` | 9.9% |
| `contrast_3` | 8.2% |
| `row_position` | 7.3% |
| `grad_p99` | 7.0% |
| `contrast_9` | 6.2% |
| `col_position` | 4.1% |

## The line

Cycle times, inspection times and inspector counts are declared parameters and
not measurements, because no public dataset carries this company's line. The
defect rate and every decision rate are measurements, taken from the test
folder. Each declared number is swept so the conclusion can be read at
whatever the real line does.

Measured rates fed in: defect rate 11.0%, handed to a person 49.2%, defects
caught 98.2%, clean parts rejected 2.35%.

Declared: a part every 20 seconds, 12 seconds to inspect one by hand, a shift
of 8 hours, and a person who catches 95% of defects and wrongly rejects 1% of
good parts. Treating human inspection as perfect would flatter it and make
every comparison meaningless.

| arrangement | good parts shipped | defects shipped | good parts scrapped | parts seen by a person | inspector busy |
| --- | --- | --- | --- | --- | --- |
| manual | 1,271 | 4 | 16 | 1,440 | 60.0% |
| automatic | 1,249 | 1 | 38 | 0 | 0.0% |
| triage | 1,267 | 4 | 20 | 752 | 31.4% |

### As the line speeds up

| cycle, seconds | manual, parts per hour | manual wait | manual queue | triage, parts per hour | triage wait | triage queue |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 529 | 14397 | 2399 | 523 | 108 | 28 |
| 8 | 397 | 7198 | 1199 | 394 | 6 | 3 |
| 10 | 316 | 2879 | 479 | 315 | 2 | 1 |
| 12 | 264 | 0 | 0 | 262 | 0 | 0 |
| 15 | 212 | 0 | 0 | 211 | 0 | 0 |
| 20 | 159 | 0 | 0 | 158 | 0 | 0 |
| 30 | 107 | 0 | 0 | 106 | 0 | 0 |

## What this does not claim

The second surface is a different product, not a harder one, so the drop
across it measures transfer and not difficulty. The line simulation is a queue
and a stream of parts, not Heyside's line: it answers what follows from the
measured decision rates under stated cycle times, and it is swept rather than
fitted. Nothing here is a claim about paint, cooling or stemming, which the
photographs say nothing about. Labelled images of the company's own parts, and
the real cycle times, are what a Knowledge Transfer Partnership provides.

## Running it

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt -e .
python scripts/fetch.py        # the two public sources, about 870 MB
mouldline run                  # fit, report and simulate
python scripts/make_readme.py  # this file, from the reports
```

## Tests

31 tests, covering the places where being wrong would be quiet: that no patch
leaves the image and the grid reaches the far edge, that a patch clipping four
marked pixels is not called defective, that the validation split is
reproducible and never touches the test folder, that the worst patch is the
one on the defect, that every part in the simulation ends up somewhere, that a
line faster than a person builds a queue, and that an empty split reports no
rates instead of inventing them.

```
.venv/bin/python -m pytest
```


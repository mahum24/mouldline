"""What the decisions do to the line, which is the part the business pays for.

A detector's accuracy is not the deliverable. The deliverable is parts per
hour of good product, with fewer people standing at the belt and no more
defects reaching the customer than before. Those are different numbers and
they move in different directions, so they are simulated here instead of
being asserted.

The line is the one in the advert: parts leave the moulding machine on a fixed
cycle, then pass painting, cooling, stemming and sorting. Inspection sits
before sorting. Three arrangements are compared on the same stream of parts:

  manual    every part is looked at by a person, which is today
  automatic the detector decides every part, with no middle band
  triage    the detector passes and rejects what it is sure of and sends the
            rest to a person

Cycle times and inspector counts are declared parameters, not measurements,
because no public dataset carries Heyside's line. The defect rate and the
decision rates are measurements, taken from the test folder. Every declared
number is swept, so the conclusion can be read at whatever the real line does.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np

#: Seconds between parts leaving the moulding machine.
CYCLE_SECONDS = 20.0

#: Seconds a person needs to look at one part and decide.
INSPECTION_SECONDS = 12.0

#: Hours simulated.
SHIFT_HOURS = 8.0

#: What a person at the belt actually does. Treating human inspection as
#: perfect would flatter it and make every comparison meaningless, so these
#: are declared, visible, and swept with everything else.
PERSON_RECALL = 0.95
PERSON_FALSE_REJECT = 0.01


@dataclass
class Outcome:
    arrangement: str
    parts: int
    good_shipped: int
    defects_shipped: int
    clean_scrapped: int
    inspected_by_person: int
    inspector_busy_share: float
    longest_queue: int
    mean_wait_seconds: float
    parts_per_hour: float

    def as_dict(self) -> dict:
        return {
            "arrangement": self.arrangement,
            "parts": self.parts,
            "good_shipped": self.good_shipped,
            "defects_shipped": self.defects_shipped,
            "clean_scrapped": self.clean_scrapped,
            "inspected_by_person": self.inspected_by_person,
            "inspector_busy_share": round(self.inspector_busy_share, 4),
            "longest_queue": self.longest_queue,
            "mean_wait_seconds": round(self.mean_wait_seconds, 1),
            "parts_per_hour": round(self.parts_per_hour, 2),
        }


def _queue(arrivals: list[float], service: float, servers: int) -> tuple[float, int, float]:
    """A first in, first out queue with fixed service time and a few servers.

    Returns the share of the shift the servers were busy, the longest the
    queue ever got, and the mean wait. Written out instead of taken from a
    library so the assumptions stay visible: service is deterministic,
    arrivals are whatever the line delivered, and nobody gives up and leaves.
    """
    if not arrivals:
        return 0.0, 0, 0.0
    free_at = [0.0] * max(servers, 1)
    starts: list[float] = []
    waits: list[float] = []
    longest = 0
    for arrival in arrivals:
        server = int(np.argmin(free_at))
        start = max(arrival, free_at[server])
        waits.append(start - arrival)
        free_at[server] = start + service
        # Jobs that arrived earlier and had not started by now are queueing.
        waiting = len(starts) - bisect.bisect_right(starts, arrival)
        longest = max(longest, waiting)
        starts.append(start)
    span = max(max(free_at), arrivals[-1]) or 1.0
    busy = len(arrivals) * service
    return busy / (span * max(servers, 1)), longest, float(np.mean(waits))


def simulate(
    arrangement: str,
    rates: dict,
    cycle_seconds: float = CYCLE_SECONDS,
    inspection_seconds: float = INSPECTION_SECONDS,
    shift_hours: float = SHIFT_HOURS,
    inspectors: int = 1,
    person_recall: float = PERSON_RECALL,
    person_false_reject: float = PERSON_FALSE_REJECT,
    seed: int = 0,
) -> Outcome:
    """Run one arrangement over one shift.

    `rates` carries the measured shares: how often a part is defective, and
    for the detector, how often each call is made and how often it is wrong.
    """
    rng = np.random.default_rng(seed)
    parts = int(shift_hours * 3600 / cycle_seconds)
    arrivals = np.arange(parts) * cycle_seconds
    defective = rng.random(parts) < rates["defect_rate"]

    to_person: list[float] = []
    good = defects_out = scrapped = 0

    def by_person(is_bad: bool) -> None:
        """What happens once a person has the part in their hand."""
        nonlocal good, defects_out, scrapped
        if is_bad:
            if rng.random() >= person_recall:
                defects_out += 1
        elif rng.random() < person_false_reject:
            scrapped += 1
        else:
            good += 1

    for index in range(parts):
        is_bad = bool(defective[index])
        if arrangement == "manual":
            to_person.append(float(arrivals[index]))
            by_person(is_bad)
            continue
        if arrangement == "triage" and rng.random() < rates["hand_off_share"]:
            to_person.append(float(arrivals[index]))
            by_person(is_bad)
            continue
        if is_bad:
            if rng.random() >= rates["recall_of_defects"]:
                defects_out += 1
        elif rng.random() < rates["clean_reject_share"]:
            scrapped += 1
        else:
            good += 1

    busy, longest, wait = _queue(to_person, inspection_seconds, inspectors)
    return Outcome(
        arrangement=arrangement,
        parts=parts,
        good_shipped=good,
        defects_shipped=defects_out,
        clean_scrapped=scrapped,
        inspected_by_person=len(to_person),
        inspector_busy_share=busy,
        longest_queue=longest,
        mean_wait_seconds=wait,
        parts_per_hour=good / shift_hours,
    )


def rates_from(summary: dict, defect_rate: float) -> dict:
    """Turn the measured decisions into the shares the simulation needs."""
    parts = summary["parts"]
    rejected = summary["rejected"] or 0
    return {
        "defect_rate": defect_rate,
        "hand_off_share": summary["handed_off"] / parts if parts else 0.0,
        "recall_of_defects": summary["recall_of_defects"] or 0.0,
        "clean_reject_share": (
            summary["clean_parts_rejected"] / (parts - summary["defective"])
            if parts - summary["defective"]
            else 0.0
        ),
    }

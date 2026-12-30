"""Cost rules for the pen cell: rework or scrap, and when to trust a "good".

Run:   python cost_rule.py

Edit the numbers in COSTS (US dollars). The pen price and cap fitting
time are real; the rest are estimates.
"""

import csv
from dataclasses import dataclass, replace
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent / "inspections.csv"


@dataclass(frozen=True)
class Costs:
    pen_value: float        # what a good pen is worth
    cap_cost: float         # one replacement cap
    labour_per_hour: float
    rework_seconds: float   # time to fit a cap
    check_seconds: float    # time to look at a pen once
    rework_success: float   # chance the pen is good after rework, 0 to 1
    scrap_cost: float       # cost of throwing one pen away
    escape_cost: float      # total loss if a pen with no cap reaches a customer

    def labour(self, seconds):
        return self.labour_per_hour * seconds / 3600

    @property
    def check_cost(self):
        return self.labour(self.check_seconds)

    @property
    def rework_cost(self):
        """Cap, fitting time, and one check afterwards."""
        return self.cap_cost + self.labour(self.rework_seconds) + self.check_cost


COSTS = Costs(
    # Retail price of one uniball Vision, unibrands.co, 30 Dec 2026.
    # A factory would use its own, lower, value per pen.
    pen_value=2.59,
    # Measured by hand: 5 caps in 10 seconds.
    rework_seconds=2,
    # Everything below is an estimate.
    cap_cost=0.10,
    labour_per_hour=20.00,
    check_seconds=5,
    rework_success=0.95,
    scrap_cost=0.02,
    escape_cost=3.00,
)


# --- Rule 1: rework or scrap? ------------------------------------------------

def rework_value(c):
    """Average result of one rework: a good pen, or scrap if it fails."""
    p = c.rework_success
    return p * c.pen_value - (1 - p) * c.scrap_cost - c.rework_cost


def scrap_value(c):
    return -c.scrap_cost


def break_even_success(c):
    """Rework pays only if its success rate is above this.

    Setting rework_value equal to scrap_value and solving for p gives
    p = rework_cost / (pen_value + scrap_cost).
    """
    return c.rework_cost / (c.pen_value + c.scrap_cost)


def max_cap_cost(c):
    """The most a cap can cost before scrapping becomes the better choice."""
    other_costs = c.rework_cost - c.cap_cost
    return c.rework_success * (c.pen_value + c.scrap_cost) - other_costs


def rework_or_scrap(c):
    return "rework" if rework_value(c) > scrap_value(c) else "scrap"


# --- Rule 2: how sure must the model be before a pen passes? -----------------

def max_no_cap_risk(c):
    """Highest chance of a missing cap at which passing is still cheaper.

    A check costs the same whether or not the cap is missing. If it is missing,
    checking avoids the escape and gains the value of fixing (or scrapping) it.
    Passing is cheaper while  risk * saved_by_catching < check_cost.
    """
    saved_by_catching = c.escape_cost + max(rework_value(c), scrap_value(c))
    return min(1.0, c.check_cost / saved_by_catching)


def report(c):
    print("RULE 1: rework or scrap a pen with no cap")
    print(f"  Cost of one rework:        {c.rework_cost:.2f}")
    print(f"  Average value if reworked: {rework_value(c):+.2f}")
    print(f"  Average value if scrapped: {scrap_value(c):+.2f}")
    print(f"  Rework must succeed at least {break_even_success(c):.0%} of the time "
          f"(assumed: {c.rework_success:.0%})")
    print(f"  Rework pays only while a cap costs less than {max_cap_cost(c):.2f} "
          f"(assumed: {c.cap_cost:.2f})")
    print(f"  Decision: {rework_or_scrap(c).upper()}")

    print("\n  If the pen were worth:")
    for value in (0.10, 0.20, 0.30, 0.50, 1.00, 2.59):
        print(f"    {value:.2f} -> {rework_or_scrap(replace(c, pen_value=value))}")

    needed = 1 - max_no_cap_risk(c)
    print("\nRULE 2: when to trust the model's \"good\"")
    print(f"  Pass a pen only if the model is at least {needed:.1%} sure it is good.")
    print("  Otherwise look at it by hand.")
    return needed


def try_on_log(needed):
    if not LOG_PATH.exists():
        return
    with open(LOG_PATH, newline="") as f:
        passed = [r for r in csv.DictReader(f) if r["model_label"] == "good"]
    held = [r for r in passed if float(r["confidence"]) < needed]
    caught = sum(r["my_label"] != "good" for r in held)
    missed = sum(r["my_label"] != "good" for r in passed) - caught
    print(f"\nRule 2 on inspections.csv ({len(passed)} pens the model called good)")
    print(f"  Held for a check: {len(held)}   real defects among them: {caught}")
    print(f"  Defects still passed: {missed}")


if __name__ == "__main__":
    print("US dollars. Real pen price and fitting time; the rest are estimates.\n")
    try_on_log(report(COSTS))

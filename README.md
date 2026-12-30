# Pen inspection cell

A camera looks at a pen, a small image model decides whether its cap is
missing, and a cost rule decides what to do about it.

This is a small-scale experiment. It simulates, on a tabletop, a quality
inspection step that could run in a larger production environment: inspect each
item, sort it into pass, rework or scrap, record the decision, and weigh the
cost of mistakes. Pens stand in for the product. A real line would also need
fixed lighting and positioning, far more test data, and automatic handling at
production speed.

| `good` → pass | `no_cap` → rework: "Add cap" |
|---|---|
| ![Pen with its cap on](docs/good.jpg) | ![Pen with no cap](docs/no_cap.jpg) |

**Status:** the camera, model, inspection log and cost rule work. Sorting is
done by hand from on-screen instructions. An Arduino and servo come next.

## How it works

1. An iPhone above the table sends live video to a Python script.
2. I place a pen and give **my** label first, so the model can't sway me.
3. The model (Teachable Machine, exported to Keras) gives its label and confidence.
4. A cost rule picks the bin: pass, rework, or check by hand if the model says
   `good` but isn't sure enough.
5. The decision goes through one function, `send_to_bin()`. It prints for now
   and will drive the Arduino later.
6. The result is logged to a CSV and the photo is saved.

## Results

| | v3 | v4 | v5 |
|---|---|---|---|
| Test photos, 2 pens kept out of training | 14/20 | 14/20 | **20/20** |
| Two unfamiliar black pens | 11/19 | 10/19 | **18/19** |
| Test photos whose answer changes when turned | 10/20 | 12/20 | **3/20** |

**What made the difference:** v4 had more photos than v3 but scored the same.
Turning a photo changes nothing about the cap, yet v4 often changed its answer.
Training on every photo at four angles fixed most of that.

In the first live inspections, v5 matched my label 17 times out of 18. The one
mistake was the costly kind: a pen with no cap was passed. That is what the
second cost rule below is for.

## The cost maths

Amounts are in US dollars. The pen price is real: the
[uniball Vision](https://www.unibrands.co/products/vision-rollerball-pens),
which most of my pens are like, sold for \$2.59 on 30 December 2026. That is a
shop price, so a factory would use its own, lower, value. The time to fit a cap
is measured: 5 caps by hand in 10 seconds. **The other numbers are estimates.**

| Symbol | Meaning | Value |
|---|---|---|
| $V$ | value of a good pen (real price) | 2.59 |
| $c$ | one replacement cap | 0.10 |
| $w$ | labour per hour | 20.00 |
| $t_f$ | seconds to fit a cap (measured) | 2 |
| $t_h$ | seconds to check a pen | 5 |
| $p$ | chance that rework succeeds | 0.95 |
| $D$ | cost of scrapping a pen | 0.02 |
| $E$ | total loss if a pen with no cap reaches a customer | 3.00 |

### Rule 1: rework or scrap?

One check costs $h$, and one rework costs $C$ (a cap, the fitting time and a
check afterwards):

```math
h = \frac{w \, t_h}{3600} \approx 0.028
\qquad
C = c + \frac{w \, t_f}{3600} + h \approx 0.139
```

Rework gives a good pen with probability $p$, and a scrapped one otherwise. Its
average value is:

```math
R = pV - (1-p)D - C \approx 2.32
```

Scrapping is worth $-D$. Rework is better when $R > -D$, which simplifies to:

```math
p > \frac{C}{V + D} \approx 0.05
```

So with these numbers, rework pays off if it succeeds more than about 5% of
the time. For a pen worth about 0.12 or less, scrapping wins.

The cap matters more. Rework only pays while a cap costs less than about 2.44,
so buying a whole new pen just to take its cap would be worse than scrapping.

### Rule 2: how sure must the model be to pass a pen?

Let $q$ be the chance that a pen the model calls good really has no cap.

- **Checking** a pen costs $h$ every time.
- **Passing** it without a check costs nothing if it is good. If it has no cap,
  I lose $E$ and also miss the value of fixing it, $R$ (or $-D$, if scrapping
  is better).

Passing is cheaper only while the average loss from passing is below the cost
of a check, $q \, (E + \max(R,\,-D)) < h$. So $q$ must stay below:

```math
q^{*} = \frac{h}{E + \max(R,\,-D)} \approx 0.0052
```

So a pen should pass only when the model is at least $1 - q^{*} \approx 99.5\%$
sure, and otherwise be checked by hand. On my first 18 inspections this would
have held one pen, and it was the one the model got wrong.

This treats the model's confidence as a true probability, which it is not.
Testing that needs many more logged inspections.

`inspect_pens.py` uses this rule: below the limit it shows `CHECK BY HAND`
instead of `PASS`. The limit is calculated from the costs, so changing a cost
changes the limit. The catch is extra checks: 2 of the 10 capped test photos
fall below it, even though the model got them right.

## Run it

You need Python 3.11, because Teachable Machine exports an older Keras format.

```bash
python -m pip install -r requirements.txt
python cost_rule.py                  # the cost maths, no camera needed
python inspect_pens.py --camera 0    # inspect pens; try 1 for another camera
```

While inspecting:

| Key | Use it when |
|---|---|
| P | you put down a different pen: type its ID |
| Space | you want to inspect the pen, or take another photo of it |
| R | you have just reworked this pen, before inspecting it again |
| N | the same pen now stands in for a new item, e.g. you took its cap off |

Each row in `inspections.csv` has a `unit_id` (the item being made) and a
`rework_number` (how many times that item has been reworked). `attempt` only
counts photos of a pen, so it must not be used to measure rework success.
The first 18 rows were logged before these columns existed and leave them blank.

| File | Purpose |
|---|---|
| `inspect_pens.py` | inspect a pen, choose a bin, log the result |
| `cost_rule.py` | the two cost rules above |
| `live_label.py` | collect and label training photos |
| `make_rotated.py` | copy each training photo at four angles |
| `models/v5/` | the current model |
| `process_log.txt` | the full story, including what went wrong |

The training and test photos are not included.

## Limits

- The test set is small, and I used it while finding the angle problem, so
  20/20 is not a final accuracy figure.
- At least one of the pens in the 18 live inspections was probably in the
  training photos.
- With only two classes, the model must answer `good` or `no_cap`, even for an
  empty table.

## Next

- Measure accuracy on pens the model has never seen
- Replace the remaining cost estimates with measured ones
- Add the classes `empty`, `cap_wrong_end`, `wrong_cap` and `broken`
- Drive a servo from an Arduino UNO
- Bayesian success rates, yield prediction and a control chart

Built with help from Claude Code.

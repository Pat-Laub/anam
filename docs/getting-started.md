# Getting Started

## Install

```bash
pip install actuarialnam
```

It needs Python 3.12 or later. For the development version:

```bash
pip install "actuarialnam @ git+https://github.com/Pat-Laub/anam.git"
```

## A portfolio

These pages use a simulated motor portfolio, because then the true effects are
known and the fitted ones can be checked against them. Save this as
`motor_portfolio.py`:

```python
--8<-- "scripts/motor_portfolio.py"
```

Claims get more frequent with the bonus-malus level `bm` and the vehicle's
`power`, and for diesel cars. They are high for young policyholders, and
higher still for young policyholders with powerful cars. The car's age `agec`
and its `use` have no effect, so a good model should leave them out.

```python
from motor_portfolio import motor_portfolio

df = motor_portfolio(60_000, seed=1)
train, val = df[:45_000], df[45_000:]
test = motor_portfolio(20_000, seed=2)
```

The outputs below are from PyTorch 2.16. Other versions give slightly different
numbers, even with the same seed.

## Fit

The constructor says what the model is, and `fit` says how to train it:

```python
from actuarialnam import ANAM

def new_model():
    return ANAM(
        distribution="poisson",         # Poisson loss, log link
        exposure="expo",                # adds log(expo) as an offset
        monotone={"bm": "increasing"},  # the bm effect can only increase
        smoothness=1e-4,                # roughness penalty on main effects
        marginal_clarity=1e-2,          # keeps main effects out of interactions
    )

model = new_model()
model.fit(train, train["nclaims"], X_val=val, y_val=val["nclaims"], random_state=1)
```

- **Column types** come from the dtypes. Text and Boolean columns are
  categorical, and numeric ones are continuous. Use `categorical=["region"]`
  to list the categorical columns yourself, for example when a category is
  stored as a number.
- **The response and the exposure** can stay in the data frame. The exposure
  column, and any column with the same name as `y`, are not used as factors.
- **The validation data** decide when to stop training, and which terms to
  keep. Without `X_val`, `fit` holds out 20% of the training data
  (`validation_split`).

By default `fit` also [selects the terms](selection.md). Here that trains 14
small models before the final one, and takes about a minute on an 18-core Apple
M5 Max:

```python
model.features_      # ['bm', 'ageph', 'power']
model.interactions_  # [('ageph', 'power')]
```

It found the true interaction and left out `agec` and `use`. But it also left
out `fuel`, which does matter.

## Look, then decide

The automatic rule is only a starting point. It is better to rank the terms,
look at the ranking and choose the cutoffs yourself:

```python
model = new_model()
data = dict(X_val=val, y_val=val["nclaims"], random_state=1)

model.rank_main_effects(train, train["nclaims"], **data)
model.plot_main_effect_importance()
```

```python
model.main_importance_.round(4)
```

```text
bm       0.0647
ageph    0.0500
power    0.0365
fuel     0.0104
use      0.0006
agec     0.0003
```

There are clearly four factors that matter and two that do not. Next, rank the
interactions between those four:

```python
model.rank_interactions(train, train["nclaims"], n_main=4, **data)
model.plot_interaction_importance()
model.interaction_scores_.round(5)
```

```text
(ageph, power)    0.00199
(power, fuel)     0.00007
(bm, power)       0.00003
(bm, ageph)       0.00002
```

One pair improves the validation loss far more than the others, so keep four
main effects and one interaction, then fit:

```python
model.choose(n_main=4, n_interactions=1)
model.fit(train, train["nclaims"], **data)
```

`fit` trains the chosen terms from scratch, with the penalties and the
monotonicity constraint. This takes a few seconds. The result is the model on
the [home page](index.md).

If you already know the terms, give them to the constructor and skip the
ranking:

```python
ANAM(
    exposure="expo",
    features=["ageph", "bm", "power", "fuel"],
    interactions=[("ageph", "power")],
)
```

## Predict

```python
expected = model.predict(test)
expected.sum()         # 2832.2
test["nclaims"].sum()  # 2784
```

`predict` returns the mean response, here the expected number of claims with
the exposure included. For a claim rate per year, set the exposure to 1:

```python
rate = model.predict(test.assign(expo=1.0))
```

## Read the model

```python
model.plot_effects()                       # every term
model.plot_effect("ageph", "power")        # one interaction
model.predict_components(test).head(3)     # each policy's terms
model.importance()                         # the variance of each term
```

[Reading the Model](reading.md) goes through these.

## Save and load

```python
model.save("model.pt")
model = ANAM.load("model.pt")
```

The file holds the weights and the preprocessing, so the loaded model takes
the same raw data frames.

## Build these docs

The docs use [Zensical](https://zensical.org). From the repository root:

```bash
uv run --group docs zensical serve
```

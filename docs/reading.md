# Reading the Model

The fitted model is a sum of functions of one or two factors, so you can read
all of it from plots. This page uses the model from
[Getting Started](getting-started.md).

## Plots

```python
model.plot_effects()                             # every term
model.plot_effects(["bm", ("ageph", "power")])   # some of them
model.plot_effect("fuel")                        # one, on its own axes
```

<figure markdown="span">
  ![The output of plot_effects: four main effects and one interaction](figures/effects-light.svg#only-light)
  ![The output of plot_effects: four main effects and one interaction](figures/effects-dark.svg#only-dark)
  <figcaption markdown="span">`model.plot_effects()`, with the colours changed to match these pages. The ticks along the axes are the deciles of the training data.</figcaption>
</figure>

The horizontal axes are in the original units. The vertical axis is the term's
contribution to $g(\mu)$, centred at zero over the training data.

Look at the ticks before you read much into a shape. Nine out of ten policies
have a car of 117 kW or less, so the right half of the `power` plot rests on
the remaining tenth.

## Relativities

With a log link the terms multiply:

$$
\mu = v \times \mathrm{e}^{\beta} \times \prod_j \mathrm{e}^{s_j(x_j)} \times \prod_{(j, k)} \mathrm{e}^{h_{jk}(x_j, x_k)}.
$$

Here $v$ is the exposure and $\mathrm{e}^{s_j(x_j)}$ is a relativity, as in a
rating table. `effect` returns the numbers behind a plot:

```python
import numpy as np
import pandas as pd

levels, values = model.effect("fuel")
pd.Series(np.exp(values), levels).round(2)
```

```text
diesel    1.17
petrol    0.93
```

Diesel cars have 1.25 times the claim rate of petrol cars. The data were
simulated with $\mathrm{e}^{0.2} \approx 1.22$.

For a continuous factor `effect` returns 100 points over the range of the
training data, and for a pair it returns a $50 \times 50$ surface:

```python
grid, values = model.effect("bm")

# surface[i, j] is at ages[i], powers[j]
ages, powers, surface = model.effect("ageph", "power")
```

!!! note "Reading a factor that has interactions"

    The effect of a young driver's age is $s_{\mathrm{ageph}}$ plus the
    interaction at their car's power. Read the two plots together, and see
    [Marginal clarity](training.md#marginal-clarity) for how the model divides
    an effect between them.

## One prediction

`predict_components` splits each prediction into its terms, on the scale of
$g(\mu)$:

```python
policy = pd.DataFrame({
    "ageph": [22], "bm": [3], "power": [120], "fuel": ["diesel"], "expo": [0.8],
})
model.predict_components(policy).round(2)
```

```text
     bm  ageph  power  fuel  ageph_power  bias  offset
0 -0.03   0.53   0.22  0.16         0.61 -1.55   -0.22
```

The columns add up to $\log \mu$, and its exponential is
`model.predict(policy)`, 0.75 expected claims. This is the policy on the
[home page](index.md). Most of its expected claims come from the driver's age,
and from that age combined with a powerful car.

## Importance

The importance of a term is the variance of its contribution over the training
data, so a term matters if it moves predictions apart:

```python
model.importance().round(3)
model.plot_importance()
```

<figure markdown="span">
  ![Variance of each term, largest first](figures/importance-light.svg#only-light)
  ![Variance of each term, largest first](figures/importance-dark.svg#only-dark)
  <figcaption markdown="span">`model.plot_importance()`. An interaction is named after its two factors, as in `ageph_power`.</figcaption>
</figure>

A term can have a large effect and still a small importance, if few policies
are affected.

::: actuarialnam.ANAMModule.get_variable_importance

## The selection behind it

If the terms were [selected](selection.md) rather than given,
`model.plot_selection()` shows both rankings with the cutoffs that were used.

## Saving

```python
model.save("model.pt")
model = ANAM.load("model.pt")
```

The file holds the weights, preprocessing, training history and rankings, so
everything on this page works on a loaded model without the training data.

!!! warning "Only load files you trust"

    The file is a Python pickle, and loading a pickle can run code.

## Going further

`model.module_` is an ordinary PyTorch module, `model.scalers_` and
`model.encoders_` are its scikit-learn preprocessing, and `model.history_` has
the training and validation loss of each epoch.

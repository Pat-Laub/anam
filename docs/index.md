# actuarialnam

The **Actuarial Neural Additive Model** (ANAM) is an interpretable deep
learning model for general insurance pricing, from the paper
[*An interpretable deep learning model for general insurance pricing*](https://doi.org/10.1016/j.insmatheco.2026.103270)
by Laub, Pho and Wong. Like a GAM, it adds up one **shape function** per
rating factor and a few **pairwise interactions**. Unlike a GAM, each of these
is a small neural network. For a policy with rating factors
$x_1, \ldots, x_p$ the mean response $\mu$ satisfies

$$
g(\mu) = {\color{#8a909a}{\beta}} + {\color{#00957f}{\sum_{j} s_j(x_j)}} + {\color{#8a4fd3}{\sum_{(j, k)} h_{jk}(x_j, x_k)}} + {\color{#8a909a}{o}},
$$

where $g$ is the link function, $\beta$ the bias and $o$ an offset, such as
the log of the exposure.

<figure markdown="span">
  ![A fitted model: four main effects, one interaction, and one policy's prediction split into its terms](figures/anatomy-light.svg#only-light)
  ![A fitted model: four main effects, one interaction, and one policy's prediction split into its terms](figures/anatomy-dark.svg#only-dark)
  <figcaption markdown="span">A whole fitted model, on simulated motor policies whose true effects are known. The coloured terms of the equation are the lines, surface and bars of the same colour. [The Model](model.md) explains each term.</figcaption>
</figure>

Nothing in the model is hidden. The plots above are the whole model, and
any prediction can be split into the terms that made it.

## What it adds

A plain neural additive model is transparent, but a pricing model needs more.
The paper lists six requirements, and the package meets each of them:

| Requirement | How the package meets it |
|---|---|
| Transparent main effects | One subnetwork per factor, [plotted in its original units](reading.md) |
| Transparent interactions | One subnetwork per pair, drawn as a surface |
| Variable importance | The [variance of each term](reading.md#importance) over the portfolio |
| Sparsity | [Three-stage selection](selection.md) of main effects and interactions |
| Monotonicity | [Lattice subnetworks](monotonicity.md), projected after every gradient step |
| Smoothness | A [roughness penalty](training.md#smoothness) on the continuous main effects |

It fits claim counts, claim sizes and other continuous responses:

| Response | `distribution` | Link | Typical use |
|---|---|---|---|
| Poisson | `"poisson"` | Log | Claim frequency, with an exposure column |
| Gamma | `"gamma"` | Log | Claim severity |
| Gaussian | `"gaussian"` | Identity | Any real-valued response |

## In a few lines

```python
from actuarialnam import ANAM   # pip install actuarialnam

model = ANAM(distribution="poisson", exposure="expo", monotone={"bm": "increasing"})
model.fit(train, train["nclaims"], X_val=val, y_val=val["nclaims"])

model.plot_effects()    # the whole model, in original units
model.predict(test)     # expected claim counts
```

The model takes a raw data frame. It standardises the continuous columns,
encodes the categorical ones and undoes both when it plots.

## Where to go next

- [Getting Started](getting-started.md) installs the package, then selects,
  fits and reads a model of a simulated portfolio.
- [The Model](model.md) builds the equation above term by term.
- [Monotonicity](monotonicity.md) explains lattices, calibrators and
  projections.
- [Training](training.md) covers the losses, the two penalties and early
  stopping.
- [Variable Selection](selection.md) explains the three stages and how to
  choose the cutoffs.
- [Reading the Model](reading.md) covers plots, relativities, importance and
  saving.
- [API Reference](api.md) lists every public class and function.

## Citation

```bibtex
@article{laub2026anam,
  title   = {An interpretable deep learning model for general insurance pricing},
  author  = {Laub, Patrick J. and Pho, Tu and Wong, Bernard},
  journal = {Insurance: Mathematics and Economics},
  year    = {2026},
  pages   = {103270},
  doi     = {10.1016/j.insmatheco.2026.103270},
}
```

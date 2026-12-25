# The Model

An ANAM is a generalised additive model whose shape functions are small neural
networks. For a response $Y$ with mean $\mu = \mathbb{E}[Y \mid \boldsymbol{x}]$,

$$
g(\mu) = {\color{#8a909a}{\beta}} + {\color{#00957f}{\sum_{j \in \mathcal{M}} s_j(x_j)}} + {\color{#8a4fd3}{\sum_{(j, k) \in \mathcal{I}} h_{jk}(x_j, x_k)}} + {\color{#8a909a}{o}}.
$$

<figure markdown="span">
  ![A fitted model: four main effects, one interaction, and one policy's prediction split into its terms](figures/anatomy-light.svg#only-light)
  ![A fitted model: four main effects, one interaction, and one policy's prediction split into its terms](figures/anatomy-dark.svg#only-dark)
  <figcaption markdown="span">The model fitted in [Getting Started](getting-started.md), with every curve from `model.effect` and every bar from `model.predict_components`. The bottom panel adds up the terms for one policy: a 22-year-old with a 120 kW diesel. The fit is close to the truth where there are data. Above 140 kW, where only 2.7% of the policies are, the main effect of power is too high, and at most ages the interaction takes the difference back off.</figcaption>
</figure>

The rest of this page builds the equation term by term. After each one comes
the code in `actuarialnam` that computes it.

## Notation

| Symbol | Meaning | In the code |
|---|---|---|
| $x_1, \ldots, x_p$ | The rating factors of one policy | The columns of `X` |
| $\mathcal{M}$, $\mathcal{I}$ | The main effects and interactions in the model | `model.features_`, `model.interactions_` |
| $s_j$ | The main effect of factor $j$ | `model.effect("bm")` |
| $h_{jk}$ | The interaction of factors $j$ and $k$ | `model.effect("ageph", "power")` |
| $\beta$ | The bias | `model.module_.bias` |
| $o$ | The offset, usually $\log(\text{exposure})$ | `exposure="expo"` |
| $g$ | The link function | `model.link_`, the inverse: `"exp"` or `"identity"` |

There are two layers. [`ANAM`](api.md#actuarialnam.ANAM) is the class to use:
it takes data frames, and handles preprocessing, selection and plots. Inside
it, `model.module_` is an
[`ANAMModule`](api.md#actuarialnam.ANAMModule), the PyTorch network, which
sees only tensors.

## Preprocessing

`fit` learns the preprocessing from the training data and stores it in the
model:

- **Continuous factors** are standardised,
  $x_j \mapsto (x_j - \overline{x}_j) / \widehat{\sigma}_j$. All the
  formulas in these pages use the standardised $x_j$. The plots and `effect`
  convert back to the original units.
- **Categorical factors** become integer codes $0, 1, \ldots, K - 1$ in sorted
  order of the levels.

There is no handling of missing values, so fill or drop them first.

## Main effects

### Continuous factors

A continuous factor gets its own feedforward network with one input and one
output:

$$
x_j \to \underbrace{32 \to 16}_{\text{hidden layers}} \to 1.
$$

These are the default sizes, `num_layers=2` and `num_neurons=32`. The widths
fall linearly from the first layer to the last, so `num_layers=4` would give
32, 24, 16 and 8. The activation is the leaky ReLU, so every shape function is
continuous and piecewise linear. It has 609 weights, which is small enough to
train quickly but flexible enough for the shapes that rating factors have.

The raw output $f_j$ of the network is then centred and scaled:

$$
s_j(x_j) = \alpha_j \bigl( f_j(x_j) - m_j \bigr).
$$

::: actuarialnam.subnet.Subnet.forward

A factor listed in `monotone` gets a lattice instead of a network. See
[Monotonicity](monotonicity.md).

### Centring

Without centring the model would not be identifiable: adding a constant to
$s_j$ and taking it off $\beta$ changes nothing. So each shape function has
mean zero over the training data, and $\beta$ holds the overall level.

During training, $m_j$ is the mean of $f_j$ over the batch. For prediction it
is a running mean over the batches, $m \leftarrow 0.9 \, m + 0.1 \, \overline{f}$:

::: actuarialnam.subnet.RunningMeanCenter.forward

Only the mean is taken off. A batch normalisation layer would also divide by
the standard deviation, which would hide how large each effect is.

### Categorical factors

A categorical factor has one free number per level, stored in an embedding of
dimension one, then centred and scaled in the same way:

$$
s_j(x_j) = \alpha_j \bigl( e_{x_j} - m_j \bigr).
$$

The numbers start at zero, so a rare level stays near zero effect unless its
data say otherwise.

::: actuarialnam.subnet.EmbeddingSubnet.forward

A level that was not in the training data gets zero effect, both here and in
its interactions:

::: actuarialnam.ANAMModule._zero_unseen

## Interactions

An interaction is a network with two inputs, with the same default sizes,
centred and scaled as above:

$$
h_{jk}(x_j, x_k) = \alpha_{jk} \bigl( f_{jk}(x_j, x_k) - m_{jk} \bigr).
$$

If either factor is monotone, the network is replaced by a two-dimensional
[lattice](monotonicity.md#interactions).

::: actuarialnam.ANAMModule._eval_interaction_subnet

`num_layers_interaction` and `num_neurons_interaction` set the sizes
separately from the main effects.

!!! note "Categorical factors in interactions"

    Here a categorical factor enters as its integer code, not as an embedding.
    With two levels this loses nothing. With more, the network sees the levels
    as points on a line in sorted order, so it needs more capacity to treat
    neighbouring levels differently. For a factor with an obvious order, name
    the levels so that they sort that way.

The model stops at pairs. Higher-order interactions could not be plotted, and
the plots are the point.

## Offset

For claim counts, a policy observed for half a year should have half the
expected claims. With a log link this is an offset, exactly as in a Poisson GLM:

$$
\log \mu = \log(v) + \beta + \sum_j s_j(x_j) + \cdots
\quad \Longleftrightarrow \quad
\mu = v \times \exp \Bigl( \beta + \sum_j s_j(x_j) + \cdots \Bigr),
$$

where $v$ is the exposure. `exposure="expo"` names the column. It is read from
the data frame in both `fit` and `predict`. With an identity link the column is
added as it is, without the log.

`fit` also takes an `offset` array directly, already on the link scale.
`predict` has no such argument, so with `offset` you must add it to the
predictions yourself.

## Adding up

The network evaluates every term, adds them to the bias and the offset, and
applies the inverse link:

??? info "`ANAMModule.forward`"

    ::: actuarialnam.ANAMModule.forward

The bias starts at the best model with no factors, which for a log link is the
overall claim rate,

$$
\beta = \log \frac{\sum_i y_i}{\sum_i e_i},
$$

so training starts from the right level. `init_bias=False` starts it at zero.

::: actuarialnam.ANAMModule.init_bias

The fitted model in the figure has 1,898 parameters: 610 for each of `ageph`
and `power`, 642 for their interaction, 31 for the lattice of `bm`, 4 for
`fuel` and the bias.

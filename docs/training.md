# Training

`fit` minimises the average loss plus two penalties, subject to the
monotonicity constraints:

$$
\min_{\boldsymbol{\theta}} \ \frac{1}{n} \sum_{i=1}^n L(y_i, \mu_i)
+ \mathcal{P}_{\mathrm{smooth}}(\boldsymbol{\theta})
+ \mathcal{P}_{\mathrm{mc}}(\boldsymbol{\theta}).
$$

## Losses

`distribution` sets the loss $L$ and the default link. Each loss is the
negative log-likelihood, up to terms and factors that do not depend on $\mu$:

| `distribution` | $L(y, \mu)$ | Link |
|---|---|---|
| `"poisson"` | $\mu - y \log \mu$ | Log |
| `"gamma"` | $y / \mu - \log(y / \mu)$ | Log |
| `"gaussian"` | $(y - \mu)^2$ | Identity |

::: actuarialnam.losses.poisson_nll

The gamma loss needs $y > 0$, so fit a severity model only to policies with
claims. There are no case weights: every row counts equally. `link="exp"` or
`link="identity"` overrides the link.

## Smoothness

A flexible network can follow the noise. The smoothness penalty charges each
continuous main effect for its curvature:

$$
\mathcal{P}_{\mathrm{smooth}} = \omega_{\mathrm{smooth}} \sum_j \frac{1}{N - 2} \sum_{i=2}^{N-1}
\Bigl| \frac{s_j(z_{i+1}) - 2 s_j(z_i) + s_j(z_{i-1})}{h^2} \Bigr|,
$$

where $z_1 < \cdots < z_N$ is an even grid of $N = 1{,}000$ points with spacing
$h$ over the range of the standardised factor. `smoothness` sets the weight
$\omega_{\mathrm{smooth}}$, and is 0 by default.

::: actuarialnam.losses.smoothness_penalty

A shape function is piecewise linear, so its second difference is zero except
at its kinks. If the slope changes by $\delta_1, \delta_2, \ldots$ at the
kinks, and the grid runs from $z_1$ to $z_N$, the average is close to

$$
\frac{1}{z_N - z_1} \sum_i \lvert \delta_i \rvert.
$$

So the penalty charges for the total change in slope. A straight line costs
nothing, whatever its slope, and a large weight pulls the effect towards one.

<figure markdown="span">
  ![The effect of age for three smoothness weights, and the validation loss for eight](figures/smoothness-light.svg#only-light)
  ![The effect of age for three smoothness weights, and the validation loss for eight](figures/smoothness-dark.svg#only-dark)
  <figcaption markdown="span">Left: the effect of age at three weights, fitted to 10,000 simulated policies. Right: the best validation loss at each weight. It hardly changes up to $10^{-2}$, then rises sharply as the effect is forced into a line.</figcaption>
</figure>

To choose the weight, fit a few values and compare
`min(model.history_["val_loss"])`. When the losses are about the same, prefer
the larger weight, because a smoother effect is easier to explain. Steps of a
factor of 10 are fine enough.

!!! note "Comparing with the paper"

    The paper adds up the second differences where the code averages them. With
    1,000 grid points, a weight $\omega$ in the paper is $998 \, \omega$ here.

## Marginal clarity

An interaction can hide a main effect. If $h_{jk}(x_j, x_k)$ contains a part
that depends only on $x_j$, then moving that part into $s_j$ changes neither the
predictions nor the loss, but it changes both plots. The marginal clarity
penalty asks for each interaction to be uncorrelated with its two main effects:

$$
\mathcal{P}_{\mathrm{mc}} = \omega_{\mathrm{mc}} \sum_{(j, k) \in \mathcal{I}}
\biggl( \Bigl| \frac{1}{n} \sum_{i=1}^n s_j(x_{ij}) \, h_{jk}(x_{ij}, x_{ik}) \Bigr|
+ \Bigl| \frac{1}{n} \sum_{i=1}^n s_k(x_{ik}) \, h_{jk}(x_{ij}, x_{ik}) \Bigr| \biggr).
$$

In training, the averages are over the batch. `marginal_clarity` sets the
weight $\omega_{\mathrm{mc}}$, which is $10^{-4}$ by default.

::: actuarialnam.losses.marginal_clarity_penalty

This matters more than it may seem, because the two penalties pull against each
other. The smoothness penalty applies only to main effects, so a heavy weight
pushes them into the interactions, where curvature is free. And the clarity
penalty is a product, so it is zero when either $s_j$ or $h_{jk}$ is zero: with
too heavy a weight, one of the two can vanish.

Here is the variance of each term in four fits of the example, with the same
data and the same four main effects and interaction:

| `smoothness` | `marginal_clarity` | `ageph` | `power` | `ageph` × `power` | Validation loss |
|---|---|---|---|---|---|
| $10^{-4}$ | $10^{-2}$ | 0.038 | 0.022 | 0.025 | 0.3942 |
| $10^{-4}$ | 0 | 0.025 | 0.016 | 0.027 | 0.3942 |
| $10^{-2}$ | $10^{-4}$ | 0.000 | 0.000 | 0.089 | 0.3942 |
| $10^{-4}$ | 1 | 0.041 | 0.025 | 0.004 | 0.3950 |

The first three predict equally well, but in the third the main effects have
vanished. In the last the interaction almost has, and with another random seed
the main effects vanished instead. The validation loss cannot tell the first
three apart, so look at [`importance`](reading.md#importance): if a main
effect is almost zero but one of its interactions is large, lower `smoothness`
or bring `marginal_clarity` back towards $10^{-2}$.

## The algorithm

Each epoch shuffles the training data and splits it into batches of
`batch_size=5000`. For each batch:

1. Compute the loss and the penalties.
2. Take one Adam step with learning rate `lr=0.01`.
3. [Project](monotonicity.md#projection) every lattice and calibrator back onto
   its constraints.

??? info "`train_step`"

    ::: actuarialnam.optimizer.train_step

After each epoch, `fit` computes the validation loss, without the penalties. It
stops after `patience=30` epochs without an improvement of at least $10^{-6}$,
or after `epochs=300`. Either way, it goes back to the weights of the best
epoch.

<figure markdown="span">
  ![Training and validation loss by epoch, with the best epoch marked](figures/training-light.svg#only-light)
  ![Training and validation loss by epoch, with the best epoch marked](figures/training-dark.svg#only-dark)
  <figcaption markdown="span">`model.history_` for the model in [Getting Started](getting-started.md). The gap between the curves is not overfitting. The two samples differ, and even the true means score 0.3855 on the training data and 0.3945 on the validation data.</figcaption>
</figure>

With `validation_split=0` and no `X_val`, `fit` trains on everything for the
full number of epochs and keeps the last weights.

## Settings

| Setting | Where | Default | What it does |
|---|---|---|---|
| `smoothness` | `ANAM` | 0 | Weight of the smoothness penalty |
| `marginal_clarity` | `ANAM` | $10^{-4}$ | Weight of the marginal clarity penalty |
| `num_layers`, `num_neurons` | `ANAM` | 2, 32 | Size of each network |
| `num_vertices`, `num_keypoints` | `ANAM` | 10, 20 | Size of each lattice and calibrator |
| `lr`, `batch_size` | `fit` | 0.01, 5000 | Adam step size and batch size |
| `epochs`, `patience` | `fit` | 300, 30 | When to stop |
| `random_state` | `fit` | None | Seeds PyTorch and NumPy |

With a small portfolio, lower `batch_size` so that each epoch still has several
steps. Training runs on a CUDA GPU if there is one, and otherwise on the CPU.

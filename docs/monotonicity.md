# Monotonicity

A worse bonus-malus level should not lower the premium. A network fitted to
noisy data does not know this, and a dip that comes from noise is hard to
explain to a regulator. `monotone` makes the effect of a factor increasing or
decreasing:

```python
ANAM(monotone={"bm": "increasing", "car_age": "decreasing"})
```

A penalty on decreasing slopes would only discourage dips. Instead, the
paper replaces the network of a monotone factor with a **lattice**, a function
whose parameters show directly whether it is monotone (Garcia and Gupta, 2009;
Gupta et al., 2016).

<figure markdown="span">
  ![The calibrator and lattice of a monotone effect, and the effect of power with and without the constraint](figures/monotone-light.svg#only-light)
  ![The calibrator and lattice of a monotone effect, and the effect of power with and without the constraint](figures/monotone-dark.svg#only-dark)
  <figcaption markdown="span">The effect of vehicle power, fitted to 10,000 simulated policies. The network dips below 50 kW, although the true effect increases everywhere. It dipped somewhere for all four random seeds we tried. The lattice is flat there instead. Its effect is the calibrator (left) followed by the lattice (centre), then centred and scaled.</figcaption>
</figure>

## The lattice

A monotone effect is a composition of two piecewise-linear functions,

$$
s_j(x) = \alpha_j \bigl( \ell(c(x)) - m_j \bigr).
$$

The **calibrator** $c$ maps the factor onto the lattice's range
$[0, M - 1]$. It interpolates between 20 keypoints (`num_keypoints`), spread
evenly over the range of the training data, and the height at each keypoint is
a parameter:

::: actuarialnam.lattice.PWLCalibration.forward

The **lattice** $\ell$ has $M = 10$ vertices (`num_vertices`) at
$0, 1, \ldots, M - 1$, with a value $\lambda_a$ at each. Between them it
interpolates. With $a = \lfloor c(x) \rfloor$ and $\gamma = c(x) - a$,

$$
\ell(c(x)) = (1 - \gamma) \, \lambda_a + \gamma \, \lambda_{a + 1}.
$$

::: actuarialnam.lattice.Lattice1D.forward

The lattice is increasing exactly when its values are:

$$
\lambda_{a + 1} - \lambda_a \geq 0, \qquad a = 0, \ldots, M - 2.
$$

The same goes for the calibrator and its keypoints. If both are increasing, so
is the effect. For a decreasing effect the calibrator decreases and the lattice
still increases.

The paper uses a fixed linear map in place of the calibrator for main effects.
Learning it lets the lattice put more of its vertices where the effect changes
fastest.

!!! note "Outside the training data"

    The calibrator clamps its input to the range of the training data, so a
    monotone effect is flat beyond it. The network of an unconstrained factor
    keeps going along its last line segment.

## Projection

A gradient step can break the constraint. So after every step, the parameters
move to the nearest ones that satisfy it:

$$
\boldsymbol{\lambda}^* = \arg\min_{\boldsymbol{\lambda}} \tfrac{1}{2} \lVert \boldsymbol{\lambda} - \widehat{\boldsymbol{\lambda}} \rVert^2
\quad \text{subject to} \quad \lambda_0 \leq \lambda_1 \leq \cdots \leq \lambda_{M - 1}.
$$

This is isotonic regression. The pool-adjacent-violators algorithm solves it
exactly, by averaging each run of values that is out of order.

<figure markdown="span">
  ![Lattice values after a gradient step, and after projection onto increasing sequences](figures/projection-light.svg#only-light)
  ![Lattice values after a gradient step, and after projection onto increasing sequences](figures/projection-dark.svg#only-dark)
  <figcaption markdown="span">An example of `project_monotonic_1d`. Values already in order do not move, and each run out of order becomes its average.</figcaption>
</figure>

??? info "`project_monotonic_1d`"

    ::: actuarialnam.lattice.project_monotonic_1d

## Interactions

A pair with a monotone factor gets an $M \times M$ lattice, with a calibrator
for each factor. With $\gamma_1$ and $\gamma_2$ the fractional parts of the two
calibrated inputs, it interpolates between the four vertices around the point:

$$
\begin{aligned}
\ell_{jk} &= (1 - \gamma_1)(1 - \gamma_2) \, \lambda_{a, b} + \gamma_1 (1 - \gamma_2) \, \lambda_{a + 1, b} \\
&\quad + (1 - \gamma_1) \gamma_2 \, \lambda_{a, b + 1} + \gamma_1 \gamma_2 \, \lambda_{a + 1, b + 1}.
\end{aligned}
$$

The constraint applies only along the monotone factor. If that is the first,

$$
\lambda_{a + 1, b} - \lambda_{a, b} \geq 0 \qquad \text{for all } a \text{ and } b.
$$

The other factor is free. So if `bm` is increasing, then $s_{\mathrm{bm}}$ and
every interaction with `bm` increase in it, and so does the prediction.

These constraints overlap when both factors are monotone, so the projection
uses Dykstra's algorithm. It projects onto one constraint at a time and
repeats, up to 100 times or until nothing moves by more than $10^{-6}$.

??? info "`dykstra_projection`"

    ::: actuarialnam.lattice.dykstra_projection

!!! warning "Not with categorical factors"

    Interactions between a monotone and a categorical factor are not
    implemented. Asking for one raises an error, and automatic selection skips
    those pairs.

## When the data disagree

If the data clearly go the other way, the constrained effect goes flat. That is
worth checking for: a flat effect can mean that the direction is wrong.

!!! warning "Keep the learning rate moderate"

    The projection covers the lattice and the calibrator, but not the scale
    $\alpha_j$, which can take any sign. If it turns negative the effect is
    reversed. In our tests on data that fought the constraint, this never
    happened with `lr=0.01` (the default) or `lr=0.05`, but it did in 5 of 6
    fits with `lr=0.2`. To check a fitted effect:

    ```python
    grid, values = model.effect("bm")
    np.diff(values).min() >= -1e-6
    ```

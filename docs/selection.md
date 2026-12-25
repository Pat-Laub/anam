# Variable Selection

With 20 rating factors there are 190 possible interactions. A model with all of
them would be slow to train and impossible to read. The paper chooses the terms
in three stages:

1. **Main effects.** Train an ensemble of small models with every factor and no
   interactions. Keep the factors whose effects vary the most.
2. **Interactions.** Add each pair of the kept factors to a model with main
   effects only. Keep the pairs that improve the validation loss the most.
3. **Fine-tuning.** Train the chosen terms together, from scratch.

The first two stages leave out the smoothness and marginal clarity penalties,
but keep the monotonicity constraints.

<figure markdown="span">
  ![The Stage 1 scores of six factors and the Stage 2 improvements of five pairs](figures/selection-light.svg#only-light)
  ![The Stage 1 scores of six factors and the Stage 2 improvements of five pairs](figures/selection-dark.svg#only-dark)
  <figcaption markdown="span">Both rankings for the portfolio in [Getting Started](getting-started.md). Left: `fuel` is the bar farthest below the dashed line, so the elbow rule keeps the three before it. That is one too few, because `fuel` has a real effect. Right: only one pair helps noticeably, and it is the only true interaction.</figcaption>
</figure>

## Stage 1: main effects

An unimportant factor has a flat shape function, so a factor's score is the
variance of its effect over the training data. Networks trained from different
starting weights give different answers, so the score is an average over $B$
models (`ensemble_size=10`):

$$
I_j = \frac{1}{B} \sum_{b=1}^B \operatorname{Var} \bigl( s_j^{(b)}(x_j) \bigr).
$$

::: actuarialnam.sparsity.compute_ensemble_importance

```python
model.rank_main_effects(train, train["nclaims"], X_val=val, y_val=val["nclaims"],
                        random_state=1)
model.main_importance_               # the scores, largest first
model.plot_main_effect_importance()  # with the elbow rule's cutoff
```

## Stage 2: interactions

A pair is a candidate only if both of its main effects were kept. This is
**strong heredity**, and it cuts the number of candidates to $K (K - 1) / 2$
for $K$ main effects.

First a baseline model with the $K$ main effects is trained, with validation
loss $L_0$. Then each candidate gets its own model, which starts from the
baseline's weights. Only the new interaction, its two main effects and the bias
are trained, and the rest stay fixed, so each of these models is quick. With
$L_{jk}$ the resulting validation loss, the score is the improvement

$$
\Delta_{jk} = L_0 - L_{jk}.
$$

Pairs that do not improve on the baseline are dropped.

```python
model.rank_interactions(train, train["nclaims"], X_val=val, y_val=val["nclaims"],
                        n_main=4, random_state=1)
model.interaction_scores_            # the improvements, largest first
model.plot_interaction_importance()  # every candidate, including those that did worse
```

`n_main` says how many main effects to pair up. `rank_interactions` runs Stage 1
itself if needed, and otherwise reuses it.

## Choosing the cutoffs

`choose` fixes the number of terms. It trains nothing, so it is instant and you
can call it again with other numbers:

```python
model.choose(n_main=4, n_interactions=1)
```

The paper leaves both numbers to judgement, since they depend on what the model
is for. Look for a clear drop in each plot, and keep factors that you know to
matter.

The package adds an **elbow rule** for when you want a default. `"auto"`, which
is what `fit` uses if you do not choose, draws a line from the largest score to
the smallest, finds the score farthest from it, and keeps the ones before:

??? info "`_find_elbow`"

    ::: actuarialnam.sparsity._find_elbow

The rule sees only the shape of the plot. Two large scores can make a useful
third look small, as with `fuel` in the figure, so check it before you
rely on it.

After `choose`, `fit` runs Stage 3 on the chosen terms.

!!! warning "Rank before you fit"

    `fit` keeps the preprocessing of only the factors in the final model, so
    ranking again with the same object can fail. To rank again, start with a
    new `ANAM`. Do the same for new data: saved rankings are reused when the
    columns, the number of rows and the settings match, without checking the
    values.

## Skipping stages

`features` and `interactions` in the constructor control what is selected:

| Setting | Main effects | Interactions |
|---|---|---|
| `"auto"` (default) | Selected in Stage 1 | Selected in Stage 2 |
| `"all"` | Every column | Every pair of the main effects |
| A list | Those columns | Those pairs |
| `[]` | | None |

With two lists nothing is ranked, and `fit` takes seconds. This is the way to
refit a chosen model, or to compare models with different terms.

The rankings always look at every column of the data frame, whatever `features`
says. To keep a column out of the ranking, drop it from the data frame.

## Cost

Selection trains the ensemble, the baseline and one model per candidate. In the
example that is $10 + 1 + 5 = 16$ models: four factors make six pairs, but `bm`
is monotone and `fuel` is categorical, and
[such pairs are not supported](monotonicity.md#interactions). With $K = 7$ kept
factors there are up to 21 candidates, or 32 models in all.

For a quick look, use a smaller ensemble and fewer epochs, here at most 50 in
both stages:

```python
model.rank_main_effects(train, train["nclaims"], X_val=val, y_val=val["nclaims"],
                        ensemble_size=3, ensemble_epochs=50, random_state=1)
```

!!! warning "Gaussian responses"

    The models in Stages 1 and 2 always use a log link, whatever the
    distribution. For `distribution="gaussian"`, or any model with an identity
    link, this makes the rankings unreliable. Give `features` and
    `interactions` as lists instead.

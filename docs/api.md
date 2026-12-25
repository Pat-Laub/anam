# API Reference

Everything here is importable from the top-level package, for example
`actuarialnam.ANAM`. Most work needs only the [`ANAM`](#actuarialnam.ANAM)
class. The rest are the parts it is built from, for custom networks or
training loops.

## The model

::: actuarialnam
    options:
      show_source: false
      heading_level: 3
      members:
        - ANAM

After `fit`, the model has these attributes:

| Attribute | Contents |
|---|---|
| `features_`, `interactions_` | The main effects and the pairs in the model |
| `main_importance_`, `interaction_scores_` | The two [rankings](selection.md), if they were run |
| `history_` | The training and validation loss of each epoch |
| `link_` | The inverse link, `"exp"` or `"identity"` |
| `scalers_`, `encoders_` | The scikit-learn preprocessing of each factor |
| `module_` | The [`ANAMModule`](#actuarialnam.ANAMModule) |

## Networks

::: actuarialnam
    options:
      show_source: false
      heading_level: 3
      members:
        - ANAMModule
        - Subnet
        - EmbeddingSubnet
        - MonotonicSubnet
        - PWLCalibration
        - Lattice1D
        - Lattice

## Losses and penalties

::: actuarialnam
    options:
      show_source: false
      show_if_no_docstring: true
      heading_level: 3
      members:
        - poisson_nll
        - gamma_nll
        - gaussian_nll
        - smoothness_penalty
        - marginal_clarity_penalty
        - DISTRIBUTIONS
        - resolve_distribution

## Training

::: actuarialnam
    options:
      show_source: false
      heading_level: 3
      members:
        - TrainingConfig
        - train_anam
        - prepare_data

## Variable selection

::: actuarialnam
    options:
      show_source: false
      heading_level: 3
      members:
        - SparsityConfig
        - SelectionResult
        - run_variable_selection
        - train_ensemble_main_effects
        - compute_ensemble_importance
        - select_main_effects
        - train_main_effects_model
        - evaluate_candidate_interactions
        - select_interactions
        - plot_main_effect_importance
        - plot_interaction_selection

## Data and plots

::: actuarialnam
    options:
      show_source: false
      heading_level: 3
      members:
        - generate_synthetic_data
        - build_feature_configs
        - remove_outliers_iqr
        - train_val_test_split
        - plot_shape_function
        - plot_interaction_heatmap
        - plot_variable_importance

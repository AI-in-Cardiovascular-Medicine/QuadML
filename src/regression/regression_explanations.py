# -*- coding: utf-8 -*-
"""
Plain-language explanations for regression metrics (Results), plots (Visualization),
and interpretability methods (Interpretability).

Each entry describes what the metric, chart, or method shows, how to interpret it, and
why it is useful when comparing pipelines or explaining model behaviour.
"""

REGRESSION_RESULTS_METRIC_EXPLANATIONS = """REGRESSION RESULTS — METRIC EXPLANATIONS
What the numbers on each pipeline card mean

────────────────────────────────────────────────────────────
HOW TO READ THE RESULTS CARDS
────────────────────────────────────────────────────────────
Each pipeline combination shows metrics on the training split (left) and the
held-out test split (right). Training scores describe fit on data the model saw
during tuning; test scores estimate performance on new, unseen data.

If you ran an external evaluation, external metrics appear below train/test pairs.

Prefer test (and external) metrics when choosing a pipeline. Large gaps between
train and test often suggest overfitting.

Optional extra setting (Data Splitting): "Train on all data (evaluate on
External only)" is off by default. Leave it off to keep the usual Train/Test
split of the uploaded file. Turn it on only when you want to fit on 100% of
that file and score pipelines on a labeled External file. In that mode Results
cards pair Train with External, and there is no internal Test split. Do not
treat Train scores as generalization.

────────────────────────────────────────────────────────────
BOOTSTRAP CONFIDENCE INTERVALS
────────────────────────────────────────────────────────────
Optional 95% percentile CIs for scalar metrics (MAE, RMSE, R², …). Enable
Bootstrap CIs on Parameter Tuning and re-run search. QuadML resamples the
evaluation split with replacement and reuses stored predictions — it does not
refit models. Train, Test, and External (when present) get intervals.
Residual plots and other arrays are not intervalled.

Final_Results.csv stores compact cells such as MAE 95% CI Test = [low, high].
Results tables show the point estimate; View Details appends [low, high] when
those columns exist. Metric bar charts can show CI whiskers.

────────────────────────────────────────────────────────────
CORE REGRESSION METRICS
────────────────────────────────────────────────────────────

MAE (Mean Absolute Error)
  What it is: Average absolute difference between predicted and true values.
  Formula: mean(|y − ŷ|).
  Range: 0 to +∞ (lower is better; 0 = perfect).
  Units: Same as the target variable (e.g. dollars, mmHg, years).
  Why we use it: Easy to interpret — "on average, predictions are off by X units."
  Caution: Treats all errors equally; a few large outliers have limited impact
  compared to RMSE.

MSE (Mean Squared Error)
  What it is: Average squared difference between predicted and true values.
  Formula: mean((y − ŷ)²).
  Range: 0 to +∞ (lower is better; 0 = perfect).
  Units: Squared target units (harder to interpret directly than MAE or RMSE).
  Why we use it: Differentiable and commonly used in model training objectives;
  penalises large errors more heavily than MAE.
  Caution: Not on the same scale as the target — compare pipelines relatively,
  or use RMSE for interpretable units.

RMSE (Root Mean Squared Error)
  What it is: Square root of MSE — brings error back to target units.
  Formula: √(mean((y − ŷ)²)).
  Range: 0 to +∞ (lower is better; 0 = perfect).
  Units: Same as the target variable.
  Why we use it: Combines interpretability (same units as y) with sensitivity
  to large errors.
  Caution: Dominated by outliers more than MAE; two models can rank differently
  under MAE vs RMSE.

R² (Coefficient of Determination)
  What it is: Proportion of variance in the target explained by the model.
  Range: (−∞, 1] (higher is better; 1 = perfect fit, 0 = predicts the mean,
  negative = worse than predicting the mean).
  Why we use it: Scale-free summary — useful when comparing models on the same
  target but not when comparing across different datasets or targets.
  Caution: Can look high on noisy or easy targets; always check error metrics
  (MAE/RMSE) alongside R². Not comparable across different y scales.

Adjusted R²
  What it is: R² adjusted for model complexity (number of features).
  Formula: 1 − (1 − R²) * ((n − 1) / (n − p − 1)), where p = feature count.
  Range: can be negative; higher is better.
  Why we use it: Penalises overly complex models that gain little explanatory power.

Explained Variance
  What it is: Fraction of target variance explained by predictions.
  Range: (−∞, 1] (higher is better).
  Why we use it: Similar to R² but less sensitive to mean prediction bias in some cases.

Pearson Correlation (ŷ vs y)
  What it is: Linear correlation between predictions and true values.
  Range: [−1, 1] (higher magnitude indicates stronger linear association).
  Why we use it: Captures linear association even when absolute calibration differs.
  Caution: High correlation does not guarantee low error.

Spearman Correlation (ŷ vs y)
  What it is: Rank correlation between predictions and true values.
  Range: [−1, 1] (higher magnitude indicates stronger monotonic association).
  Why we use it: Useful when ranking quality matters more than exact numeric fit.
  Caution: Measures ordering, not absolute error magnitude.

CCC (Lin's Concordance Correlation Coefficient)
  What it is: Agreement metric that combines correlation and closeness to the
  identity line (ŷ = y).
  Range: [−1, 1] (higher is better; 1 = perfect agreement).
  Why we use it: More clinically meaningful than plain correlation when both
  association and calibration matter.

Mean Residual (Bias)
  What it is: Average signed residual.
  Formula: mean(ŷ − y).
  Range: (−∞, +∞), with 0 as ideal.
  Why we use it: Detects systematic over- vs under-prediction.
  Interpretation: Positive means over-prediction on average; negative means
  under-prediction.

MAPE (Mean Absolute Percentage Error)
  What it is: Average absolute error expressed as a percentage of the true value.
  Formula: mean(|y − ŷ| / |y|) × 100 (when defined).
  Range: 0% to +∞ (lower is better). Reported in percent (same idea as sMAPE).
  Why we use it: Relative error — helpful when targets vary widely in magnitude
  (e.g. sales across regions).
  Caution: Undefined or unstable when true values are zero or very small.
  QuadML averages only over samples with |y| above a small data-adaptive floor
  (otherwise MAPE would explode from divide-by-near-zero). If no samples remain,
  MAPE is reported as missing. Prefer sMAPE when many targets are near zero.
  Also asymmetric in some formulations — use with care when targets cross zero.

MedAE (Median Absolute Error)
  What it is: Median of absolute errors.
  Formula: median(|y − ŷ|).
  Range: 0 to +∞ (lower is better).
  Units: Same as target.
  Why we use it: Robust to outliers; reflects a typical-case error better than MAE
  when a few samples have extreme residuals.

Max Error
  What it is: Largest absolute residual on the split.
  Formula: max(|y − ŷ|).
  Range: 0 to +∞ (lower is better).
  Units: Same as target.
  Why we use it: Captures worst-case failure size, useful for risk-sensitive use cases.

MSLE (Mean Squared Log Error)
  What it is: Mean squared error in log space.
  Formula: mean((log1p(y) − log1p(ŷ))²), for non-negative y and ŷ.
  Range: 0 to +∞ (lower is better).
  Why we use it: Emphasises relative differences and dampens very large raw values.
  Caution: Only defined for non-negative targets/predictions.

RMSLE (Root Mean Squared Log Error)
  What it is: Square root of MSLE.
  Formula: sqrt(MSLE), for non-negative y and ŷ.
  Range: 0 to +∞ (lower is better).
  Why we use it: Log-scale error in more interpretable units than MSLE itself.
  Caution: Same non-negative requirement as MSLE.

sMAPE (Symmetric Mean Absolute Percentage Error)
  What it is: Symmetric percentage error using both |y| and |ŷ| in the denominator.
  Formula: mean(2|y − ŷ| / (|y| + |ŷ|)) × 100.
  Range: 0% to 200% (lower is better).
  Why we use it: More stable than MAPE when true values are close to zero.

────────────────────────────────────────────────────────────
TRAIN, TEST, AND EXTERNAL SPLITS
────────────────────────────────────────────────────────────
  Train — Metrics on data used during pipeline fitting and hyperparameter search.
  Test  — Metrics on held-out data from the same study (unseen during tuning).
  External — Optional third dataset (different source or time period) when you
             enabled external evaluation in the search.

Use test metrics as the primary generalisation check. External metrics validate
whether the pipeline transfers beyond the original train/test split.

────────────────────────────────────────────────────────────
QUICK COMPARISON GUIDE
────────────────────────────────────────────────────────────
  Goal                              | Metrics to prioritise
  ----------------------------------|----------------------------------
  Interpretable error in target units | MAE, MedAE, RMSE
  Penalise large outliers more      | RMSE, MSE
  Robust typical-case error         | MedAE
  Worst-case error                  | Max Error
  Log-scale relative error          | MSLE, RMSLE
  Scale-free model comparison       | R², Adjusted R², Explained Variance
  Ranking/association quality       | Pearson Corr, Spearman Corr
  Agreement + calibration together  | CCC
  Systematic prediction drift       | Mean Residual (Bias)
  Relative error across magnitudes  | MAPE, sMAPE
  Detect overfitting                | Compare Train vs Test (and External)
  Choose a final pipeline           | Test (and External if available)

────────────────────────────────────────────────────────────
NOTES
────────────────────────────────────────────────────────────
• Metrics are computed on the split shown (Train, Test, or External) after the
  full pipeline (cleaning, imputation, scaling, feature selection, regressor).
• Lower is better for MAE, MedAE, Max Error, MSE, RMSE, MSLE, RMSLE, MAPE, and sMAPE.
• Higher is better for R², Adjusted R², Explained Variance, Pearson/Spearman Corr, and CCC.
• Mean Residual (Bias) is best near 0 (sign indicates over- vs under-prediction).
• No single metric captures every aspect of regression quality — use several
  together and consider whether large errors or typical errors matter more for
  your application.
"""


def get_regression_results_metric_explanations() -> str:
    """Return the full metric-explanations text for the Results section dialog."""
    return REGRESSION_RESULTS_METRIC_EXPLANATIONS


REGRESSION_VISUALIZATION_PLOT_EXPLANATIONS = """REGRESSION VISUALIZATION — PLOT EXPLANATIONS
What each chart shows and why you would generate it

────────────────────────────────────────────────────────────
HOW TO USE THE VISUALIZATION SECTION
────────────────────────────────────────────────────────────
Load Final_Results.csv in the Results section first. Charts read metrics and
saved plot data from your search output folder.

Use "Results to display" (Train, Test, External, or combined splits) to choose
which data split the chart reflects. Prefer Test (or External) when judging how
well a pipeline generalises.

────────────────────────────────────────────────────────────
BOOTSTRAP CI WHISKERS
────────────────────────────────────────────────────────────
Metric bar / lollipop / dot charts can show asymmetric 95% bootstrap CIs when
Parameter Tuning had Bootstrap CIs enabled and Final_Results.csv has those
columns (eval-set resample; no refit). Use CI whiskers in the toolbar to hide
them. Heatmaps and residual diagnostic plots stay point-only.

────────────────────────────────────────────────────────────
PERFORMANCE METRIC CHARTS (ALL PIPELINES)
────────────────────────────────────────────────────────────
These charts compare many pipeline combinations at once — useful for ranking
which cleaning, imputation, scaling, feature-selection, and regressor setups
work best.

MAE CHART
  What it shows: Bar chart of Mean Absolute Error for every pipeline (train vs
  test bars when both are selected).
  Why generate it: Quickly see which pipelines have the smallest average error
  in the same units as your target variable.
  When to use: When interpretable error size matters and outliers should not
  dominate the ranking as much as with RMSE.

RMSE CHART
  What it shows: Bar chart of Root Mean Squared Error per pipeline.
  Why generate it: RMSE is in target units but penalises large errors more than MAE.
  When to use: When occasional large prediction mistakes are especially costly.

R² CHART
  What it shows: Bar chart of the coefficient of determination (R²) per pipeline.
  Why generate it: Scale-free comparison of how much variance each model explains.
  When to use: Comparing many models on the same target; pair with MAE/RMSE because
  R² alone can hide poor absolute errors.
  Interpretation: Higher is better (1 = perfect); values near 0 ≈ predicting the mean.

MAPE CHART
  What it shows: Bar chart of Mean Absolute Percentage Error per pipeline.
  Why generate it: Relative error — useful when target magnitude varies widely.
  When to use: Reporting errors as percentages (e.g. forecasting).
  Caution: Unstable when true values are zero or very small.

────────────────────────────────────────────────────────────
COMPARE SELECTED PIPELINES
────────────────────────────────────────────────────────────
Same chart types as above, but only for pipelines you add to the comparison list.
Use this when you have shortlisted a few candidates and want a focused view without
noise from the full search grid.

────────────────────────────────────────────────────────────
REGRESSION PIPELINE PLOTS (ONE PIPELINE)
────────────────────────────────────────────────────────────
Select one pipeline configuration, then open diagnostic plots for that regressor.
These explain *how* a single pipeline fits the data, not just its summary scores.

RESIDUALS VS PREDICTED
  What it shows: Scatter plot of residuals (y − ŷ) against predicted values (ŷ).
  Why generate it: Check for patterns — random cloud around zero is ideal; curves
  or fan shapes suggest missing non-linearity, heteroscedasticity, or wrong model form.
  When to use: Always — core regression diagnostic for any shortlisted pipeline.

RESIDUAL DISTRIBUTION (HISTOGRAM)
  What it shows: Histogram of residuals, often with a fitted normal curve overlay.
  Why generate it: Assess whether errors are roughly symmetric and bell-shaped.
  When to use: Checking normality assumptions (relevant for some inference methods);
  spotting skew or heavy tails.

Q-Q PLOT OF RESIDUALS
  What it shows: Ordered residuals (sample quantiles) vs standard-normal theoretical
  quantiles Φ⁻¹(p).
  Why generate it: Formal visual check of normality. Points that follow the fitted
  normal reference line (mean + SD × z) are approximately normal. The identity
  y = x is not the check here, because x is N(0,1) while y is in residual units.
  Systematic curve or S-shape means skew or heavier tails than a normal.
  When to use: When residual normality matters for your analysis or reporting.

PREDICTION ERROR DISTRIBUTION
  What it shows: Histogram of absolute prediction errors |y − ŷ|.
  Why generate it: Focuses on magnitude of mistakes regardless of direction —
  complements the signed residual histogram.
  When to use: Understanding typical vs worst-case error sizes for deployment.

Split selection: Choose Train, Test, External, or combined panels (e.g. Train vs Test)
to compare fit quality on seen vs unseen data. Prefer Test when judging generalisation.

────────────────────────────────────────────────────────────
QUICK GUIDE — WHICH PLOT TO OPEN?
────────────────────────────────────────────────────────────
  Goal                              | Start with
  ----------------------------------|----------------------------------
  Rank many pipelines quickly       | Pipelines Comparison (MAE / RMSE / R²)
  Shortlist a few finalists         | Pipelines in One Plot tab
  Check model fit assumptions       | Residuals vs Predicted, Q-Q Plot
  Understand error magnitude        | Absolute Error Distribution, MAE chart
  Scale-free comparison             | R² chart
  Relative error reporting          | MAPE chart
  Train vs test generalisation      | Use Test split; compare train/test bars or panels

────────────────────────────────────────────────────────────
NOTES
────────────────────────────────────────────────────────────
• Saved diagnostic plots and .npz arrays come from your regression search run;
  re-run the search if PNG exports or plot caches are missing.
• External metrics and plots appear only when external evaluation was enabled.
• For numeric definitions of regression metrics, see Metric Explanations
  in the Regression Results section.
"""


def get_regression_visualization_plot_explanations() -> str:
    """Return the full plot-explanations text for the Visualization section dialog."""
    return REGRESSION_VISUALIZATION_PLOT_EXPLANATIONS


REGRESSION_INTERPRETABILITY_METHOD_EXPLANATIONS = """REGRESSION INTERPRETABILITY — METHOD EXPLANATIONS
What each explainability method does and how to use it

────────────────────────────────────────────────────────────
HOW TO USE THE INTERPRETABILITY SECTION
────────────────────────────────────────────────────────────
Upload a fitted pipeline (.pkl) from your regression search output together with
the matching training and testing feature CSVs (selected-features files).

Choose an interpretability method, set how many features to display, then open a plot.
Most methods explain predicted continuous target values from the loaded regressor —
they do not retrain the pipeline.

Prefer test-set explanations when judging how the model behaves on unseen data.
Use several methods together: global importance (SHAP, Permutation) plus local views
(LIME, Waterfall) and marginal effects (PDP / ICE) give complementary insight.

────────────────────────────────────────────────────────────
SHAP (SHapley Additive exPlanations)
────────────────────────────────────────────────────────────
  What it is: Assigns each feature a contribution (SHAP value) to each predicted
  target value, based on cooperative game theory. Positive values push the prediction
  up; negative values push it down.
  Why use it: Unified, theoretically grounded feature importance; works with tree,
  linear, and many other regressors when the appropriate SHAP explainer is available.
  Global vs local: Summary, bar, and decision plots show overall or cohort-wide patterns;
  waterfall, force, and decision (Local Explanations) explain individual predictions.

  Available plots:
  • Summary Plot — Beeswarm-style overview of feature impact across many instances.
  • Waterfall Plot — How features add up from a baseline to one instance's prediction.
  • Force Plot — Visual push/pull of features for a single prediction.
  • Bar Plot — Mean absolute SHAP value per feature (global ranking).
  • Heatmap — SHAP values across instances and features (patterns over the dataset).
  • Dependence Scatter Plot — SHAP value (φ) vs the feature’s value, coloured by interaction.
  • Violin Plot — Distribution of SHAP values per feature.
  • Decision Plot — Global: cumulative contributions across multiple instances; Local: one selected instance (Instance selector).

  Plots are grouped in the UI as Global Explanations, Local Explanations, and
  Dependence Scatter Plot. Prepare Explainer once, then open any plot in those groups.

  Caution: Can be slow and memory-intensive on large test sets; uses background data
  from training features. When the pipeline includes scaling, plot labels and SHAP
  dependence axes show original (pre-scale) feature values; explainers still run in
  model (scaled) space.

────────────────────────────────────────────────────────────
KERNEL SHAP
────────────────────────────────────────────────────────────
  What it is: Model-agnostic SHAP via weighted linear regression on perturbed inputs.
  Approximates exact SHAP values for any regressor that exposes predict.
  Why use it: Use when TreeExplainer or other fast explainers do not apply (e.g. some
  SVM, neural net, or custom pipeline steps).
  Available plots: Same family as SHAP — Summary, Waterfall, Force, Bar, Heatmap,
  Dependence Scatter Plot (subset of full SHAP plot list in the UI).
  Caution: Much slower than tree SHAP; accuracy depends on number of background
  samples and perturbations.

────────────────────────────────────────────────────────────
LIME (Local Interpretable Model-agnostic Explanations)
────────────────────────────────────────────────────────────
  What it is: Explains one prediction at a time by fitting a simple interpretable
  model (e.g. weighted linear regression) in a neighbourhood around that instance.
  Why use it: Fast, intuitive local explanations for stakeholders ("why was this
  house predicted at this price?").
  Available plots:
  • Local Explanation — Bar chart of feature weights for one test instance.
  • Feature Importance — Aggregated importance across multiple local explanations.
  • Explanation Table — Tabular list of features, weights, and values for one instance.

  Plots are grouped in the UI as Global Explanations, then Local Explanations.
  Caution: Local only — may not reflect global behaviour; results can vary with
  perturbation settings.

────────────────────────────────────────────────────────────
PERMUTATION IMPORTANCE
────────────────────────────────────────────────────────────
  What it is: Measures each feature's importance by shuffling its values and
  recording how much model performance drops. For regression, choose the scoring
  metric in Explainer Configuration (R², MAE, RMSE, MSE, or MedAE).
  Why use it: Model-agnostic global ranking; easy to interpret as "how much the
  model needs this feature to maintain predictive accuracy."
  Available plots:
  • Feature Importance — Bar chart of importance scores (selected metric drop).
  Caution: Correlated features can share importance; shuffling one may not hurt if
  another carries the same signal.

────────────────────────────────────────────────────────────
PARTIAL DEPENDENCE PLOT (PDP)
────────────────────────────────────────────────────────────
  What it is: Shows the average predicted target value as one or two features vary,
  with all other features marginalised over the dataset.
  Why use it: Clear view of how predictions change along a feature axis — e.g. does
  predicted price increase monotonically with floor area?
  Available plots:
  • Single Feature PDP — One feature vs average predicted target.
  • Two Feature PDP — Interaction surface for two features.
  • PDP Grid — Multiple single-feature PDPs in one figure.
  Caution: Assumes features are not strongly correlated; misleading PDPs can appear
  when features are redundant. Shows marginal (average) effects only. When the
  pipeline includes scaling, PDP and ICE axes show original (pre-scale) feature values.

────────────────────────────────────────────────────────────
ICE (Individual Conditional Expectation)
────────────────────────────────────────────────────────────
  What it is: One curve per instance showing how that instance's predicted target
  changes as a single feature varies.
  Why use it: Reveals heterogeneity that PDP averages away — e.g. price may rise
  with size for some properties but not others.
  Available plots:
  • ICE Plot — Same-colour instance curves with a dashed average (PDP overlay).
  Caution: Can become cluttered with many test rows — use feature count /
  subsampling thoughtfully.

────────────────────────────────────────────────────────────
QUICK GUIDE — WHICH METHOD TO TRY?
────────────────────────────────────────────────────────────
  Goal                              | Start with
  ----------------------------------|----------------------------------
  Overall feature ranking           | SHAP Bar / Summary, Permutation Importance
  Explain one prediction            | LIME Local, SHAP Waterfall / Force
  Model-agnostic, any regressor     | Kernel SHAP, LIME, Permutation Importance
  Feature effect direction          | Partial Dependence Plot, ICE
  Compare local vs global           | LIME (local) + SHAP Summary (global)
  Non-linear / interaction effects  | Two Feature PDP, ICE curves

────────────────────────────────────────────────────────────
NOTES
────────────────────────────────────────────────────────────
• Interpretability focuses on feature-level explanations (SHAP, LIME, PDP, ICE).
• Upload the same selected-features CSVs exported with your search .pkl so feature
  names and order match the pipeline.
• For metric definitions (error, fit, correlation, and agreement metrics), see Metric Explanations in
  Regression Results; for diagnostic plots, see Plot Explanations in Visualization.
• Interpretability explains the loaded model's behaviour on the uploaded data — it
  does not replace held-out evaluation on External data unless you upload those features.
"""


def get_regression_interpretability_method_explanations() -> str:
    """Return the full method-explanations text for the Interpretability section dialog."""
    return REGRESSION_INTERPRETABILITY_METHOD_EXPLANATIONS

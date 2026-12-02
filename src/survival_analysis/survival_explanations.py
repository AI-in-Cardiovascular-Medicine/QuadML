# -*- coding: utf-8 -*-
"""
Plain-language explanations for survival metrics (Results), plots (Visualization),
and interpretability methods (Interpretability).

Each entry describes what the metric, chart, or method shows, how to interpret it, and
why it is useful when comparing pipelines or explaining model behaviour.
"""

SURVIVAL_RESULTS_METRIC_EXPLANATIONS = """SURVIVAL RESULTS — METRIC EXPLANATIONS
What the numbers on each pipeline card mean

────────────────────────────────────────────────────────────
HOW TO READ THE RESULTS CARDS
────────────────────────────────────────────────────────────
Each pipeline combination shows metrics on the training split (left) and the
held-out test split (right). Training scores describe fit on data the model saw
during tuning; test scores estimate performance on new, unseen data.

Some columns appear once per pipeline (model-fit statistics, cohort-comparison
tests) because they are not split into train vs test.

Prefer test metrics when choosing a pipeline. Large gaps between train and test
often suggest overfitting.

Optional extra setting (Data Splitting): "Train on all data (evaluate on
External only)" is off by default. Leave it off to keep the usual Train/Test
split of the uploaded file. Turn it on only when you want to fit on 100% of
that file and score pipelines on a labeled External file (duration + event
required). In that mode Results cards pair Train with External, ranking uses
External C-index, and there is no internal Test split. Do not treat Train
scores as generalization.

Which metrics appear depends on the survival model — Kaplan–Meier shows median
survival; Nelson–Aalen shows cumulative hazard; Cox / RSF / AFT show discrimination
metrics when computed.

────────────────────────────────────────────────────────────
HOW TO CHOOSE A PIPELINE (DO NOT RANK BY C-INDEX ALONE)
────────────────────────────────────────────────────────────
C-index and td-AUC measure discrimination: how well the model ranks who fails
first (“Who is higher risk?”). They do not tell you whether predicted risks are
the right size (“Is the chance of an event by day t accurate?”).

Mean Calibration, Calibration Slope, and Integrated Calibration Index (ICI)
measure calibration — whether absolute predicted risks match observed outcomes.

A pipeline can look strong on Test C-index while still having poor calibration
(Mean Cal far from 1, Slope far from 1, or high ICI). That model may rank
patients well but give unreliable absolute risks or survival probabilities.

Recommended selection order when absolute risk matters
  1. Prefer pipelines with Mean Calibration near 1, Calibration Slope near 1,
     and lower ICI (use Results cards and Visualization Mean Cal / Slope / ICI
     comparison bars across pipelines).
  2. Among those well-calibrated options, prefer higher Test (or External, when
     Train on all data is selected) Harrell / Uno C-index (and td-AUC if
     decisions are horizon-specific).
  3. Use Integrated Brier Score (lower) as an overall check of probabilistic
     accuracy (discrimination + calibration together).

When ranking alone is enough (ordering patients, no absolute % risk needed),
Test C-index can be the primary metric — still check that train/test gaps are
not extreme.

Practical reading of calibration values
  • Mean Calibration ≈ 1 is ideal (KM observed incidence / mean predicted risk).
    Values < 1 ≈ over-predicting events; > 1 ≈ under-predicting events.
  • Calibration Slope ≈ 1 is ideal (Cox coefficient on CLL of predicted risk);
    slope > 1 often means predictions are too flat; slope < 1 too extreme.
  • ICI ≈ 0 is ideal (lower is better; Austin Cox+RCS absolute calibration error).

A slightly lower C-index with clearly better Slope / ICI is often the better
final choice for clinical absolute-risk use than the single highest C-index row.

────────────────────────────────────────────────────────────
DISCRIMINATION METRICS (COVARIATE MODELS)
────────────────────────────────────────────────────────────

HARRELL C-INDEX (CONCORDANCE INDEX)
  What it is: Measures how well predicted risk ranks subjects by time-to-event.
  A pair is concordant if the subject who died earlier had higher predicted risk.
  Range: 0 to 1 (higher is better; 0.5 ≈ random ranking).
  Why we use it: Standard summary of discriminative ability for survival models
  with covariates (Cox, RSF, AFT, DeepSurv, etc.).
  Caution: Sensitive to censoring pattern; does not measure calibration.

UNO C-INDEX
  What it is: Modified concordance index that adjusts for censoring using inverse
  probability of censoring weights.
  Range: 0 to 1 (higher is better).
  Why we use it: Can be more appropriate than Harrell C-index when censoring differs
  substantially between groups or splits.
  Caution: Requires sufficient follow-up; interpret alongside Harrell C-index.

INTEGRATED BRIER SCORE (IBS)
  What it is: Integrates the Brier score (calibration + discrimination error in
  predicted survival probabilities) over time.
  Range: 0 to 1 (lower is better).
  Why we use it: Combines calibration and sharpness of survival predictions across
  the follow-up horizon — lower IBS means better overall probabilistic accuracy.
  Caution: Depends on the time grid used for integration.

MEAN CALIBRATION (CALIBRATION-IN-THE-LARGE)
  What it is: Ratio of Kaplan–Meier cumulative incidence at horizon t to the
  average predicted event risk mean(1 − Ŝ(t)) on the evaluation cohort.
  Formula: KM_incidence(t) / mean(p), with p = 1 − Ŝ(t).
  Ideal: ≈ 1. Values < 1 = over-predicting events; > 1 = under-predicting.
  Why we use it: Detects overall bias in predicted risks with proper censoring
  handling via KM (Steyerberg / clinical prediction practice).

CALIBRATION SLOPE
  What it is: Coefficient from a Cox model that uses complementary log-log of
  predicted risk CLL(p) = log(−log(1 − p)) as the only covariate on the
  evaluation set (Steyerberg). Averaged across evaluation horizons.
  Ideal: ≈ 1. Slope < 1 often indicates overfitting (predictions too extreme);
  slope > 1 indicates under-dispersed / underfit predictions.
  Why we use it: Quantifies whether predicted risk spreads match observed hazards.

INTEGRATED CALIBRATION INDEX (ICI)
  What it is: Mean absolute difference between predicted event probabilities and
  risks from a Cox model on natural cubic splines of CLL(p) evaluated at t
  (Austin et al. 2020; pure-Python Cox+RCS). Averaged across horizons in the
  summary column; Visualization ICI bars can show Average or one chosen horizon.
  ICI is a numeric summary; Visualization Calibration plots show the related
  binned predicted risk vs KM incidence curves separately.
  Range: >= 0 (lower is better). Ideal ≈ 0.
  Why we use it: Summarizes absolute calibration error across the predicted-risk
  distribution.
  Caution: Needs enough events and risk variation; unavailable without S(t)
  (e.g. SSVM). Falls back to LOWESS-on-binary ICI only if Cox+RCS fails.

TIME-DEPENDENT AUC (td-AUC at 1y, 2y, …)
  What it is: Area under the ROC curve for event vs non-event status at a fixed
  horizon (e.g. 1 year), using predicted risk or survival probability.
  Range: 0 to 1 (higher is better).
  Why we use it: Shows discriminative ability at clinically meaningful time points.
  When to use: When decisions depend on who is at highest risk by a specific deadline.

────────────────────────────────────────────────────────────
DESCRIPTIVE METRICS (NON-COVARIATE MODELS)
────────────────────────────────────────────────────────────

MEDIAN SURVIVAL (KAPLAN–MEIER)
  What it is: Time at which the Kaplan–Meier survival curve reaches 50% (S(t) = 0.5).
  Units: Same as duration/time column (e.g. days, months).
  Why we use it: Simple summary of central tendency for survival in the cohort.
  Caution: Undefined if the KM curve never drops below 50%; not comparable across
  models with covariates in the same way as C-index.

CUMULATIVE HAZARD (NELSON–AALEN)
  What it is: Nelson–Aalen estimate of cumulative hazard H(t) for the cohort.
  Why we use it: Descriptive summary for Nelson–Aalen pipelines; relates to the
  hazard rate over time.
  Caution: Descriptive only — no covariate adjustment.

────────────────────────────────────────────────────────────
MODEL-FIT METRICS (TRAINING DATA; ONE VALUE PER PIPELINE)
────────────────────────────────────────────────────────────

COX PROPORTIONAL HAZARDS
  Partial likelihood ratio statistic / p-value — Global test of model fit vs null.
  Cox AIC / BIC (partial) — Information criteria for model comparison (lower is better).
  Cox Schoenfeld global p-value — Test of proportional hazards assumption; small
  p-value suggests PH may be violated.

AFT MODELS (WEIBULL, LOG-NORMAL, LOG-LOGISTIC)
  AIC / BIC — Information criteria on the training fit (lower is better).

RANDOM SURVIVAL FOREST (RSF)
  RSF OOB C-index — Out-of-bag concordance from the forest fit on training data.

────────────────────────────────────────────────────────────
COHORT COMPARISON (TRAIN VS TEST)
────────────────────────────────────────────────────────────
These compare survival experience between the training and testing cohorts — not
model performance directly.

LOG-RANK / WILCOXON / TARONE-WARE
  Statistic and p-value for whether train and test survival curves differ
  significantly. Large p-value suggests similar cohort composition; small p-value
  warns that train/test may not be exchangeable for generalisation.

────────────────────────────────────────────────────────────
QUICK COMPARISON GUIDE
────────────────────────────────────────────────────────────
  Goal                              | Metrics to prioritise
  ----------------------------------|----------------------------------
  Rank covariate models             | Harrell C-index, Uno C-index (Test)
  Probabilistic accuracy            | Integrated Brier Score (lower)
  Overall risk bias                 | Mean Calibration (≈ 1, O/E ratio)
  Prediction extremity              | Calibration Slope (≈ 1, Cox on CLL)
  Absolute calibration error        | Integrated Calibration Index (lower)
  Risk by fixed horizon             | td-AUC at configured horizons
  Descriptive cohort summary        | Median survival (KM), cumulative hazard (NA)
  Cox model adequacy                | Schoenfeld p-value, AIC/BIC
  Train vs test cohort similarity   | Cohort comparison p-values
  Choose a final pipeline           | Calibration (Mean Cal ≈ 1, Slope ≈ 1,
                                    | lower ICI) first when absolute risk matters;
                                    | then Test C-index / td-AUC among those options.
                                    | Do not rank by C-index alone.

────────────────────────────────────────────────────────────
NOTES
────────────────────────────────────────────────────────────
• Metrics are computed after the full pipeline (cleaning, imputation, scaling,
  feature selection, survival model).
• Evaluation horizons are chosen on File Selection (Clinical 1y–5y, short-term,
  auto from follow-up, or custom days) and apply to td-AUC, IBS, and calibration.
• Higher is better for C-index and td-AUC; lower is better for IBS, ICI, and AIC/BIC.
• Mean Calibration ideal ≈ 1 (KM / mean predicted risk); Calibration Slope ideal ≈ 1.
• No single metric captures discrimination, calibration, and fit — use several together.
• Do not choose the final pipeline by Test C-index alone when you need absolute
  risks or survival probabilities; balance C-index with Mean Calibration, Slope,
  and ICI (see “How to choose a pipeline” above). Visualization Mean Cal / Slope /
  ICI bars help compare pipelines side by side.
"""


def get_survival_results_metric_explanations() -> str:
    """Return the full metric-explanations text for the Results section dialog."""
    return SURVIVAL_RESULTS_METRIC_EXPLANATIONS


SURVIVAL_VISUALIZATION_PLOT_EXPLANATIONS = """SURVIVAL VISUALIZATION — PLOT EXPLANATIONS
What each chart shows and why you would generate it

────────────────────────────────────────────────────────────
HOW TO USE THE VISUALIZATION SECTION
────────────────────────────────────────────────────────────
Load Final_Results.csv in the Results section first.

• Single Pipeline — choose one survival model and one pipeline combination,
  then open model-specific curves grouped by purpose: Discrimination, Calibration,
  Clinical Utility, Risk Stratification, and Cohort & Model Output Description
  (plus Baseline Curves for Kaplan–Meier / Nelson–Aalen). AFT diagnostics appear
  inside Calibration and Risk Stratification when the selected model is AFT.
• Pipelines Comparison — two tabs:
  – Pipelines in One Plot: add two or more pipeline combinations, then open metric
    charts (Harrell/Uno C-index, mean td-AUC, IBS, Mean Calibration, Slope, ICI)
    or overlay plots (td-AUC vs Time, Calibration vs Time, Decision Curve, Risk vs Duration) for the
    split chosen in Results to display. Risk vs Duration puts every selected
    combo on one scatter (filled = event, open = censored). Use Pipeline and
    Show selected only to isolate one combination when the overlay is crowded.
    Page size / Combinations limits how many combos are drawn at once.
  – Side by Side: add two or more model-specific pipeline combinations, choose
    Results to display (Train / Test / Train & Test / Train & Test & External /
    Test & External), then open the same plot type for each combo in a scrollable
    grid (Risk Group KM, Calibration Plot, Decision Curve, Mean Calibration / Slope / ICI bars,
    discrimination / C-index bars, risk distributions, Risk vs Duration,
    AFT diagnostics when shared by all selections). Risk vs Duration shows at
    most two pipeline plots per row. KM and Nelson–Aalen are excluded here (cohort
    baselines, not per-combo models) — use Single Pipeline for those.

Plots are saved during your survival search under <output>/<Survival Model>/.
Re-run the search if PNG exports are missing.

Some diagnostics are generated on train, some on test, and some on both.
Use Results to display (Train / Test / Train & Test / External options) to
choose the split — the same plot buttons stay in place, like Classification.
Plots that do not exist for the selected split are disabled.

On Plot Analyzer, the Data combo switches the split for plots that support it.

────────────────────────────────────────────────────────────
KAPLAN–MEIER PIPELINE PLOTS
────────────────────────────────────────────────────────────

KAPLAN–MEIER
  What it shows: Kaplan–Meier survival curve S(t) for the split chosen in
  Results to display (Train, Test, or Train & Test overlay).
  Why generate it: Visualise survival experience and censoring on each split.
  Interpretation: Step function decreasing over time; tick marks indicate censored subjects.

MEDIAN SURVIVAL
  What it shows: Median survival times for the selected split(s).
  Why generate it: Numeric summary alongside KM curves.

────────────────────────────────────────────────────────────
NELSON–AALEN PIPELINE PLOTS
────────────────────────────────────────────────────────────

NA / NELSON–AALEN
  What it shows: Nelson–Aalen cumulative hazard H(t) for the split chosen in
  Results to display (same options as Kaplan–Meier).
  Why generate it: Hazard-oriented view of the cohort; complements KM for descriptive models.
  Interpretation: Generally non-decreasing step function; steeper slope = higher event rate.

────────────────────────────────────────────────────────────
COVARIATE MODEL PLOTS (COX, RSF, AFT, DEEPSURV, …)
────────────────────────────────────────────────────────────

RISK GROUP KM
  What it shows: Kaplan–Meier curves for low vs high predicted risk groups.
  How groups are defined: the cut is the median of training-set predicted risk;
  that same threshold is applied to test and external (not each split's own median).
  Why generate it: See whether the model separates cohorts with different survival —
  good models show clear separation. At-risk counts under the plot show how many
  subjects remain in each group over time.
  When to use: Validating discrimination beyond C-index alone.
  Note: Use Results to display to view Train, Test, External, or combined panels.

RISK SCORE DISTRIBUTION
  What it shows: Histogram of predicted event risk r(T)=1−S(T) for the split
  chosen in Results to display (Train, Test, External, or overlaid combinations).
  Why generate it: Inspect whether predicted event probabilities are well spread,
  skewed, or shifted between splits — complements discrimination metrics.
  Interpretation: Values are on [0, 1]. Higher = higher probability of the event
  by time T. Not the model-native ranking score (Cox partial hazard, AFT −E[T], …).
  Note: Requires predicted S(t). Unavailable for SSVM. Re-run search after this
  change so train/test/external S(t) caches are written.

RISK VS DURATION
  What it shows: Scatter of predicted event risk r(T) vs follow-up time
  (red = event, gray = censored) for the split in Results to display.
  Train / Test / External each use that cohort’s S(t) cache; combined
  splits appear as side-by-side panels on Single Pipeline.
  Pipelines in One Plot overlays all selected combos on one scatter (distinct
  colors). Choose a combo in Pipeline and tick Show selected only to plot
  that combination alone.
  Why generate it: Visual check that higher event risk aligns with shorter
  times and events. Train is in-sample (can look optimistic); Test and
  External are the evaluation views.

CALIBRATION PLOT
  What it shows: Predicted vs observed event risk at evaluation horizons for the
  split chosen in Results to display (Train, Test, or External).
  View: KM risk-quantile points with optional 95% CI whiskers, overlaid with a
  continuous Cox+RCS calibration curve (Austin). Use Whiskers / Shadow below the
  plot to hide point CIs or show a bootstrap 95% band around the smooth curve.
  Use the Bins control to choose 5 or 10 quantile groups for the points.
  Why generate it: Assess whether predicted risks match empirical incidence — calibration
  quality, not just ranking.
  Note: Train is in-sample (can look optimistic). Prefer Test / External when judging
  whether predicted risks are trustworthy. Re-run search to refresh saved PNGs;
  live Visualization redraws from the cache.

DECISION CURVE (stdca)
  What it shows: Vickers standardized decision-curve analysis at one evaluation
  horizon T. Predicted risk is r(T) = 1 − S(T). Among patients with r(T) ≥ p_t,
  Kaplan–Meier cumulative incidence by T estimates the event rate; net benefit
  is that rate minus the false-positive cost p_t/(1−p_t). Treat-all uses KM
  incidence of the whole split; treat-none is 0.
  Time combo (default ~1y, same as Calibration) picks T. Min/Max threshold,
  Y limits, Smooth, and Show (net benefit vs interventions avoided) are
  draw-time only — they do not re-run search.
  Why generate it: Decide whether using the model to treat high-risk patients
  beats treat-all or treat-none at a clinically chosen threshold.
  Note: Requires predicted S(t). Hidden for Survival SVM. Not written to
  Final_Results.csv. Re-run survival search in a new output folder after this
  feature was added so plot_cache includes the arrays. Single event vs censor
  only (no competing-risk Fine–Gray / CIF).

BOOTSTRAP CONFIDENCE INTERVALS
  What they are: Percentile bootstrap 95% CIs for reported survival metrics (Harrell/Uno
  C-index, td-AUC, IBS, Mean Calibration / Slope / ICI). Evaluation subjects are resampled
  with replacement; model predictions are indexed with the same resample (no refit).
  Where to set: Parameter Tuning → Bootstrap CIs. Default off. Iterations = bootstrap
  draws (any integer >= 1). Enable and re-run search to write CI columns.
  Results: columns such as ``Harrell C-index 95% CI | Test`` = ``[low, high]``.
  Tables show the point estimate; View Details and CSV keep the interval.
  Plots: C-indices Summary, td-AUC vs Time, and Calibration vs Time
  show asymmetric error bars from those CIs when present (Test and External by default;
  Train only if train bootstrap was enabled). Other plots (KM, calibration curves,
  risk histograms) are unchanged.

MEAN CALIBRATION / CALIBRATION SLOPE / ICI
  What they show: Separate Train / Test / (External) bar charts across pipeline combinations
  for each calibration summary metric (same layout as Mean Calibration bars).
  Why generate them: Compare calibration quality one metric at a time — spot miscalibration
  and train/test/external drift without mixing scales.
  Ideals: Mean Calibration ≈ 1, Calibration Slope ≈ 1, ICI ≈ 0 (lower better).
  Time: Use the Time combo. Default Average is the unweighted mean of finite per-horizon
  values (the Final_Results summary columns). Pick 1y, 2y, … to compare pipelines at one
  evaluation horizon. Calibration vs Time still shows all three metrics vs time for one pipeline.
  Note: Requires predicted S(t); not available for SSVM. Metric bars are drawn live in
  Visualization from Final_Results.csv (not written as PNGs during search).

CALIBRATION VS TIME
  What it shows: Three side-by-side line plots — Mean Calibration, Calibration Slope, and
  ICI at each evaluation horizon (1y–5y) for the selected pipeline and the split chosen
  in Results to display (Train, Test, or both). Ideal reference lines
  are 1 (Mean Cal, Slope) and 0 (ICI). Whiskers on each point are bootstrap 95% CIs
  when Parameter Tuning enabled them (eval-set resample; predictions not refit).
  Use Connect points / CI whiskers in the plot toolbar to hide the joining line
  or the bootstrap interval lines.
  Pipelines in One Plot offsets pipelines slightly at each year so the intervals stay readable.
  Why generate it: See how calibration changes with follow-up time — not just the average.
  Note: Drawn live in Visualization from per-horizon columns in Final_Results.csv.

TD-AUC VS TIME
  What it shows: Time-dependent (cumulative/dynamic) AUC at each File Selection
  evaluation horizon for the selected pipeline — the same times used for td-AUC
  columns in Final_Results.csv (typically 1y–5y, clipped to follow-up).
  The split follows Results to display (Train, Test, or overlaid Train & Test).
  Markers are sksurv cumulative_dynamic_auc values; the dashed line is the mean
  of those finite horizons (not a dense integral over every day). Chance = 0.5.
  Whiskers are bootstrap 95% CIs when present. Use Connect points / CI whiskers in
  the plot toolbar to hide the joining line or the interval lines. Pipelines in One Plot
  dodges pipelines
  at each year so overlapping intervals remain visible.
  Why generate it: See whether discrimination holds at short vs long follow-up —
  C-index is one number; this shows the time profile.
  Note: Drawn live in Visualization from AUC {{horizon}} | Train/Test columns.
  Unavailable if scikit-survival was missing at search time (columns empty).

CENSORING TIMELINE
  What it shows: Timeline of events and right-censoring for test subjects
  (and external when available).
  Why generate it: Understand follow-up patterns and censoring that affect metric reliability.
  Note: One shared plot per split for the whole search — independent of model /
  feature selection / scaling / imputation.

DISCRIMINATION METRICS
  What it shows: Harrell C-index, Uno C-index, and integrated Brier score for the pipeline.
  Why generate it: Visual summary of metrics also shown in Results cards.

C-INDEX BAR
  What it shows: Harrell C-index train vs test across pipeline combinations for the
  selected survival model type.
  Why generate it: Compare many pipelines at once — spot overfitting (train >> test).

AFT QQ PLOT (AFT MODELS ONLY)
  What it shows: QQ plot comparing Kaplan–Meier vs fitted AFT survival times.
  Why generate it: Check distributional fit of the parametric AFT model.
  Note: Uses the cohort chosen in Results to display (Train / Test / External).

AFT PROBABILITY P–P PLOT (AFT MODELS ONLY)
  What it shows: P–P plot: KM vs mean predicted survival probability.
  Why generate it: Calibration-style check for AFT on the selected split(s).

AFT ACCELERATED TIMELINE (AFT MODELS ONLY)
  What it shows: Survival curves for low / median / high expected-time profiles.
  Why generate it: Illustrate how covariate profiles shift survival under the AFT model.

ALL SAVED PLOTS
  What it shows: Every PNG produced for the selected pipeline combination.
  Why generate it: Browse full diagnostic output without opening folders manually.

────────────────────────────────────────────────────────────
QUICK GUIDE — WHICH PLOT TO OPEN?
────────────────────────────────────────────────────────────
  Goal                              | Start with
  ----------------------------------|----------------------------------
  Descriptive cohort survival       | KM or NA curves (Train / Test)
  Model separates risk groups       | Risk Group KM
  Risk score spread / shift         | Risk Dist. (Results to display)
  Risk vs follow-up pattern         | Risk vs Duration
  Calibration of S(t|x)             | Calibration Plot
  Calibration summary numbers       | Mean Calibration / Slope / ICI
  Calibration vs follow-up time     | Calibration vs Time (Results to display)
  Discrimination vs follow-up time  | td-AUC vs Time (Results to display)
  Rank many pipelines               | Mean Cal / Slope / ICI
  Compare discrimination vs time    | td-AUC vs Time (Pipelines in One Plot)
  Compare calibration vs time       | Calibration vs Time (Pipelines in One Plot)
  Understand censoring              | Censoring Timeline
  AFT distributional fit            | AFT QQ / P–P plots

────────────────────────────────────────────────────────────
NOTES
────────────────────────────────────────────────────────────
• Kaplan–Meier and Nelson–Aalen are descriptive — no covariate plots beyond cohort curves.
• Censoring timeline uses the test cohort by design.
• Calibration follows Results to display (Train / Test / External).
• AFT QQ / P–P / timeline plots follow Results to display (Train / Test / External).
• For metric definitions (C-index, IBS, etc.), see Metric Explanations in Results.
"""


def get_survival_visualization_plot_explanations() -> str:
    """Return the full plot-explanations text for the Visualization section dialog."""
    return SURVIVAL_VISUALIZATION_PLOT_EXPLANATIONS


SURVIVAL_INTERPRETABILITY_METHOD_EXPLANATIONS = """SURVIVAL INTERPRETABILITY — METHOD EXPLANATIONS
What each explainability method does and how to use it

────────────────────────────────────────────────────────────
HOW TO USE THE INTERPRETABILITY SECTION
────────────────────────────────────────────────────────────
Upload a fitted survival pipeline (.pkl) with matching train/test feature CSVs that
include duration and event columns (selected-features exports from your search).

Choose an interpretability method compatible with your detected survival model, set
how many features to display, then open a plot.

Survival explanations target predicted risk scores and/or horizon event
probability 1−S(t|x) at evaluation days — not classification labels or ordinary
regression targets. Positive local attributions mean higher event risk
(worse prognosis), matching risk-score / hazard language.

Kaplan–Meier and Nelson–Aalen are descriptive (no covariates) — interpretability
methods are not available for those models. Use Visualization for KM / NA curves.

Prefer test-set explanations when judging generalisation.

────────────────────────────────────────────────────────────
SURVIVALLIME
────────────────────────────────────────────────────────────
  What it is (Native): The published SurvLIME algorithm (Kovalev, Utkin &
  Kasimov, 2020) — explains one instance with a locally-weighted Cox
  proportional-hazards surrogate fit over the whole cumulative hazard curve,
  not just one time point. Coefficients b describe H_cox(t|x)=H0(t)·exp(bᵀx).
  Positive b → higher hazard (risk-like). b are local surrogate weights: with
  the Nelson-Aalen baseline and no intercept (as published) they are usually
  smaller than the model's own effects, so exp(b) is not a hazard ratio of the
  model. Read the sign and ranking, not the size. Implemented from scratch
  (numpy/scipy + Nelson-Aalen baseline hazard) to avoid the GPL license of
  the only third-party SurvLIME package.
  Available plots: Cox Surrogate Coefficients, Coefficient Table.

  What it is (LIME approximation): Ordinary LIME regression on predicted
  event probability 1−S(t|x) at one evaluation horizon (days from the run —
  File Selection / Final_Results; short-term studies show 30d, 90d, …).
  Positive weight → higher event risk at that horizon.
  Available plots: Local Cox Surrogate (coefficients), Local Survival Plot,
  and Local Tables — each row has its own Instance + ID; pick a horizon from
  the Time combo, then Show Plot / Show Table.
  Caution: One horizon per plot; prefer the Native plots when available.

────────────────────────────────────────────────────────────
PERMUTATION IMPORTANCE
────────────────────────────────────────────────────────────
  What it is: Shuffles each feature and measures drop in concordance (C-index).
  Why use it: Model-agnostic global ranking for survival performance.
  Available plots: Feature Importance.
  Caution: Correlated features may share importance.

────────────────────────────────────────────────────────────
PARTIAL DEPENDENCE PLOT (PDP)
────────────────────────────────────────────────────────────
  What it is: Average predicted risk score, or average predicted event
  probability 1−S(t) at a chosen evaluation horizon (from the run’s day list),
  as one or two features vary.
  Why use it: Marginal effect direction — e.g. does risk / event probability
  increase with a biomarker?
  Available plots: Single/Two Feature PDP, PDP Grid (risk score);
  Event probability 1−S(t) via Time combo + PDP Plot for a chosen evaluation day.

────────────────────────────────────────────────────────────
ICE (Individual Conditional Expectation)
────────────────────────────────────────────────────────────
  What it is: Per-instance curves showing how predicted risk score, or predicted
  event probability 1−S(t) at a chosen evaluation horizon, changes as one
  feature varies.
  Why use it: Heterogeneity hidden by PDP averages.
  Available plots: ICE Plot (risk score); Event probability 1−S(t) via
  Time combo + ICE Plot for a chosen evaluation day.

────────────────────────────────────────────────────────────
SURVSHAP+ (TIME-DEPENDENT SurvSHAP(t))
────────────────────────────────────────────────────────────
  What it is: Compute runs the published SurvSHAP(t) algorithm (Krzyzinski,
  Spytek, Baniecki & Biecek, 2023) via the MIT-licensed `survshap` package —
  genuine Shapley-value attributions over the evaluation-time grid for the
  Explain-on cohort (or a user-chosen sample). Values are reported for event
  probability 1−S(t) (positive = higher event risk). This matches the reference
  SurvSHAP(t) workflow (not a separate Kernel-SHAP-on-horizons Compute path).

  Speed lever (Explainer Configuration box):
  • Patients: All vs Sample of N — Sample is faster and shows fewer dots on
    Summary / Dependence; All explains every row in the Explain-on split.
  Background samples and parallel workers are managed automatically (reduced
  for RSF / Extra Survival Trees and for large/slow models) — not user-editable.

  Save / Load (Compute SurvSHAP(t) row):
  • Save SHAP Values writes one file named `{combo_stem}_SurvSHAP_{split}.npz`
    (for example IQR_…_DeepSurv_SurvSHAP_test.npz). JSON metadata is stored
    inside the .npz — there is no separate .json sidecar.
  • Load SHAP Values restores those matrices without running Compute again,
    then enables Global and Local plots for the samples stored in the file.
  • The file name must match the current File Upload combo and Explain-on split.
    A file saved for a different model or split is rejected and is not loaded.
  • If you Compute and then close the GUI, change combo, or clear files without
    saving, you are prompted to Save, Don't save, or Cancel.

  Automatic cache: After a successful Compute, values are also saved under
  `{results_folder}/Interpretability/SurvSHAP/` and reloaded on Compute when the
  fingerprint matches (pipeline, features, horizons, Explain-on split, sample
  settings). Use Save / Load SHAP Values for a portable copy you choose.

  Why use it: See how features shift event risk over time — survival-native XAI
  aligned with the SurvSHAP(t) paper.

  Available plots: SHAP Summary / Waterfall per selected horizon,
  SHAP Summary (Integrated — aggregated SurvSHAP(t)), Dependence (integrated
  time; original / pre-scale feature units), Mean |SHAP| Heatmap,
  Mean |SHAP| vs Time; Local Waterfall and Time-dependent SHAP(t)
  lines / variable importance (reuse Compute or a loaded .npz when available).

  Caution: Can be slow on large cohorts, especially RSF / Extra Survival Trees —
  prefer Sample for a first look. Requires duration/event CSVs. Save SHAP Values
  after a long Compute so you do not have to run it again.

────────────────────────────────────────────────────────────
COX COEFFICIENTS (COX PH ONLY)
────────────────────────────────────────────────────────────
  What it is: Intrinsic Cox interpretability — β coefficients, hazard ratios exp(β),
  and 95% confidence intervals from the fitted lifelines CoxPHFitter.
  Why use it: Standard clinical reporting (HR + CI); fast, no perturbation.
  Available plots: Hazard Ratio Forest, Coefficient Bar (β), Coefficient Table.
  Caution: Assumes proportional hazards; linear log-hazard effects.

────────────────────────────────────────────────────────────
AFT ACCELERATION FACTORS (AFT MODELS ONLY)
────────────────────────────────────────────────────────────
  What it is: Acceleration factors and coefficients from Weibull / Log-Normal /
  Log-Logistic AFT fits.
  Why use it: Direct time-scale interpretation (how covariates stretch or compress time).
  Available plots: Acceleration Factor Forest, Coefficient Bar (β), Coefficient Table.

────────────────────────────────────────────────────────────
MODEL-SPECIFIC AVAILABILITY
────────────────────────────────────────────────────────────
  Cox PH        — SurvivalLIME, Permutation, PDP, ICE, SurvSHAP + Cox Coefficients
  AFT models    — Same global methods + AFT Acceleration Factors
  RSF / Extra Trees / SGBM / DeepSurv — SurvivalLIME, Permutation, PDP, ICE, SurvSHAP
  SSVM          — SurvivalLIME, Permutation, PDP, ICE (no SurvSHAP: SSVM has no S(t))
  Kaplan–Meier / Nelson–Aalen — No interpretability (descriptive only)

  Note: Risk-score SHAP / Kernel SHAP / LIME are not offered in Survival Interpretability;
  use SurvSHAP and SurvivalLIME for survival-native local explanations.

  Risk-score diagnostics (histograms, risk vs duration, KM by risk group) are in the
  Visualization section — not Interpretability.

────────────────────────────────────────────────────────────
QUICK GUIDE — WHICH METHOD TO TRY?
────────────────────────────────────────────────────────────
  Goal                              | Start with
  ----------------------------------|----------------------------------
  Clinical HR reporting (Cox)       | Cox Coefficients
  Time-scale effects (AFT)          | AFT Acceleration Factors
  Global feature ranking            | Permutation Importance
  Explain one patient locally       | SurvivalLIME, SurvSHAP
  Event risk at chosen horizons (d) | SurvivalLIME, SurvSHAP
  Validate risk stratification      | Visualization → Risk Group KM, Risk vs Duration
  Time-varying feature effects      | SurvSHAP horizon heatmap

────────────────────────────────────────────────────────────
NOTES
────────────────────────────────────────────────────────────
• Upload CSVs with duration and event columns matching your search export.
• SurvSHAP: Save SHAP Values after Compute; Load SHAP Values later for the same
  combo — a file that does not match the current combo is not loaded.
• For metric definitions (C-index, IBS, etc.), see Metric Explanations in Results;
  for KM / calibration plots, see Plot Explanations in Visualization.
• Interpretability explains the loaded model on uploaded data — not a substitute
  for independent external validation unless you upload external features.
"""


def get_survival_interpretability_method_explanations() -> str:
    """Return the full method-explanations text for the Interpretability section dialog."""
    return SURVIVAL_INTERPRETABILITY_METHOD_EXPLANATIONS

# -*- coding: utf-8 -*-
"""
Plain-language explanations for classification metrics (Results), plots (Visualization),
and interpretability methods (Interpretability).

Each entry describes what the metric, chart, or method shows, how to interpret it, and
why it is useful when comparing pipelines or explaining model behaviour.
"""

CLASSIFICATION_RESULTS_METRIC_EXPLANATIONS = """CLASSIFICATION RESULTS — METRIC EXPLANATIONS
What the numbers on each pipeline card mean

────────────────────────────────────────────────────────────
HOW TO READ THE RESULTS CARDS
────────────────────────────────────────────────────────────
Each pipeline combination shows metrics on the training split (left) and the
held-out test split (right). Training scores describe fit on data the model saw
during tuning; test scores estimate performance on new, unseen data.

Prefer test metrics when choosing a pipeline. Large gaps between train and test
often suggest overfitting.

Optional extra setting (Data Splitting): "Train on all data (evaluate on
External only)" is off by default. Leave it off to keep the usual Train/Test
split of the uploaded file. Turn it on only when you want to fit on 100% of
that file and score pipelines on a labeled External file. In that mode Results
cards pair Train with External, ranking uses External metrics, and there is no
internal Test split. Do not treat Train scores as generalization.

────────────────────────────────────────────────────────────
ONE DECISION THRESHOLD (BINARY HARD-LABEL SCORES)
────────────────────────────────────────────────────────────
For two-class problems, Accuracy, Balanced Accuracy, Precision (PPV), Recall
(Sensitivity), F1-score, Specificity, NPV, MCC, Cohen's kappa, and the confusion
matrix all use the same probability cut p_t. That cut is chosen on Train
(Youden, prevalence, a manual value, or 0.5) and then frozen for Test and
External. A sample is positive if P(positive) ≥ p_t.

Recall and Sensitivity are the same number — QuadML reports Recall
(Sensitivity), not two scores. Precision is also called PPV. NPV is the
negative-class counterpart of PPV (of predicted negatives, how many are truly
negative).

Multi-class runs use argmax (no p_t). Threshold-free metrics — ROC-AUC,
PR-AUC / average precision, log loss, Brier, ECE, and the decision curve —
do not use this hard-label cut.

Set the method on File Selection → Decision Threshold. Re-run search to apply
a different cut.

────────────────────────────────────────────────────────────
BOOTSTRAP CONFIDENCE INTERVALS
────────────────────────────────────────────────────────────
Optional 95% percentile CIs for scalar metrics (Accuracy, ROC-AUC, F1, …).
Enable Bootstrap CIs on Parameter Tuning and re-run search. QuadML resamples
the evaluation split with replacement and reuses stored predictions — it does
not refit models or retune the Train-locked p_t. Train, Test, and External
(when present) get intervals. Curves, confusion matrices, and heatmaps do not.

Final_Results.csv stores compact cells such as Accuracy 95% CI Test = [low, high].
Results tables show the point estimate; View Details appends [low, high] when
those columns exist. Metric bar charts can show CI whiskers.

────────────────────────────────────────────────────────────
CORE CLASSIFICATION METRICS
────────────────────────────────────────────────────────────

ACCURACY
  What it is: The fraction of predictions that are correct (true positives +
  true negatives divided by all samples). Binary labels come from the Train-
  locked decision threshold (see above); multi-class uses argmax.
  Range: 0 to 1 (higher is better).
  Why we use it: Easy to interpret as overall correctness.
  Caution: Misleading when classes are imbalanced — a model that always predicts
  the majority class can look accurate while failing on the minority class.

BALANCED ACCURACY
  What it is: The unweighted average of per-class recall (sensitivity). For
  binary tasks this equals (sensitivity + specificity) / 2 from the same
  confusion matrix as the other hard-label scores. For multi-class it averages
  recall across all K classes.
  Range: 0 to 1 (higher is better).
  Why we use it: Fairer than accuracy when class frequencies are uneven; each
  class contributes equally.
  Caution: Still ignores precision; combine with F1, MCC, or per-class metrics.

ROC-AUC (Area Under the ROC Curve)
  What it is: Measures how well the model ranks positive examples above negative
  ones across all classification thresholds. Based on the Receiver Operating
  Characteristic (ROC) curve.
  Range: 0 to 1 (higher is better; 0.5 ≈ random guessing for binary tasks).
  Why we use it: Threshold-independent summary of discriminative ability; widely
  used for binary and multi-class (one-vs-rest) problems.
  Caution: Can be optimistic on highly imbalanced data; combine with precision,
  recall, or MCC.

ROC-AUC OvO (MULTI-CLASS ONLY)
  What it is: One-vs-One ROC-AUC — average AUC over every class pair (class i
  vs class j). Stored as ``ROC-AUC OvO Train/Test/External``.
  Why we use it: Emphasizes pairwise separability between all classes.
  Caution: With many classes there are K(K−1)/2 pairs; rare classes can still
  dominate some pairs.

ROC-AUC Micro (MULTI-CLASS ONLY)
  What it is: Micro-averaged OvR ROC-AUC — pools all one-vs-rest predictions
  into a single ROC/AUC (frequency-weighted). Stored as ``ROC-AUC Micro
  Train/Test/External``.
  Why we use it: Reflects overall ranking performance when larger classes matter
  more.
  Caution: Can hide poor minority-class performance; compare with macro OvR
  (``ROC-AUC Train``) and per-class OvR curves.

PRECISION (PPV)
  What it is: Of all samples predicted as positive, the fraction that are truly
  positive (true positives / (true positives + false positives)). Binary uses
  the same Train-locked cut as the other hard-label scores.
  Range: 0 to 1 (higher is better).
  Why we use it: Important when false alarms are costly (e.g. flagging a patient
  for a risky treatment when they are healthy).
  Also called: Positive predictive value (PPV).

RECALL (SENSITIVITY)
  What it is: Of all truly positive samples, the fraction the model correctly
  identifies (true positives / (true positives + false negatives)). Binary uses
  the same Train-locked cut as the other hard-label scores.
  Range: 0 to 1 (higher is better).
  Why we use it: Important when missing a positive case is costly (e.g. failing
  to detect disease). In binary classification, recall and sensitivity are the
  same quantity — not two different metrics.
  Also called: Sensitivity, true positive rate (TPR).

F1-SCORE
  What it is: Harmonic mean of precision (PPV) and recall (sensitivity) —
  balances both when you need a single score. Same Train-locked labels as those
  two rates.
  Range: 0 to 1 (higher is better).
  Why we use it: Useful when classes are imbalanced and you care about both
  finding positives and avoiding false alarms.
  Formula: 2 × (precision × recall) / (precision + recall).

LOG LOSS (LOGARITHMIC LOSS)
  What it is: Penalises confident wrong predictions; uses predicted probabilities
  rather than hard class labels.
  Range: 0 to +∞ (lower is better; 0 = perfect calibrated probabilities).
  Why we use it: Rewards well-calibrated probability estimates, not just correct
  labels. Two models with the same accuracy can differ in log loss if one is
  overconfident.
  Caution: Sensitive to extreme probability predictions.

BRIER SCORE
  What it is: Mean squared error between predicted probabilities and true
  outcomes. Binary uses positive-class probability; multi-class uses a
  one-vs-rest macro average over classes.
  Range: 0 to 1 (lower is better; 0 = perfect probabilities).
  Why we use it: Calibration-sensitive probability metric that is often easier
  to interpret than log loss.

ECE (EXPECTED CALIBRATION ERROR)
  What it is: Difference between model confidence and empirical accuracy across
  quantile (equal-mass) probability bins, aggregated as a weighted average.
  Range: 0 to 1 (lower is better; 0 = perfectly calibrated).
  Why we use it: Directly measures over-confidence / under-confidence in
  predicted probabilities.
  Caution: Uses the same bins as the Calibration Curve (5 bins if train+test
  has fewer than 1000 samples, otherwise 10). Compare models with the same
  bin setup. Re-run search to refresh ECE after this rule changed.

MCC (MATTHEWS CORRELATION COEFFICIENT)
  What it is: Correlation between observed and predicted binary labels, accounting
  for all four confusion-matrix cells (TP, TN, FP, FN) from the same Train-locked
  (binary) or argmax (multi-class) labels as Accuracy.
  Range: −1 to +1 (+1 = perfect, 0 = random, −1 = total disagreement).
  Why we use it: Balanced measure that works well even with class imbalance,
  unlike accuracy alone.

COHEN'S KAPPA
  What it is: Agreement between predictions and true labels, adjusted for agreement
  that could occur by chance. Uses the same hard labels as Accuracy.
  Range: −1 to +1 (higher is better; 0 ≈ chance-level agreement).
  Why we use it: Helps compare models when baseline class frequencies make raw
  accuracy misleading.

────────────────────────────────────────────────────────────
BINARY-ONLY METRICS (WHEN APPLICABLE)
────────────────────────────────────────────────────────────
These may appear in detailed results or comparison views for two-class problems.

SPECIFICITY
  What it is: Of all truly negative samples, the fraction correctly identified
  (true negatives / (true negatives + false positives)). Taken from the same
  confusion matrix as Recall (Sensitivity) — one Train-locked cut, not a
  separate Youden operating point.
  Range: 0 to 1 (higher is better).
  Why we use it: Complements recall/sensitivity — measures how well the model
  avoids false positives.
  Also called: True negative rate (TNR).

NEGATIVE PREDICTIVE VALUE (NPV)
  What it is: Of all samples predicted as negative, the fraction that are truly
  negative (true negatives / (true negatives + false negatives)). Taken from the
  same Train-locked confusion matrix as Specificity and Precision (PPV).
  Range: 0 to 1 (higher is better).
  Why we use it: Important when a negative call should be trustworthy (e.g.
  ruling out disease so a patient is not treated). Complements Precision (PPV),
  which asks the same question for positive calls.
  Also called: NPV.

────────────────────────────────────────────────────────────
QUICK COMPARISON GUIDE
────────────────────────────────────────────────────────────
  Goal                              | Metrics to prioritise
  ----------------------------------|----------------------------------
  Overall correctness               | Accuracy (if classes balanced)
  Ranking / screening               | ROC-AUC
  Minimise false alarms             | Precision (PPV), Specificity
  Trust a negative call             | NPV
  Minimise missed positives         | Recall (Sensitivity)
  Imbalanced classes                | F1-score, MCC, Cohen's kappa
  Probability quality               | Log loss, Brier, ECE
  Fair train vs test comparison     | Test split metrics

────────────────────────────────────────────────────────────
NOTES
────────────────────────────────────────────────────────────
• Metrics are computed on the split shown (Train or Test) after the full
  pipeline (cleaning, imputation, scaling, feature selection, dimensionality
  reduction, classifier).
• Binary hard-label scores share one Train-locked decision threshold; they are
  not re-cut at 0.5 or at a second Youden point on Test.
• Higher is better for all metrics listed above except log loss, Brier, and ECE
  (lower is better).
• No single metric captures every aspect of model quality — use several together
  and consider your application's costs for false positives vs false negatives.
"""


def get_classification_results_metric_explanations() -> str:
    """Return the full metric-explanations text for the Results section dialog."""
    return CLASSIFICATION_RESULTS_METRIC_EXPLANATIONS


CLASSIFICATION_VISUALIZATION_PLOT_EXPLANATIONS = """CLASSIFICATION VISUALIZATION — PLOT EXPLANATIONS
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
columns (eval-set resample; no refit; frozen p_t). Use CI whiskers in the
toolbar to hide them. Heatmaps, ROC/PR, calibration curves, and confusion
matrices stay point-only.

────────────────────────────────────────────────────────────
PERFORMANCE METRIC CHARTS (ALL PIPELINES)
────────────────────────────────────────────────────────────
These charts compare many pipeline combinations at once — useful for ranking
which cleaning, imputation, scaling, feature-selection, and classifier setups
work best.

ACCURACY CHART
  What it shows: Bar chart of accuracy for every pipeline (train vs test bars).
  Why generate it: Quickly see which pipelines are most often correct overall.
  When to use: Balanced classes and when overall correctness is your main goal.
  Caution: Can hide poor minority-class performance when classes are imbalanced.
  Plot style: Use the Plot style combo (Bar / Lollipop / Dot) in the chart toolbar
  to change how metric values are drawn.

ROC-AUC CHART
  What it shows: Bar chart comparing ROC-AUC (area under the ROC curve) per pipeline.
  Why generate it: ROC-AUC measures ranking ability — how well the model separates
  classes using predicted probabilities, independent of a single threshold.
  When to use: Screening, ranking candidates, or when you will tune the decision
  threshold later. Higher AUC (closer to 1) means better separation.

ROC-AUC OvO / MICRO CHARTS (MULTI-CLASS ONLY)
  What they show: Bar charts comparing one-vs-one (OvO) or micro-averaged ROC-AUC
  across pipelines (train/test/external as selected).
  Why generate them: Macro OvR (ROC-AUC Chart) weights classes equally; Micro
  weights by prevalence; OvO averages pairwise class separation.
  When to use: Multi-class runs after search has written ``ROC-AUC OvO`` /
  ``ROC-AUC Micro`` columns. Hidden for binary results.

CALIBRATION CURVE
  What it shows: Reliability diagram(s) where x = mean predicted probability
  and y = observed frequency (or top-label accuracy for multi-class), with a
  diagonal perfect-calibration reference line. Points are quantile bins
  (about the same number of samples in each bin): 5 bins if the labeled
  dataset (train+test) has fewer than 1000 rows, otherwise 10.
  Why generate it: Checks whether predicted probabilities are trustworthy, not
  just whether class ranking is good.
  When to use: Whenever probabilities inform decisions, risk thresholds, or
  downstream triage.
  Caution: Tied predicted probabilities can collapse some bins. Interpret
  together with ECE and Brier score. Re-run search to refresh cached curves.

DECISION CURVE (binary only)
  What it shows: Net benefit of using the model to decide treatment vs threshold
  probability, compared with treating everyone and treating no one. Optional view:
  net interventions avoided relative to treat-all (Treat All is the zero line;
  Treat None is the net reduction if nobody is treated).
  Why generate it: Clinical guidelines require decision-curve analysis when
  predicted risks will drive a treat / do-not-treat choice. Highest net benefit
  is the preferred strategy at that threshold.
  When to use: After a binary search, on test (and external) splits. Restrict the
  x-axis with min/max threshold (default 0–50%). The y-axis defaults just below
  zero (-0.01) so large negative treat-all values are cropped; set Y min / Y max
  if you need a different window.
  Smooth: optional LOWESS redraw of the lines (same idea as dcurves smooth_frac).
  Off plots the raw cached points — start there. 0.2 is light, 0.5 is the usual
  tutorial setting, 0.8 is heavy. Smoothing does not recompute net benefit; always
  compare a smoothed curve with Off before interpreting a region.
  How to read it: A net benefit of 0.03 at a 20% threshold means the model is
  equivalent to finding 3 extra true cases per 100 patients compared with treating
  none, without extra unnecessary treatments. Train curves can look optimistic;
  prefer test / external.
  Caution: Binary classification only. Visualization replays search-time caches —
  re-run search in a new folder after this feature was added.

CLASS DISTRIBUTION
  What it shows: Bar chart of true-label class counts per selected split
  (train / test / external). When there are few classes (<= 8), a pie chart of
  class shares is shown below each bar panel.
  Why generate it: Makes imbalance visible before interpreting accuracy or
  choosing F1 / MCC / imbalance handling.
  When to use: After loading results, especially if the Results imbalance banner
  or Class distribution text suggests skewed classes.
  Caution: This is label prevalence in the data split — not model predictions.
  Values come from the search class-balance report / plot cache, or from
  confusion-matrix row sums on older runs.

SPECIFICITY CHART (binary classification)
  What it shows: Bar chart of specificity (true negative rate) per pipeline,
  from the same Train-locked confusion matrix as Recall (Sensitivity).
  Why generate it: Shows how well each model avoids false positives.
  When to use: When correctly identifying negative cases matters (e.g. ruling out disease).

NPV CHART (binary classification)
  What it shows: Bar chart of negative predictive value per pipeline, from the
  same Train-locked confusion matrix as Precision (PPV) and Specificity.
  Why generate it: Shows how often a negative prediction is truly negative.
  When to use: When a negative call should be reliable (e.g. clearing a patient).

METRICS COMPARISON (BAR OR LINE)
  What it shows: Several metrics (accuracy, ROC-AUC, precision (PPV), recall
  (sensitivity), F1, etc.) side by side for all pipelines.
  Why generate it: No single metric tells the full story — this gives a balanced overview.
  When to use: Shortlisting pipelines before inspecting detailed diagnostic plots.

RECALL (SENSITIVITY) / PRECISION (PPV) BAR CHARTS
  What they show: Train vs test bars for recall (sensitivity) or precision (PPV)
  across pipelines (or selected pipelines in Compare mode). Recall is the true
  positive rate — there is no separate Sensitivity chart.
  Why generate them: Focus on detection vs false-alarm cost without treating
  Sensitivity as a second number.

F1 / MCC BAR CHARTS
  What they show: Train vs test bars for one metric across pipelines (or selected
  pipelines in Compare mode). Binary F1 uses the same Train-locked labels as
  Precision (PPV) and Recall (Sensitivity).
  Why generate them: Focus on imbalance-aware metrics without the full
  metrics-comparison view.

ACCURACY / ROC-AUC / ROC-AUC OvO / ROC-AUC MICRO / SPECIFICITY / NPV / F1 / MCC /
RECALL (SENSITIVITY) / PRECISION (PPV) HEATMAPS
  What they show: Two-dimensional heatmaps (classifier × feature pipeline) coloured
  by the chosen metric. OvO and Micro heatmaps are multiclass-only.
  Why generate them: Spot patterns — e.g. which classifiers consistently work with
  which Feature Selection × Dimensionality Reduction pairs across the full search grid. On imbalanced runs,
  prefer F1, MCC, Recall (Sensitivity), and Precision (PPV) heatmaps over accuracy
  alone. There is no Sensitivity heatmap (it would duplicate Recall).

PERFORMANCE DISTRIBUTION
  What it shows: Distribution of a metric across all pipelines (spread, central tendency).
  Why generate it: See whether most pipelines cluster at similar quality or a few
  outliers perform much better.

────────────────────────────────────────────────────────────
COMPARE SELECTED PIPELINES
────────────────────────────────────────────────────────────
Same chart types as above, but only for pipelines you add to the comparison list.
Use this when you have shortlisted a few candidates and want a focused view without
noise from the full search grid.

────────────────────────────────────────────────────────────
CLASSIFICATION PIPELINE PLOTS (ONE PIPELINE)
────────────────────────────────────────────────────────────
Select one pipeline configuration, then open diagnostic plots for that model.
These explain *how* a single pipeline behaves, not just its summary scores.

CONFUSION MATRIX
  What it shows: A table (heatmap) of true vs predicted class counts — true
  positives, false positives, false negatives, and true negatives for each class.
  Binary predicted labels use the Train-locked decision threshold (the same cut
  as Accuracy, Precision (PPV), Recall (Sensitivity), F1, Specificity, and NPV).
  Multi-class uses argmax.
  Why generate it: See exactly which classes are confused with which. Reveals
  systematic errors (e.g. class A often predicted as class B).
  When to use: Always — essential for understanding mistakes beyond a single accuracy number.

ROC CURVE (binary) / ONE-VS-REST ROC (multi-class)
  What it shows: Plot of true positive rate (recall / sensitivity) vs false
  positive rate as the classification threshold changes. AUC summarises the
  curve as one number and does not use the Train-locked hard-label cut.
  Why generate it: Shows discriminative ability at all thresholds, not just the
  decision threshold used for Accuracy / F1 / the confusion matrix.
  When to use: Comparing models that output probabilities; understanding the
  trade-off between recall (sensitivity) and false alarms.
  Interpretation: Curve bowed toward the top-left is better; diagonal ≈ random guessing.

PRECISION (PPV)–RECALL (SENSITIVITY) CURVE (binary) / PER-CLASS F1 CHART (multi-class)
  What it shows (binary): Precision (PPV) vs recall (sensitivity) at different
  thresholds — focuses on the positive class. The curve itself is threshold-free;
  the reported Precision / Recall scalars use the Train-locked cut.
  The dashed horizontal line is the no-skill reference: precision = prevalence of
  the positive class (what random scoring achieves), one line per split when they differ.
  What it shows (multi-class): Bar chart of per-class precision (PPV), recall
  (sensitivity), and F1.
  Why generate it: PR curves emphasise performance on the positive class and are
  often more informative than ROC when classes are imbalanced.
  When to use: Rare positive class, fraud detection, medical screening, etc.

CLASS PROBABILITY DISTRIBUTION (binary only)
  What it shows: Histogram or density of predicted positive-class probabilities,
  split by true class (separation plot).
  Why generate it: Visualise how well the model separates the two classes in
  probability space — good models show little overlap between distributions.
  When to use: Checking whether the classifier is confident and well calibrated
  before deploying a threshold.

CUMULATIVE GAINS & LIFT (binary only)
  What it shows: How much better the model ranks positives than random selection
  (gains chart) and the lift factor at each fraction of the population.
  Why generate it: Common in marketing and risk — "if we contact the top 10% scored
  by the model, how many positives do we capture compared to random?"
  When to use: Prioritising a limited budget of interventions on highest-scored cases.

DECISION CURVE (binary only)
  What it shows: For one selected pipeline, net benefit vs threshold with treat-all
  and treat-none references (same figure as the All Pipelines / Compare overlays).
  Why generate it: Inspect one model’s clinical utility before comparing pipelines.
  When to use: Binary results after a search that wrote decision-curve plot cache.

────────────────────────────────────────────────────────────
CONFUSION MATRIX VISUALIZATION (MULTI-PIPELINE)
────────────────────────────────────────────────────────────
  What it shows: Side-by-side confusion matrices for several pipelines you select.
  Why generate it: Compare error patterns directly — two pipelines with similar
  accuracy may confuse different classes.
  Options: Colour scheme and font size help readability in reports.

────────────────────────────────────────────────────────────
ROC-AUC CURVES (DEDICATED SECTION)
────────────────────────────────────────────────────────────
  Individual curves: ROC for one pipeline on the chosen split.
  Comparison of curves: Multiple pipelines overlaid on one plot — see which curve
  dominates (higher and further top-left is better).
  Multi-class: One-vs-rest ROC panels per class with macro AUC.
  Why use this section: Detailed curve inspection and direct visual comparison of
  ranking quality between shortlisted pipelines.

────────────────────────────────────────────────────────────
PRECISION (PPV)–RECALL (SENSITIVITY) CURVES (DEDICATED SECTION, BINARY)
────────────────────────────────────────────────────────────
  What it shows: Full precision (PPV)–recall (sensitivity) curves (and comparisons
  across pipelines).
  Why generate it: Same reasons as the PR pipeline plot, but in a section designed
  for comparing multiple pipelines' PR curves on one figure.
  When to use: Imbalanced binary problems where ROC-AUC can look overly optimistic.

────────────────────────────────────────────────────────────
QUICK GUIDE — WHICH PLOT TO OPEN?
────────────────────────────────────────────────────────────
  Goal                              | Start with
  ----------------------------------|----------------------------------
  Rank many pipelines quickly       | Pipelines Comparison (bar/heatmap)
  Shortlist a few finalists         | Compare Selected Pipelines tab
  Understand classification errors  | Confusion Matrix
  Threshold-independent ranking     | ROC curve / ROC-AUC chart
  Imbalanced positive class         | Precision (PPV)–Recall (Sensitivity) curve
  Probability quality / separation  | Class Probability Distribution
  Business prioritisation (top %)   | Cumulative Gains & Lift
  Train vs test generalisation      | Use Test split; compare train/test bars

────────────────────────────────────────────────────────────
NOTES
────────────────────────────────────────────────────────────
• Binary-only plots (specificity bars, separation, gains/lift, legacy PR section)
  are hidden or disabled for multi-class results. Recall (Sensitivity) charts
  remain available; there is no separate Sensitivity chart.
• Binary hard-label plots (confusion matrix, accuracy / F1 / recall / precision
  bars) use the Train-locked decision threshold from search — not a 0.5 cut and
  not a second Youden accuracy.
• Saved plots come from your classification search run; re-run the search if
  arrays or PNG exports are missing.
• For numeric definitions of metrics (accuracy, AUC, etc.), see Metric Explanations
  in the Classification Results section.
"""


def get_classification_visualization_plot_explanations() -> str:
    """Return the full plot-explanations text for the Visualization section dialog."""
    return CLASSIFICATION_VISUALIZATION_PLOT_EXPLANATIONS


CLASSIFICATION_INTERPRETABILITY_METHOD_EXPLANATIONS = """CLASSIFICATION INTERPRETABILITY — METHOD EXPLANATIONS
What each explainability method does and how to use it

────────────────────────────────────────────────────────────
HOW TO USE THE INTERPRETABILITY SECTION
────────────────────────────────────────────────────────────
Recommended workflow (classification):

  1) Results — load Final_Results.csv from your search output folder.
  2) Interpretability — Select Pipeline → Load files
     (fills model .pkl, training features CSV, testing features CSV).
  3) Choose a method → click Prepare Explainer once.
  4) Adjust Explainer Configuration for that method (if shown).
  5) Open a plot from the grouped plot buttons below.

Browse fields remain available to override paths manually. Plot buttons stay
disabled until Prepare Explainer finishes for the selected method.

Explainer Configuration is method-aware:
  • SHAP / Kernel SHAP — top features + Train/Test split
    (+ Class label for multi-class; see below)
  • LIME — instance index (+ Class label for multi-class)
  • Permutation Importance — Train/Test split
  • PDP / ICE — primary feature + optional second feature (2D PDP)

Prefer test-set explanations when judging behaviour on unseen data.
Use several methods together: global importance (SHAP, Permutation) plus local
views (LIME, Waterfall) and marginal effects (PDP / ICE) give complementary insight.

For ROC-AUC curves and confusion matrices, use Visualization — not
Interpretability.

────────────────────────────────────────────────────────────
WHY A CLASS LABEL FOR MULTI-CLASS SHAP / LIME?
────────────────────────────────────────────────────────────
  Multi-class models output a probability for every class (predict_proba).
  SHAP and local LIME need a single number per row to attribute, so QuadML
  explains one class probability at a time — for example P(class = B), not
  the hard predicted label.

  Why we do this:
  • Explaining hard labels (0/1/2…) mixes discrete jumps and is the wrong
    target for SHAP; probability of a chosen class is the standard approach.
  • Feature effects differ by class: a feature that raises P(class A) can
    lower P(class C). One “overall” SHAP plot cannot capture all classes.
  • The Class label control lets you ask “what drives this class?” without
    re-preparing a new pipeline session from scratch.

  Behaviour in the UI:
  • Binary — no Class label control; SHAP explains the positive-class
    probability (second column of predict_proba).
  • Multi-class — Class label appears on the SHAP / Kernel SHAP and LIME
    panels as soon as class names are known (Results Class Names and/or
    loaded feature CSVs), before Prepare Explainer. Default is the first
    model class (classes_[0]).
  • Changing Class label before Prepare makes the first SHAP run use that
    class; changing it after Prepare recomputes attributions when you open
    a plot (values are class-specific and cannot be reused).
  • Plot titles show (class=…) so it is clear which probability was explained.

  Tip: To understand a specific predicted class for a patient, set Class label
  to that class, then open LIME Local or SHAP Waterfall / Force.

────────────────────────────────────────────────────────────
SHAP (SHapley Additive exPlanations)
────────────────────────────────────────────────────────────
  What it is: Assigns each feature a contribution (SHAP value) to each prediction,
  based on cooperative game theory. Positive values increase the explained output;
  negative values decrease it.
  Classification target: Class probability from predict_proba for one class
  (positive class if binary; the Class label selection if multi-class) — not the
  hard predicted class index.
  Why use it: Unified, theoretically grounded feature importance; works with tree,
  linear, and many other classifiers when the appropriate SHAP explainer is available.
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
  from training features. Multi-class: changing Class label triggers a new SHAP
  computation for that class (expected — attributions are not shared across classes).
  When Dimensionality Reduction is None, plot labels and SHAP dependence axes show
  original (pre-scale) feature values; explainers still run in model (scaled) space.
  After PCA, ICA, Kernel PCA, or LDA, both the explainer and the plot labels use
  the compressed component space.

────────────────────────────────────────────────────────────
KERNEL SHAP
────────────────────────────────────────────────────────────
  What it is: Model-agnostic SHAP via weighted linear regression on perturbed inputs.
  Approximates exact SHAP values for any classifier that exposes predict_proba
  (classification) or predict (when probability is unavailable).
  Classification target: Same as SHAP — one class probability at a time; use Class
  label on multi-class tasks.
  Why use it: Use when TreeExplainer or other fast explainers do not apply (e.g. some
  SVM, neural net, or custom pipeline steps).
  Available plots: Same family as SHAP — Summary, Waterfall, Force, Bar, Heatmap,
  Dependence Scatter Plot (subset of full SHAP plot list in the UI).
  Caution: Much slower than tree SHAP; accuracy depends on number of background
  samples and perturbations. Multi-class class changes recompute Kernel SHAP
  (can be noticeably slow on large test sets).

────────────────────────────────────────────────────────────
LIME (Local Interpretable Model-agnostic Explanations)
────────────────────────────────────────────────────────────
  What it is: Explains one prediction at a time by fitting a simple interpretable
  model (e.g. weighted linear) in a neighbourhood around that instance.
  Classification target: Local weights for one class probability (Class label on
  multi-class); class order matches the model’s classes_ / predict_proba columns.
  Why use it: Fast, intuitive local explanations for stakeholders ("why was this
  patient classified toward class B?").
  Available plots:
  • Local Explanation — Bar chart of feature weights for one test instance.
  • Feature Importance — Aggregated importance across multiple local explanations
    (same selected class for every instance in the aggregate).
  • Explanation Table — Tabular list of features, weights, and values for one instance.

  Plots are grouped in the UI as Global Explanations, then Local Explanations.
  Caution: Local only — may not reflect global behaviour; results can vary with
  perturbation settings. Always check the class shown in the plot title on
  multi-class runs.

────────────────────────────────────────────────────────────
PERMUTATION IMPORTANCE
────────────────────────────────────────────────────────────
  What it is: Measures each feature's importance by shuffling its values and
  recording how much model performance (e.g. accuracy or ROC-AUC) drops.
  Why use it: Model-agnostic global ranking; easy to interpret as "how much the
  model needs this feature."
  Available plots:
  • Feature Importance — Bar chart of permutation importance scores.
  Caution: Correlated features can share importance; shuffling one may not hurt if
  another carries the same signal. Unlike SHAP/LIME, permutation importance is a
  whole-model score drop — no Class label is required.

────────────────────────────────────────────────────────────
PARTIAL DEPENDENCE PLOT (PDP) — binary classification only
────────────────────────────────────────────────────────────
  What it is: Shows the average predicted probability (or score) as one or two
  features vary, with all other features marginalised over the dataset.
  Why use it: Clear view of how predictions change along a feature axis — e.g. does
  risk increase monotonically with age?
  Available plots:
  • Single Feature PDP — One feature vs average prediction.
  • Two Feature PDP — Interaction surface for two features.
  • PDP Grid — Multiple single-feature PDPs in one figure.
  Caution: Hidden in multi-class mode (PDP assumes a scalar outcome). Assumes features
  are not strongly correlated; misleading PDPs can appear when they are.

────────────────────────────────────────────────────────────
ICE (Individual Conditional Expectation) — binary classification only
────────────────────────────────────────────────────────────
  What it is: One curve per instance showing how that instance's prediction changes
  as a single feature varies.
  Why use it: Reveals heterogeneity that PDP averages away — some patients may respond
  oppositely to the same feature change.
  Available plots:
  • ICE Plot — Same-colour instance curves with a dashed average (PDP overlay).
  Caution: Multi-class tasks exclude ICE in this GUI. Can become cluttered with many
  test rows — use feature count / subsampling thoughtfully.

────────────────────────────────────────────────────────────
QUICK GUIDE — WHICH METHOD TO TRY?
────────────────────────────────────────────────────────────
  Goal                              | Start with
  ----------------------------------|----------------------------------
  Overall feature ranking           | SHAP Bar / Summary, Permutation Importance
  Explain one prediction            | LIME Local, SHAP Waterfall / Force
  Explain a specific multi-class    | Set Class label → LIME Local or SHAP Waterfall
  Model-agnostic, any classifier    | Kernel SHAP, LIME, Permutation Importance
  Feature effect direction (binary) | Partial Dependence Plot, ICE
  ROC curves / confusion matrix     | Visualization → ROC-AUC Curves / Confusion Matrix
  Compare local vs global           | LIME (local) + SHAP Summary (global)

────────────────────────────────────────────────────────────
NOTES
────────────────────────────────────────────────────────────
• Partial Dependence Plot and ICE are available for binary classification only;
  they are hidden for multi-class tasks.
• On multi-class tasks, SHAP and LIME explain one class probability at a time via
  Class label; plot titles include (class=…). Changing the SHAP class recomputes
  attributions for that class.
• ROC-AUC curves and confusion matrices are in Visualization, not Interpretability.
• Load files via Select Pipeline → Load files, or Browse the same selected-features
  CSVs exported with your search .pkl so feature names and order match the pipeline.
• Prepare Explainer runs once per method; plots reuse the cached session
  (except SHAP recomputes when you change Class label).
• For metric definitions (accuracy, ROC-AUC, etc.), see Metric Explanations in
  Results; for performance charts, see Plot Explanations in Visualization.
• Interpretability explains the loaded model's behaviour on the uploaded data — it
  does not replace held-out evaluation on External data unless you upload those features.
"""


def get_classification_interpretability_method_explanations() -> str:
    """Return the full method-explanations text for the Interpretability section dialog."""
    return CLASSIFICATION_INTERPRETABILITY_METHOD_EXPLANATIONS

# -*- coding: utf-8 -*-
"""
Pearson / Spearman feature correlation for the QuadML search pipelines.

Measures feature-feature (and optionally feature-target) association, writes
report files, and drops redundant columns, since highly correlated features
inflate dimensionality and can destabilize models. For each pair with
|r| >= threshold, the feature more associated with the outcome is kept, else the
higher-variance one. Pairs need at least max(10, n // 10) overlapping non-null
rows, so tiny overlaps cannot cause |r| = 1 drops.

In the supervised searches ``CorrelationFilterTransformer`` is fitted on each CV
fold's training rows and drops the same columns at prediction. Survival outcomes
use Somers' D from Harrell's C and multiclass labels the correlation ratio eta,
so the result does not depend on class coding.
"""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
import os
import json
from typing import Dict, List, Optional, Tuple
import warnings
import builtins
import threading

# Per-thread quiet flag: fit silences this module's prints without swapping the
# process-wide sys.stdout, which is unsafe under the threading backend.
_QUIET = threading.local()


def print(*args, **kwargs):  # noqa: A001 - module-local, honours _QUIET
    if not getattr(_QUIET, 'on', False):
        builtins.print(*args, **kwargs)
warnings.filterwarnings('ignore')


def correlation_min_periods(n_samples: int) -> int:
    """Minimum pairwise-complete rows for a feature-feature |r| to count.

    Tiny overlaps (2 or 3 shared non-null rows) often yield |r| of about 1 even when
    the features are unrelated; require at least max(10, about 10% of n).
    """
    n = int(n_samples)
    if n <= 0:
        return 10
    return max(10, n // 10)


def feature_correlation_matrix(
    X: pd.DataFrame,
    method: str = 'pearson',
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Feature-feature correlation with a pairwise-complete floor.

    Returns ``(corr_matrix, n_pairwise)``. Cells with fewer than
    ``correlation_min_periods(len(X))`` overlapping non-null rows are NaN in
    ``corr_matrix`` (pandas ``min_periods``).
    """
    method_key = (method or 'pearson').strip().lower()
    if method_key not in ('pearson', 'spearman'):
        method_key = 'pearson'
    min_periods = correlation_min_periods(len(X))
    valid = X.notna().astype(np.int64)
    n_pairwise = valid.T @ valid
    n_pairwise.index = X.columns
    n_pairwise.columns = X.columns
    corr_matrix = X.corr(method=method_key, min_periods=min_periods)
    return corr_matrix, n_pairwise


class CorrelationAnalyzer:
    """
    Pearson and Spearman correlation analysis of features, with report files.
    """
    
    def __init__(self, output_folder: str = None, categorical_outcome: bool = False):
        """
        Initialize the CorrelationAnalyzer.
        
        Args:
            output_folder (str): Path to save correlation analysis results and plots
            categorical_outcome (bool): class labels (classification); with more than two
                classes, association is the correlation ratio instead of a correlation
        """
        self.output_folder = output_folder
        self.categorical_outcome = categorical_outcome
        self.correlation_results = {}
        self.high_correlation_pairs = {}
        
        if self.output_folder:
            os.makedirs(self.output_folder, exist_ok=True)
        
    def pearson_correlation(self, X: pd.DataFrame, y: pd.Series = None, 
                          threshold: float = 0.8, save_results: bool = True) -> Dict:
        """
        Pearson correlations between features, and with ``y`` when given.

        ``threshold`` (default 0.8) flags high correlations; ``save_results``
        writes result files. Returns a dict of correlation results and analysis.
        """
        print("[CORRELATION] Starting Pearson correlation analysis...")
        
        try:
            feature_corr_matrix, n_pairwise = feature_correlation_matrix(X, method='pearson')
            high_corr_pairs = self._find_high_correlation_pairs(
                feature_corr_matrix, threshold, method='pearson', n_pairwise=n_pairwise,
            )
            
            target_correlations = {}
            if y is not None:
                target_correlations = self._calculate_target_correlations(
                    X, y, method='pearson'
                )
            
            results = {
                'method': 'pearson',
                'feature_correlation_matrix': feature_corr_matrix,
                'high_correlation_pairs': high_corr_pairs,
                'target_correlations': target_correlations,
                'threshold_used': threshold,
                'total_features': len(X.columns),
                'high_correlation_count': len(high_corr_pairs),
                'statistics': {
                    'mean_correlation': feature_corr_matrix.abs().mean().mean(),
                    'max_correlation': feature_corr_matrix.abs().max().max(),
                    'min_correlation': feature_corr_matrix.abs().min().min()
                }
            }
            
            # No heatmaps: they are unreadable with 400+ features.
            
            if save_results:
                self._save_correlation_results(results, 'pearson')
            
            print(f"[CORRELATION] Pearson analysis completed. Found {len(high_corr_pairs)} high correlation pairs.")
            return results
            
        except Exception as e:
            print(f"[CORRELATION] Error in Pearson correlation analysis: {e}")
            return {}
    
    def spearman_correlation(self, X: pd.DataFrame, y: pd.Series = None,
                            threshold: float = 0.8, save_results: bool = True) -> Dict:
        """
        Spearman correlations between features, and with ``y`` when given.

        ``threshold`` (default 0.8) flags high correlations; ``save_results``
        writes result files. Returns a dict of correlation results and analysis.
        """
        print("[CORRELATION] Starting Spearman correlation analysis...")
        
        try:
            feature_corr_matrix, n_pairwise = feature_correlation_matrix(X, method='spearman')
            high_corr_pairs = self._find_high_correlation_pairs(
                feature_corr_matrix, threshold, method='spearman', n_pairwise=n_pairwise,
            )
            
            target_correlations = {}
            if y is not None:
                target_correlations = self._calculate_target_correlations(
                    X, y, method='spearman'
                )
            
            results = {
                'method': 'spearman',
                'feature_correlation_matrix': feature_corr_matrix,
                'high_correlation_pairs': high_corr_pairs,
                'target_correlations': target_correlations,
                'threshold_used': threshold,
                'total_features': len(X.columns),
                'high_correlation_count': len(high_corr_pairs),
                'statistics': {
                    'mean_correlation': feature_corr_matrix.abs().mean().mean(),
                    'max_correlation': feature_corr_matrix.abs().max().max(),
                    'min_correlation': feature_corr_matrix.abs().min().min()
                }
            }
            
            # No heatmaps: they are unreadable with 400+ features.
            
            if save_results:
                self._save_correlation_results(results, 'spearman')
            
            print(f"[CORRELATION] Spearman analysis completed. Found {len(high_corr_pairs)} high correlation pairs.")
            return results
            
        except Exception as e:
            print(f"[CORRELATION] Error in Spearman correlation analysis: {e}")
            return {}
    
    def _find_high_correlation_pairs(
        self,
        corr_matrix: pd.DataFrame,
        threshold: float,
        method: str,
        n_pairwise: Optional[pd.DataFrame] = None,
    ) -> List[Dict]:
        """
        Find feature pairs with correlation above ``threshold``.

        ``n_pairwise`` optionally holds pairwise non-null overlap counts.
        Returns a list of dicts describing each pair.
        """
        high_corr_pairs = []
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if pd.isna(corr_value) or abs(corr_value) < threshold:
                    continue
                feat1 = corr_matrix.columns[i]
                feat2 = corr_matrix.columns[j]
                pair = {
                    'feature1': feat1,
                    'feature2': feat2,
                    'correlation': corr_value,
                    'abs_correlation': abs(corr_value),
                    'method': method,
                }
                if n_pairwise is not None:
                    pair['n_pairwise'] = int(n_pairwise.iloc[i, j])
                high_corr_pairs.append(pair)
        
        high_corr_pairs.sort(key=lambda x: x['abs_correlation'], reverse=True)
        
        return high_corr_pairs
    
    def _calculate_target_correlations(self, X: pd.DataFrame, y: pd.Series, 
                                     method: str) -> Dict:
        """
        Correlations between each feature and the target.

        ``method`` is 'pearson' or 'spearman'. Returns a dict of feature-target
        correlations.
        """
        if _is_survival_target(y):
            return self._survival_target_associations(X, y)
        if self.categorical_outcome and pd.Series(np.asarray(y).ravel()).nunique(dropna=True) > 2:
            return self._class_associations(X, y, method)
        target_correlations = {}
        y_values = pd.to_numeric(pd.Series(np.asarray(y).ravel()), errors='coerce').to_numpy(dtype=float)

        for feature in X.columns:
            try:
                # Pairwise-complete: rows where both the feature and the outcome are present.
                x_values = pd.to_numeric(X[feature], errors='coerce').to_numpy(dtype=float)
                both = np.isfinite(x_values) & np.isfinite(y_values)
                if both.sum() < 3:
                    corr_value, p_value = np.nan, np.nan
                elif method == 'pearson':
                    corr_value, p_value = pearsonr(x_values[both], y_values[both])
                elif method == 'spearman':
                    corr_value, p_value = spearmanr(x_values[both], y_values[both])
                else:
                    continue
                
                target_correlations[feature] = {
                    'correlation': corr_value,
                    'abs_correlation': abs(corr_value),
                    'p_value': p_value,
                    'significant': p_value < 0.05
                }
            except Exception as e:
                print(f"[CORRELATION] Error calculating {method} correlation for {feature}: {e}")
                target_correlations[feature] = {
                    'correlation': np.nan,
                    'abs_correlation': np.nan,
                    'p_value': np.nan,
                    'significant': False
                }

        return target_correlations

    @staticmethod
    def _class_associations(X: pd.DataFrame, y, method: str) -> Dict:
        """Correlation ratio eta between each feature and a multiclass label, on
        pairwise-complete rows: sqrt(between-class / total sum of squares), computed on
        the feature values (Pearson) or their ranks (Spearman). It does not depend on how
        the classes are coded and, with two classes, equals the absolute point-biserial
        correlation. NaN when undefined (fewer than 3 rows, constant feature, one class)."""
        labels = pd.Series(np.asarray(y).ravel())
        name = 'correlation ratio eta' + (' on ranks' if method == 'spearman' else '')
        associations = {}
        for feature in X.columns:
            x_values = pd.to_numeric(X[feature], errors='coerce').to_numpy(dtype=float)
            both = np.isfinite(x_values) & labels.notna().to_numpy()
            eta = np.nan
            if both.sum() >= 3 and labels[both].nunique() >= 2:
                x = x_values[both]
                if method == 'spearman':
                    x = rankdata(x)
                total = float(np.sum((x - x.mean()) ** 2))
                if total > 0:
                    groups = pd.Series(x).groupby(labels[both].to_numpy())
                    between = float((groups.count() * (groups.mean() - x.mean()) ** 2).sum())
                    eta = float(np.sqrt(between / total))
            associations[feature] = {
                'correlation': eta,
                'abs_correlation': eta,
                'p_value': np.nan,
                'significant': False,
                'measure': name,
            }
        return associations

    @staticmethod
    def _survival_target_associations(X: pd.DataFrame, y: pd.DataFrame) -> Dict:
        """Censoring-aware association with (duration, event): Somers' D = 2*C - 1 from
        Harrell's C of the feature, on pairwise-complete rows. Positive D: higher values,
        longer survival. NaN when undefined (fewer than 3 rows, no event, constant feature)."""
        from lifelines.utils import concordance_index

        time = pd.to_numeric(y['duration'], errors='coerce').to_numpy(dtype=float)
        event = pd.to_numeric(y['event'], errors='coerce').to_numpy(dtype=float)
        associations = {}
        for feature in X.columns:
            x_values = pd.to_numeric(X[feature], errors='coerce').to_numpy(dtype=float)
            both = np.isfinite(x_values) & np.isfinite(time) & np.isfinite(event)
            d = np.nan
            if both.sum() >= 3 and event[both].any() and np.ptp(x_values[both]) > 0:
                try:
                    d = 2.0 * concordance_index(time[both], x_values[both], event[both]) - 1.0
                except ZeroDivisionError:  # no comparable pairs
                    d = np.nan
            associations[feature] = {
                'correlation': d,
                'abs_correlation': abs(d),
                'p_value': np.nan,
                'significant': False,
                'measure': "Somers' D (Harrell's C, censoring-aware)",
            }
        return associations
    
    def _save_correlation_results(self, results: Dict, method: str):
        """
        Save correlation analysis results to files.
        
        Args:
            results (Dict): Correlation analysis results
            method (str): Correlation method name
        """
        if not self.output_folder:
            return
        
        try:
            os.makedirs(self.output_folder, exist_ok=True)
            
            # Save high correlation pairs to CSV
            if results['high_correlation_pairs']:
                high_corr_df = pd.DataFrame(results['high_correlation_pairs'])
                csv_path = os.path.join(self.output_folder, f'{method}_high_correlations.csv')
                high_corr_df.to_csv(csv_path, index=False)
                print(f"[CORRELATION] High correlation pairs saved: {csv_path}")
            
            # Save target correlations to CSV
            if results['target_correlations']:
                target_corr_data = []
                for feature, corr_data in results['target_correlations'].items():
                    target_corr_data.append({
                        'feature': feature,
                        'measure': corr_data.get('measure', method),
                        'correlation': corr_data['correlation'],
                        'abs_correlation': corr_data['abs_correlation'],
                        'p_value': corr_data['p_value'],
                        'significant': corr_data['significant']
                    })
                
                target_corr_df = pd.DataFrame(target_corr_data)
                csv_path = os.path.join(self.output_folder, f'{method}_target_correlations.csv')
                target_corr_df.to_csv(csv_path, index=False)
                print(f"[CORRELATION] Target correlations saved: {csv_path}")
            
            corr_matrix_path = os.path.join(self.output_folder, f'{method}_correlation_matrix.csv')
            results['feature_correlation_matrix'].to_csv(corr_matrix_path)
            print(f"[CORRELATION] Correlation matrix saved: {corr_matrix_path}")
            
            # Save summary statistics to JSON
            summary = {
                'method': method,
                'threshold_used': results['threshold_used'],
                'total_features': results['total_features'],
                'high_correlation_count': results['high_correlation_count'],
                'statistics': results['statistics'],
                'timestamp': pd.Timestamp.now().isoformat()
            }
            
            json_path = os.path.join(self.output_folder, f'{method}_correlation_summary.json')
            with open(json_path, 'w') as f:
                json.dump(summary, f, indent=4)
            print(f"[CORRELATION] Summary statistics saved: {json_path}")
            
        except Exception as e:
            print(f"[CORRELATION] Error saving {method} correlation results: {e}")
    
    def remove_highly_correlated_features(
        self,
        X: pd.DataFrame,
        threshold: float = 0.95,
        method: str = 'pearson',
        y: pd.Series = None,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Remove highly correlated features.

        For each feature pair with |correlation| >= threshold, keep the feature more
        associated with the outcome (higher |feature-target correlation|) when y is
        provided; otherwise keep the higher-variance feature.
        """
        print(f"[CORRELATION] Removing highly correlated features (threshold={threshold}, method={method})...")
        
        try:
            if method not in ('pearson', 'spearman'):
                raise ValueError(f"Unknown correlation method: {method}")
            # min_periods floor: ignore |r| from tiny pairwise overlaps
            corr_matrix, _n_pairwise = feature_correlation_matrix(X, method=method)
            min_periods = correlation_min_periods(len(X))
            print(
                f"[CORRELATION] Feature–feature min_periods={min_periods} "
                f"(pairs with fewer overlapping non-null rows are ignored)."
            )

            target_strength = {}
            if y is not None:
                target_corrs = self._calculate_target_correlations(X, y, method=method)
                target_strength = {
                    feat: float(data.get('abs_correlation', np.nan))
                    for feat, data in target_corrs.items()
                }
            
            # Find features to remove
            features_to_remove = set()
            
            # Pairs above threshold, in row-major order of the upper triangle.
            # NaN (below min_periods) compares False and is not selected.
            above = np.triu(np.abs(corr_matrix.to_numpy(dtype=float)) >= threshold, k=1)
            for i, j in np.argwhere(above):
                feature1 = corr_matrix.columns[i]
                feature2 = corr_matrix.columns[j]
                if feature1 in features_to_remove or feature2 in features_to_remove:
                    continue

                s1 = target_strength.get(feature1, np.nan)
                s2 = target_strength.get(feature2, np.nan)
                if np.isfinite(s1) and np.isfinite(s2):
                    if s1 < s2:
                        features_to_remove.add(feature1)
                    elif s2 < s1:
                        features_to_remove.add(feature2)
                    else:
                        # Tie: prefer higher variance
                        if X[feature1].var() <= X[feature2].var():
                            features_to_remove.add(feature1)
                        else:
                            features_to_remove.add(feature2)
                else:
                    # No outcome, or association undefined (e.g. constant): keep higher variance
                    if X[feature1].var() <= X[feature2].var():
                        features_to_remove.add(feature1)
                    else:
                        features_to_remove.add(feature2)
            
            features_to_remove = [c for c in X.columns if c in features_to_remove]
            X_filtered = X.drop(columns=features_to_remove)
            
            strategy = 'outcome association' if target_strength else 'variance'
            print(
                f"[CORRELATION] Removed {len(features_to_remove)} highly correlated features "
                f"using {strategy} strategy."
            )
            print(f"[CORRELATION] Remaining features: {len(X_filtered.columns)}")
            
            return X_filtered, features_to_remove
            
        except Exception as e:
            print(f"[CORRELATION] Error removing highly correlated features: {e}")
            return X, []
    
    def get_correlation_summary(self, results: Dict) -> str:
        """Return a formatted text summary of correlation analysis results."""
        if not results:
            return "No correlation analysis results available."
        
        method = results['method'].upper()
        summary = f"""
=== {method} CORRELATION ANALYSIS SUMMARY ===

Total Features Analyzed: {results['total_features']}
Correlation Threshold: {results['threshold_used']}
High Correlation Pairs Found: {results['high_correlation_count']}

Correlation Statistics:
- Mean Absolute Correlation: {results['statistics']['mean_correlation']:.2f}
- Maximum Absolute Correlation: {results['statistics']['max_correlation']:.2f}
- Minimum Absolute Correlation: {results['statistics']['min_correlation']:.2f}

Top 5 High Correlation Pairs:
"""
        
        if results['high_correlation_pairs']:
            for i, pair in enumerate(results['high_correlation_pairs'][:5]):
                summary += f"{i+1}. {pair['feature1']} ↔ {pair['feature2']}: {pair['correlation']:.2f}\n"
        else:
            summary += "No high correlation pairs found.\n"
        
        if results['target_correlations']:
            summary += "\nTop 5 Features Most Correlated with Target:\n"
            target_corrs = sorted(results['target_correlations'].items(), 
                                key=lambda x: x[1]['abs_correlation'], reverse=True)
            for i, (feature, corr_data) in enumerate(target_corrs[:5]):
                significance = "✓" if corr_data['significant'] else "✗"
                summary += f"{i+1}. {feature}: {corr_data['correlation']:.4f} {significance}\n"
        
        return summary


def run_correlation_analysis(X: pd.DataFrame, y: pd.Series = None, 
                           output_folder: str = None, methods: List[str] = ['pearson', 'spearman'],
                           threshold: float = 0.8) -> Dict:
    """
    Run correlation analysis with each method in ``methods``.

    Results are saved to the user-specified ``output_folder``. Returns a dict of
    results per method.
    """
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)
    
    analyzer = CorrelationAnalyzer(output_folder)
    all_results = {}
    
    for method in methods:
        if method.lower() == 'pearson':
            results = analyzer.pearson_correlation(X, y, threshold, save_results=True)
            all_results['pearson'] = results
        elif method.lower() == 'spearman':
            results = analyzer.spearman_correlation(X, y, threshold, save_results=True)
            all_results['spearman'] = results
    
    return all_results


def _is_survival_target(y) -> bool:
    return isinstance(y, pd.DataFrame) and {'duration', 'event'} <= set(y.columns)


def correlation_target(y, index=None):
    """Outcome the filter associates features with: a ``duration``/``event`` frame in
    survival, otherwise the regression target or the class codes as a numeric series."""
    if y is None:
        return None
    names = getattr(getattr(y, 'dtype', None), 'names', None)  # structured survival array
    if names and {'duration', 'event'} <= set(names):
        return pd.DataFrame(
            {'duration': np.asarray(y['duration'], dtype=float),
             'event': np.asarray(y['event'], dtype=float)},
            index=index,
        )
    if _is_survival_target(y):
        return pd.DataFrame(
            {'duration': pd.to_numeric(y['duration'], errors='coerce').to_numpy(dtype=float),
             'event': pd.to_numeric(y['event'], errors='coerce').to_numpy(dtype=float)},
            index=index,
        )
    if isinstance(y, pd.DataFrame):
        y = y['duration'] if 'duration' in y.columns else y.iloc[:, 0]
    elif names:
        y = y['duration'] if 'duration' in names else y[names[-1]]
    values = pd.Series(np.asarray(y).ravel(), index=index)
    numeric = pd.to_numeric(values, errors='coerce')
    if numeric.notna().sum() < values.notna().sum():
        numeric = pd.Series(pd.factorize(values)[0], index=index).where(values.notna())
    return numeric.astype(float)


def _normalize_correlation_method(method) -> str:
    key = (method or 'pearson').strip().lower()
    return key if key in ('pearson', 'spearman') else 'pearson'


class CorrelationFilterTransformer(BaseEstimator, TransformerMixin):
    """Correlation redundancy filter as a pipeline step, fitted on each CV fold's
    training rows so the outcome does not leak into the CV score.

    For each pair with |r| >= threshold, keeps the member more associated with the
    outcome (pairwise-complete), else the higher-variance one; the same columns are
    dropped at prediction. With ``report_folder`` set, ``fit`` writes the report
    files there.
    """

    # Class default so pipelines pickled before this option still clone and refit.
    categorical_outcome = False

    def __init__(self, method='pearson', threshold=0.99, report_folder=None,
                 categorical_outcome=False):
        self.method = method
        self.threshold = threshold
        self.report_folder = report_folder
        self.categorical_outcome = categorical_outcome

    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        method = _normalize_correlation_method(self.method)
        self.feature_names_in_ = list(X_df.columns)
        self.n_features_in_ = X_df.shape[1]
        target = correlation_target(y, X_df.index)
        analyzer = CorrelationAnalyzer(self.report_folder, categorical_outcome=self.categorical_outcome)
        _QUIET.on = True
        try:
            if self.report_folder:
                analyze = analyzer.spearman_correlation if method == 'spearman' else analyzer.pearson_correlation
                analyze(X_df, target, threshold=self.threshold, save_results=True)
            _, removed = analyzer.remove_highly_correlated_features(
                X_df, threshold=self.threshold, method=method, y=target,
            )
        finally:
            _QUIET.on = False
        self.removed_features_ = list(removed)
        if self.report_folder:
            _write_removed_features(self.report_folder, method, self.threshold, self.removed_features_)
        return self

    def transform(self, X):
        check_is_fitted(self, 'removed_features_')
        if isinstance(X, pd.DataFrame):
            return X.drop(columns=[c for c in self.removed_features_ if c in X.columns])
        keep = [i for i, c in enumerate(self.feature_names_in_) if c not in set(self.removed_features_)]
        return np.asarray(X)[:, keep]

    def get_feature_names_out(self, input_features=None):
        names = list(input_features) if input_features is not None else list(self.feature_names_in_)
        return np.asarray([n for n in names if n not in set(self.removed_features_)], dtype=object)


def _write_removed_features(output_folder, method, threshold, removed_features):
    os.makedirs(output_folder, exist_ok=True)
    removed_path = os.path.join(output_folder, f'{method}_removed_features.txt')
    with open(removed_path, 'w', encoding='utf-8') as handle:
        handle.write('Correlation Analysis - Removed Features\n')
        handle.write(f'Method: {method}\n')
        handle.write(f'Threshold: {threshold}\n')
        handle.write('Fitted inside cross-validation (per fold); this list is from the final fit '
                     'on the training partition.\n')
        handle.write(f'Total removed: {len(removed_features)}\n')
        handle.write(f'Timestamp: {pd.Timestamp.now().isoformat()}\n\n')
        handle.write('Removed Features:\n')
        for index, name in enumerate(removed_features, start=1):
            handle.write(f'{index:2d}. {name}\n')
    print(f'[CORRELATION] {len(removed_features)} feature(s) removed in the final fit: '
          f'{list(removed_features)} (list saved: {removed_path})')


if __name__ == "__main__":
    # Example usage
    print("Correlation Methods Module")
    print("This module provides Pearson and Spearman correlation analysis methods.")
    print("Use CorrelationAnalyzer class or run_correlation_analysis function for analysis.")

"""Stage C of the pipeline: percentile Winsorisation, fitted on training data only."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class Winsorizer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0)
        return self
    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)


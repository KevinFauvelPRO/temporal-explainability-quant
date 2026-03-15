import numpy as np
from typing import Tuple, List, Optional
import torch
import torch.nn as nn

class ConformalPredictor:
    """
    Implements Inductive Conformal Prediction (ICP) for regression.
    Provides distribution-free prediction intervals with coverage guarantees.
    """
    def __init__(self, model: nn.Module, alpha: float = 0.05):
        """
        Args:
            model: PyTorch model for forecasting
            alpha: Desired significance level (Coverage = 1 - alpha)
        """
        self.model = model
        self.alpha = alpha
        self.q_hat = None

    def calibrate(self, cal_loader: torch.utils.data.DataLoader):
        """
        Calibrates the model on a held-out set to determine the score threshold.
        """
        self.model.eval()
        scores = []
        
        with torch.no_grad():
            for x, y in cal_loader:
                preds = self.model(x)
                # Non-conformity score: Absolute residual
                residual = torch.abs(preds - y)
                scores.extend(residual.cpu().numpy().flatten())
        
        scores = np.sort(scores)
        n = len(scores)
        # Calculate the (1-alpha)*(n+1)/n quantile
        quantile = (1 - self.alpha) * (n + 1) / n
        idx = int(np.ceil(quantile * n)) - 1
        self.q_hat = scores[min(idx, n - 1)]
        
        print(f"Calibration complete. Threshold (q_hat): {self.q_hat:.4f}")

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Performs inference with prediction intervals.
        """
        if self.q_hat is None:
            raise ValueError("Predictor must be calibrated before use.")
        
        self.model.eval()
        with torch.no_grad():
            preds = self.model(x)
            lower = preds - self.q_hat
            upper = preds + self.q_hat
            
        return preds, (lower, upper)

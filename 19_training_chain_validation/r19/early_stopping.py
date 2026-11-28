"""Strict-improvement early stopping state; independent of any training loop."""

import math


class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        if isinstance(patience, bool) or not isinstance(patience, int) or patience < 1:
            raise ValueError("patience must be a positive integer")
        if isinstance(min_delta, bool) or not isinstance(min_delta, (float, int)) or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("min_delta must be finite and nonnegative")
        self.patience = patience
        self.min_delta = float(min_delta)
        self.best_score = None
        self.best_epoch = None
        self.bad_epochs = 0

    def update(self, score, epoch):
        if isinstance(score, bool) or not isinstance(score, (float, int)) or not math.isfinite(score):
            raise ValueError("score must be finite")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise ValueError("epoch must be a positive integer")
        improved = self.best_score is None or score > self.best_score + self.min_delta
        if improved:
            self.best_score = float(score)
            self.best_epoch = epoch
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return {"improved": improved, "stop": self.bad_epochs >= self.patience,
                "best_score": self.best_score, "best_epoch": self.best_epoch,
                "bad_epochs": self.bad_epochs}

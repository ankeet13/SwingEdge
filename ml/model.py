"""
SwingEdge — ML Model (Enhanced)
Trains on 50+ stocks with advanced features for higher accuracy.
"""

import pandas as pd
import numpy as np
import pickle
import os
import sys
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import ML_TEST_SPLIT, ML_MIN_CONFIDENCE


class SwingEdgeModel:

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = VotingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_leaf=8,
                    min_samples_split=15,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                )),
                ("gb", GradientBoostingClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.03,
                    min_samples_leaf=8,
                    subsample=0.8,
                    random_state=42,
                )),
            ],
            voting="soft",
        )
        self.is_trained = False
        self.feature_columns = []
        self.training_stats = {}

    def train(self, X: pd.DataFrame, y: pd.Series) -> dict:
        if len(X) < 50:
            return {"error": "Need at least 50 samples to train"}

        self.feature_columns = list(X.columns)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=ML_TEST_SPLIT, shuffle=False
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        print("  Training enhanced ensemble model...")
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True

        y_pred = self.model.predict(X_test_scaled)
        y_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        accuracy = accuracy_score(y_test, y_pred)

        cv_scores = cross_val_score(
            self.model, X_train_scaled, y_train, cv=5, scoring="accuracy"
        )

        rf_model = self.model.named_estimators_["rf"]
        importances = pd.Series(
            rf_model.feature_importances_, index=self.feature_columns
        ).sort_values(ascending=False)

        high_conf_mask = y_proba >= 0.65
        if high_conf_mask.any():
            hc_acc = accuracy_score(y_test[high_conf_mask], y_pred[high_conf_mask])
            hc_count = int(high_conf_mask.sum())
        else:
            hc_acc = 0
            hc_count = 0

        self.training_stats = {
            "train_size": len(X_train),
            "test_size": len(X_test),
            "accuracy": round(accuracy, 3),
            "cv_mean": round(cv_scores.mean(), 3),
            "cv_std": round(cv_scores.std(), 3),
            "base_win_rate": round(float(y.mean()), 3),
            "test_win_rate": round(float(y_test.mean()), 3),
            "high_conf_accuracy": round(hc_acc, 3) if hc_count > 0 else 0,
            "high_conf_trades": hc_count,
            "features_used": len(self.feature_columns),
            "top_features": {k: round(float(v), 4) for k, v in importances.head(15).items()},
        }

        print(f"\n  Model Performance:")
        print(f"    Accuracy:         {accuracy:.1%}")
        print(f"    CV Score:         {cv_scores.mean():.1%} (±{cv_scores.std():.1%})")
        print(f"    High-Conf Acc:    {hc_acc:.1%} ({hc_count} trades)")
        print(f"    Base Win Rate:    {y.mean():.1%}")
        print(f"    Features:         {len(self.feature_columns)}")
        print(f"\n  Top 15 Features:")
        for feat, imp in importances.head(15).items():
            bar = "█" * int(imp * 50)
            print(f"    {feat:25s} {bar} ({imp:.3f})")

        return self.training_stats

    def predict(self, X: pd.DataFrame) -> dict:
        if not self.is_trained:
            return {"probability": 0.5, "confidence": "NO_MODEL", "detail": "Model not trained"}

        available = [c for c in self.feature_columns if c in X.columns]
        if len(available) < len(self.feature_columns) * 0.5:
            return {"probability": 0.5, "confidence": "LOW",
                    "detail": f"Missing features ({len(available)}/{len(self.feature_columns)})"}

        X_aligned = X.reindex(columns=self.feature_columns, fill_value=0)
        X_scaled = self.scaler.transform(X_aligned)
        probabilities = self.model.predict_proba(X_scaled)[:, 1]
        prob = float(probabilities[-1]) if len(probabilities) > 0 else 0.5

        if prob >= 0.70:
            confidence = "HIGH"
            detail = f"Strong pattern match ({prob:.0%} win probability)"
        elif prob >= ML_MIN_CONFIDENCE:
            confidence = "MODERATE"
            detail = f"Decent pattern match ({prob:.0%} win probability)"
        elif prob >= 0.45:
            confidence = "LOW"
            detail = f"Weak pattern match ({prob:.0%} win probability)"
        else:
            confidence = "AVOID"
            detail = f"Poor historical performance ({prob:.0%} win probability)"

        return {
            "probability": round(prob, 3),
            "confidence": confidence,
            "detail": detail,
        }

    def predict_batch(self, X):
        if not self.is_trained:
            return np.full(len(X), 0.5)
        X_aligned = X.reindex(columns=self.feature_columns, fill_value=0)
        X_scaled = self.scaler.transform(X_aligned)
        return self.model.predict_proba(X_scaled)[:, 1]

    def save(self, path="output/swingedge_model.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model, "scaler": self.scaler,
                "feature_columns": self.feature_columns,
                "training_stats": self.training_stats,
                "is_trained": self.is_trained,
            }, f)
        print(f"  Model saved to {path}")

    def load(self, path="output/swingedge_model.pkl"):
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.feature_columns = data["feature_columns"]
        self.training_stats = data["training_stats"]
        self.is_trained = data["is_trained"]
        print(f"  Model loaded ({len(self.feature_columns)} features)")
        return True
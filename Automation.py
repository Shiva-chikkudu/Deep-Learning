"""
================================================================================
AUTOMATED CLASSIFICATION PIPELINE
Statistical & Distributional Feature Engineering + SVM + Decision Tree
================================================================================

pip install pandas scikit-learn matplotlib

Pipeline
--------
1. AutomationLayer      orchestrates the whole workflow end to end
2. Feature engineering  each raw sample is re-described two ways:
                           - statistical features    (mean, std, variance,
                             median, skewness, kurtosis)
                           - distributional features (z-score spread,
                             % of raw features above their own median)
3. Classification        SVM and a Decision Tree both learn from the
                          engineered features, so accuracy can be compared
4. Visualization          the Decision Tree is drawn out as a tree graph,
                          plus a confusion matrix
5. Reporting              accuracy + a full classification report are printed

Swap in your own data: replace the body of load_data() with your own
pd.read_csv(...), as long as you return a numeric feature DataFrame X and a
label Series y, the rest of the pipeline needs no changes.
================================================================================
"""

import matplotlib
matplotlib.use("Agg")  # headless-safe backend; must be set before pyplot import
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree


class AutomationLayer:
    """Orchestrates loading, feature engineering, modeling, and reporting."""

    def __init__(self, test_size=0.2, random_state=42, tree_depth=4):
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.svm_model = SVC(kernel="rbf", random_state=random_state)
        self.tree_model = DecisionTreeClassifier(max_depth=tree_depth, random_state=random_state)
        self.class_names = None

    # ---------- 1. Data ----------
    def load_data(self):
        """Placeholder dataset. Swap in your own CSV here, e.g.:
        df = pd.read_csv('your_file.csv')
        X = df.drop(columns=['label_column'])
        y = df['label_column']
        """
        data = load_breast_cancer()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target, name="target")
        self.class_names = list(data.target_names)
        return X, y

    # ---------- 2. Feature engineering ----------
    @staticmethod
    def statistical_features(X):
        """Row-wise statistical summary of each sample's raw values."""
        return pd.DataFrame({
            "stat_mean": X.mean(axis=1),
            "stat_std": X.std(axis=1),
            "stat_var": X.var(axis=1),
            "stat_median": X.median(axis=1),
            "stat_skew": X.skew(axis=1),
            "stat_kurtosis": X.kurtosis(axis=1),
        })

    @staticmethod
    def distributional_features(X):
        """Where each sample sits relative to the overall distribution."""
        z = (X - X.mean()) / X.std()
        return pd.DataFrame({
            "dist_mean_z": z.mean(axis=1),
            "dist_max_z": z.max(axis=1),
            "dist_min_z": z.min(axis=1),
            "dist_pct_above_median": (X > X.median()).sum(axis=1) / X.shape[1],
        })

    def engineer_features(self, X):
        stat = self.statistical_features(X)
        dist = self.distributional_features(X)
        return pd.concat([stat, dist], axis=1)

    # ---------- 3. Train + classify ----------
    def run(self):
        X_raw, y = self.load_data()
        X_feat = self.engineer_features(X_raw)

        X_train, X_test, y_train, y_test = train_test_split(
            X_feat, y, test_size=self.test_size,
            random_state=self.random_state, stratify=y,
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.svm_model.fit(X_train_scaled, y_train)
        svm_preds = self.svm_model.predict(X_test_scaled)
        svm_acc = accuracy_score(y_test, svm_preds)

        self.tree_model.fit(X_train, y_train)
        tree_preds = self.tree_model.predict(X_test)
        tree_acc = accuracy_score(y_test, tree_preds)

        self.feature_names = X_feat.columns.tolist()
        self.X_test, self.y_test, self.tree_preds = X_test, y_test, tree_preds

        self._report(X_feat, svm_acc, tree_acc, tree_preds, y_test)
        return {"svm_accuracy": svm_acc, "tree_accuracy": tree_acc}

    def _report(self, X_feat, svm_acc, tree_acc, tree_preds, y_test):
        print("=" * 64)
        print("AUTOMATION LAYER - PIPELINE RESULTS")
        print("=" * 64)
        print(f"Engineered feature matrix shape: {X_feat.shape}")
        print(f"SVM accuracy:            {svm_acc:.4f}")
        print(f"Decision Tree accuracy:  {tree_acc:.4f}")
        print("\nDecision Tree classification report:")
        print(classification_report(y_test, tree_preds, target_names=self.class_names))

    # ---------- 4. Visualization ----------
    def plot_decision_tree(self, save_path="decision_tree.png"):
        plt.figure(figsize=(22, 10))
        plot_tree(
            self.tree_model, feature_names=self.feature_names,
            class_names=self.class_names, filled=True, rounded=True, fontsize=9,
        )
        plt.title("Decision Tree - Structure")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {save_path}")

    def plot_confusion_matrix(self, save_path="confusion_matrix.png"):
        cm = confusion_matrix(self.y_test, self.tree_preds)
        plt.figure(figsize=(5, 4))
        plt.imshow(cm, cmap="Blues")
        plt.title("Decision Tree - Confusion Matrix")
        plt.colorbar()
        ticks = range(len(self.class_names))
        plt.xticks(ticks, self.class_names, rotation=45)
        plt.yticks(ticks, self.class_names)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, cm[i, j], ha="center", va="center",
                          color="white" if cm[i, j] > cm.max() / 2 else "black")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {save_path}")


if __name__ == "__main__":
    pipeline = AutomationLayer()
    pipeline.run()
    pipeline.plot_decision_tree()
    pipeline.plot_confusion_matrix()
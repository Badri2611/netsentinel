"""Regenerate synthetic data, retrain both models and write reports:  python -m netsentinel.pipeline"""
from . import data, train_flow, train_log

if __name__ == "__main__":
    print("== generating synthetic data ==");  data.generate_all()
    print("\n== training log model ==");        train_log.train()
    print("\n== training flow model ==");       train_flow.train()
    print("\nDone. Models in ./models, metrics in ./reports.")

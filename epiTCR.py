"""Train an epiTCR model and predict TCR-peptide binding with it.

Two chain settings are supported:
    ce   CDR3b + epitope
    cem  CDR3b + epitope + full length MHC

Example
-------
    python3 epiTCR.py \
        --trainfile data/split_data/with_mhc/train/train.csv \
        --testfile  data/split_data/with_mhc/test/test01.csv \
        --chain cem
"""

import pickle
import sys
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import src.modules.processor as Processor

BINDING_THRESHOLD = 0.5

# One entry per chain setting: the hyper-parameters published with the paper,
# and the encoders that turn the raw sequences into BLOSUM62 features.
CHAIN_SETTINGS = {
    "ce": {
        "label": "without MHC",
        "classifier": dict(bootstrap=False, max_features=15, n_estimators=300),
        "encode_train": Processor.dataRepresentationDownsamplingWithoutMHCb,
        "encode_test": Processor.dataRepresentationBlosum62WithoutMHCb,
        "default_model": "models/rdforestWithoutMHCModel.pickle",
    },
    "cem": {
        "label": "with MHC",
        "classifier": dict(max_features=20, n_estimators=300),
        "encode_train": Processor.dataRepresentationDownsamplingWithMHCb,
        "encode_test": Processor.dataRepresentationBlosum62WithMHCb,
        "default_model": "models/rdforestWithMHCModel.pickle",
    },
}


def parse_args(argv=None):
    parser = ArgumentParser(description="Train an epiTCR model and predict with it")
    parser.add_argument("-tr", "--trainfile", required=True,
                        help="CSV file with the training TCR sequences")
    parser.add_argument("-te", "--testfile", required=True,
                        help="CSV file with the TCR sequences to predict")
    parser.add_argument("-c", "--chain", default="ce", choices=sorted(CHAIN_SETTINGS),
                        help="Chain(s) to use: ce (cdr3b+epitope) or "
                             "cem (cdr3b+epitope+mhc). Default: ce")
    parser.add_argument("-o", "--outfile", default="output.csv",
                        help="Where to write the predictions. Default: output.csv")
    parser.add_argument("-s", "--savemodel", default=None,
                        help="Where to write the trained model. Defaults to "
                             "epitcr_<chain>_model.pickle in the working directory. "
                             "Pass a path under models/ only if you mean to replace "
                             "the released pre-trained model.")
    return parser.parse_args(argv)


def train_model(train_data, setting):
    """Fit a random forest on the downsampled, BLOSUM62-encoded training set."""
    features, labels = setting["encode_train"](train_data)
    classifier = RandomForestClassifier(n_jobs=-1, random_state=42,
                                        **setting["classifier"])
    return classifier.fit(features, np.ravel(labels))


def predict(model, test_data, setting):
    """Return test_data with a predicted probability and a binary call added."""
    probabilities = model.predict_proba(setting["encode_test"](test_data))[:, 1]
    predictions = pd.concat(
        [test_data.reset_index(drop=True),
         pd.DataFrame({"predict_proba": probabilities})],
        axis=1,
    )
    predictions["binder_pred"] = (
        predictions["predict_proba"] >= BINDING_THRESHOLD
    ).astype(int)
    return predictions


def main(argv=None):
    args = parse_args(argv)
    setting = CHAIN_SETTINGS[args.chain]
    model_path = args.savemodel or f"epitcr_{args.chain}_model.pickle"

    print("Loading and encoding the dataset...")
    train_data = pd.read_csv(args.trainfile)
    test_data = pd.read_csv(args.testfile)

    print(f"Training Random Forest {setting['label']}...")
    model = train_model(train_data, setting)
    with open(model_path, "wb") as handle:
        pickle.dump(model, handle)
    print(f"Model saved to {model_path}")

    print(f"Evaluating Random Forest {setting['label']}...")
    predict(model, test_data, setting).to_csv(args.outfile, index=False)
    print(f"Predictions written to {args.outfile}")
    print("Done!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

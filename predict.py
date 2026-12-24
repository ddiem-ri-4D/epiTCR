"""Predict TCR-peptide binding with a pre-trained epiTCR model.

The input needs the sequence columns only (CDR3b, epitope and, for the cem
chain, MHC); a binder column is not required.

Example
-------
    python3 predict.py \
        --testfile  data/split_data/with_mhc/test/test01.csv \
        --modelfile models/rdforestWithMHCModel.pickle \
        --chain cem
"""

import pickle
import sys
from argparse import ArgumentParser

import pandas as pd

import src.modules.processor as Processor

BINDING_THRESHOLD = 0.5

ENCODERS = {
    "ce": ("without MHC", Processor.dataRepresentationBlosum62WithoutMHCb),
    "cem": ("with MHC", Processor.dataRepresentationBlosum62WithMHCb),
}


def parse_args(argv=None):
    parser = ArgumentParser(description="Predict with a pre-trained epiTCR model")
    parser.add_argument("-te", "--testfile", required=True,
                        help="CSV file with the TCR sequences to predict")
    parser.add_argument("-mf", "--modelfile", required=True,
                        help="Pickle file holding the trained model")
    parser.add_argument("-c", "--chain", default="ce", choices=sorted(ENCODERS),
                        help="Chain(s) to use: ce (cdr3b+epitope) or "
                             "cem (cdr3b+epitope+mhc). Default: ce")
    parser.add_argument("-o", "--outfile", default="output.csv",
                        help="Where to write the predictions. Default: output.csv")
    return parser.parse_args(argv)


def predict(model, test_data, encode):
    """Return test_data with a predicted probability and a binary call added."""
    probabilities = model.predict_proba(encode(test_data))[:, 1]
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
    label, encode = ENCODERS[args.chain]

    test_data = pd.read_csv(args.testfile)
    with open(args.modelfile, "rb") as handle:
        model = pickle.load(handle)

    print(f"Evaluating Random Forest {label}...")
    predict(model, test_data, encode).to_csv(args.outfile, index=False)
    print(f"Predictions written to {args.outfile}")
    print("Done!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

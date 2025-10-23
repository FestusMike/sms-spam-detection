import argparse
from src.train import train_and_evaluate
from src.predict import predict_texts

def main():
    p = argparse.ArgumentParser(description="SMS Spam Detection CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train models and save best pipeline")
    p_train.add_argument(
        "--data",
        default="data/SMSSpamCollection",
        help="Path to UCI SMS file (tab-separated: label<TAB>text)",
    )
    p_train.add_argument(
        "--out",
        default="models/best_pipeline.joblib",
        help="Where to save the best pipeline",
    )

    p_pred = sub.add_parser("predict", help="Predict one or more messages")
    p_pred.add_argument("texts", nargs="+", help="Message(s) to classify")
    p_pred.add_argument(
        "--model",
        default="models/best_pipeline.joblib",
        help="Path to saved pipeline",
    )
    p_pred.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Spam threshold on probability/score (default: 0.5)",
    )

    args = p.parse_args()

    if args.cmd == "train":
        train_and_evaluate(args.data, args.out)
    elif args.cmd == "predict":
        results = predict_texts(args.texts, args.model, threshold=args.threshold)
        for t, (label, prob) in zip(args.texts, results):
            print(f"[{label:<4}] {prob:.3f} :: {t}")

if __name__ == "__main__":
    main()

from _bootstrap import bootstrap

bootstrap()

import argparse

from hospital_emotion_recognition.training.train import train_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Swin Transformer Tiny only.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    comparison = train_experiments(
        config_path=args.config,
        models=["swin_t"],
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print("\nSwin-T training result:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()

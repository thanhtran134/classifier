import joblib
import argparse
import yaml


def load_config(path="classifier/src/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_model(model_path):
    return joblib.load(model_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, required=True, help="Input text")
    parser.add_argument("--config", type=str, default="src/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)

    model = load_model(config["output"]["model_path"])

    prediction = model.predict([args.text])[0]

    label_map = {0: "ham", 1: "spam"}

    print(f"Prediction: {label_map[prediction]}")


if __name__ == "__main__":
    main()
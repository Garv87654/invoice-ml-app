import joblib
from pathlib import Path

from data_preprocessing import (
    load_invoice_data,
    apply_labels,
    prepare_features,
    split_data,
    scale_features
)

from modeling_evaluation import (
    train_random_forest,
    evaluate_classifier
)


FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "freight",
    "total_item_quantity",
    "total_item_dollars"
]

TARGET = "flag_invoice"


def main():
    # 🔹 Paths
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    # 🔹 Load data
    final_df = load_invoice_data()
    final_df = apply_labels(final_df)

    # 🔹 Prepare data
    x, y = prepare_features(final_df, FEATURES, TARGET)
    x_train, x_test, y_train, y_test = split_data(x, y)

    # 🔹 Scale features
    x_train_scaled, x_test_scaled = scale_features(x_train, x_test)

    # 🔹 Train model (UPDATED)
    model = train_random_forest(x_train_scaled, y_train)

    # 🔹 Evaluate model
    evaluate_classifier(
        model,
        x_test_scaled,
        y_test,
        "Random Forest Classifier"
    )

    # 🔹 Save model (IMPORTANT NAME FIXED)
    model_path = model_dir / "predict_invoice_flag_model.pkl"
    joblib.dump(model, model_path)

    print(f"\nModel saved at: {model_path}")


if __name__ == "__main__":
    main()
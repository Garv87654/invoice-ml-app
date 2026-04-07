from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, make_scorer, f1_score


# 🔹 Train Random Forest with GridSearch
def train_random_forest(x_train, y_train):

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
        n_jobs=1
    )

    model.fit(x_train, y_train)

    return model

# 🔹 Evaluate Model
def evaluate_classifier(model, x_test, y_test, model_name):

    preds = model.predict(x_test)

    accuracy = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds)

    print(f"\n{model_name} Performance")
    print(f"Accuracy: {accuracy:.2f}")
    print(report)
from config import CONFIG
from src.data import load_data
from src.features import prepare_features
from src.model import get_model
from src.evaluate import evaluate

from sklearn.model_selection import train_test_split

df = load_data(CONFIG["data_path"])

X, y = prepare_features(df)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=CONFIG["test_size"],
    random_state=CONFIG["random_state"]
)

model = get_model()

model.fit(X_train, y_train)

score = evaluate(model, X_test, y_test)

print("Accuracy:", score)
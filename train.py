from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from data_preprocessing import clean_data, load_data, split_data


def train_model(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    return {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": root_mean_squared_error(y_test, predictions),
        "R2": r2_score(y_test, predictions),
    }


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = split_data(clean_data(load_data()))
    model = train_model(X_train, y_train)
    scores = evaluate_model(model, X_test, y_test)
    print(f"Trained on {len(X_train)} houses, tested on {len(X_test)}")
    print(f"MAE:  {scores['MAE']:,.0f}")
    print(f"RMSE: {scores['RMSE']:,.0f}")
    print(f"R2:   {scores['R2']:.2f}")

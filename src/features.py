def prepare_features(df):

    df = df.select_dtypes(include=["number"])

    # Missing values fill karo
    df = df.fillna(df.mean())

    X = df.drop("Survived", axis=1)
    y = df["Survived"]

    return X, y
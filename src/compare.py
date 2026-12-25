from src.cleaner import clean_data, split_by_year, split_xy
from src.loader import load_data
from src.train import build_glm, build_lgbm


def main():
    df = clean_data(load_data("data/raw/crash_data.xlsx"))
    df = df[df["Year of crash"].between(2021, 2024)]

    train, valid = split_by_year(df, test_year=2024)
    X_train, y_train = split_xy(train)
    X_valid, y_valid = split_xy(valid)

    valid = valid.copy()
    for name, model in [("glm", build_glm()), ("lgbm", build_lgbm())]:
        model.fit(X_train, y_train)
        valid[name] = model.predict_proba(X_valid)[:, 1]

    for col in ["RUM - code", "Key TU type", "Other TU type"]:
        table = valid.groupby(col).agg(
            crashes=("is_severe", "size"),
            actual=("is_severe", "mean"),
            glm=("glm", "mean"),
            lgbm=("lgbm", "mean"),
        )
        table = table[table["crashes"] >= 100]  # small groups are mostly noise
        table["gap"] = table["lgbm"] - table["glm"]
        biggest = table.sort_values("gap", key=abs, ascending=False).head(8)
        print(f"\n--- {col} ---")
        print(biggest.round(3))


if __name__ == "__main__":
    main()
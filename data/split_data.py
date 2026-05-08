import os
import pandas as pd
from sklearn.model_selection import train_test_split


def random_split(
    input_path,
    output_dir,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42
):
    assert train_ratio + val_ratio + test_ratio == 1.0

    df = pd.read_csv(input_path)
    df = df.rename(columns={
        "Day 30": "label",
        "Day 1": "day1_popularity"})
    # ===== 第一步：train / temp =====
    train_df, temp_df = train_test_split(
        df,
        test_size=(1 - train_ratio),
        random_state=seed,
        shuffle=True
    )

    # ===== 第二步：val / test =====
    val_size = val_ratio / (val_ratio + test_ratio)

    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_size),
        random_state=seed,
        shuffle=True
    )

    # ===== 保存 =====
    os.makedirs(output_dir, exist_ok=True)

    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

    print("Split done:")
    print(f"Train: {len(train_df)}")
    print(f"Val:   {len(val_df)}")
    print(f"Test:  {len(test_df)}")


if __name__ == "__main__":
    random_split(
        input_path="data/csv/basic_view_pn.csv",
        output_dir="data/csv/",
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42
    )

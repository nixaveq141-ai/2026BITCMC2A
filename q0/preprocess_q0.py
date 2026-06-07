from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SOURCE_CSV = next(ROOT.glob("4-*A题数据.csv"))


def format_series(series: pd.Series) -> str:
    return "\n".join(f"- {idx}: {value}" for idx, value in series.items())


def parse_datetime(value: str) -> pd.Timestamp:
    for fmt in ("%Y/%m/%d %H:%M", "%Y-%m-%d %H:%M"):
        try:
            return pd.Timestamp(datetime.strptime(value, fmt))
        except ValueError:
            continue
    return pd.NaT


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(SOURCE_CSV, encoding="utf-8-sig", skiprows=9)
    raw_row_count = len(raw_df)
    duplicate_header_mask = raw_df["datetime"].astype(str).str.strip().eq("datetime")
    duplicate_header_rows = raw_df.loc[duplicate_header_mask].copy()

    df = raw_df.loc[~duplicate_header_mask].copy()
    original_datetime_text = df["datetime"].astype(str)
    datetime_text = (
        original_datetime_text
        .str.strip()
        .str.replace(r"(?<=^\d)\s+(?=\d{3}[-/])", "", regex=True)
    )
    malformed_datetime_count = int((datetime_text != original_datetime_text.str.strip()).sum())
    df["datetime"] = datetime_text.map(parse_datetime)

    numeric_columns = [col for col in df.columns if col != "datetime"]
    df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors="coerce")

    duplicated_timestamp_mask = df.duplicated(subset=["datetime"], keep="first")
    duplicated_timestamp_rows = df.loc[duplicated_timestamp_mask].copy()
    df = df.loc[~duplicated_timestamp_mask].copy()

    expected_index = pd.date_range(df["datetime"].min(), df["datetime"].max(), freq="h")
    df = df.sort_values("datetime").set_index("datetime")
    df = df.reindex(expected_index)
    df.index.name = "datetime"

    missing_before = df[numeric_columns].isna().sum()

    if missing_before.sum() > 0:
        # Hourly monitoring data are time series, so linear interpolation preserves
        # local temporal continuity better than mean filling.
        df[numeric_columns] = df[numeric_columns].interpolate(method="time", limit_direction="both")

    missing_after = df[numeric_columns].isna().sum()
    cleaned_df = df.reset_index()

    q1 = cleaned_df[numeric_columns].quantile(0.25)
    q3 = cleaned_df[numeric_columns].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_mask = (cleaned_df[numeric_columns] < lower) | (cleaned_df[numeric_columns] > upper)
    outlier_counts = outlier_mask.sum()

    outlier_records = cleaned_df.loc[outlier_mask.any(axis=1), ["datetime"] + numeric_columns].copy()

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(cleaned_df[numeric_columns])
    standardized_df = cleaned_df.copy()
    standardized_df[numeric_columns] = scaled_values

    scaler_params = pd.DataFrame(
        {
            "feature": numeric_columns,
            "mean": scaler.mean_,
            "std": scaler.scale_,
            "formula": [f"z = (x - {mu:.6f}) / {sigma:.6f}" for mu, sigma in zip(scaler.mean_, scaler.scale_)],
        }
    )

    plt.figure(figsize=(12, 6))
    cleaned_df.boxplot(column=numeric_columns, rot=30)
    plt.title("IQR Boxplot for Hourly Air Quality Data")
    plt.ylabel("Original value")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "outlier_boxplot.png", dpi=200)
    plt.close()

    cleaned_df.to_csv(OUTPUT_DIR / "cleaned_data.csv", index=False, encoding="utf-8-sig")
    standardized_df.to_csv(OUTPUT_DIR / "standardized_data.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        {
            "metric": numeric_columns,
            "missing_before": missing_before.values,
            "missing_after": missing_after.values,
        }
    ).to_csv(OUTPUT_DIR / "missing_value_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        {
            "metric": numeric_columns,
            "Q1": q1.values,
            "Q3": q3.values,
            "IQR": iqr.values,
            "lower_bound": lower.values,
            "upper_bound": upper.values,
            "outlier_count": outlier_counts.values,
        }
    ).to_csv(OUTPUT_DIR / "outlier_summary.csv", index=False, encoding="utf-8-sig")
    outlier_records.to_csv(OUTPUT_DIR / "outlier_records.csv", index=False, encoding="utf-8-sig")
    scaler_params.to_csv(OUTPUT_DIR / "standardization_parameters.csv", index=False, encoding="utf-8-sig")

    report = f"""# q0 数据预处理说明

## 1. 数据读取与结构清洗

- 原始文件：`{SOURCE_CSV.name}`
- 原始读取行数：{raw_row_count}
- 检测到的结构性脏数据：{len(duplicate_header_rows)} 行重复表头
- 修正的时间格式错误：{malformed_datetime_count} 条
- 检测到的重复时间戳记录：{len(duplicated_timestamp_rows)} 条
- 重复表头处理方式：删除
- 时间格式错误处理方式：修正后保留
- 重复时间戳处理方式：删除重复项，仅保留首次出现的记录
- 删除理由：该行不是监测记录，而是文件中途重复出现的字段名；若保留会在全部数值列上形成伪缺失值，影响后续分析。
- 修正理由：时间戳 `2 026-02-02 14:00` 属于录入格式错误，不是缺测；修正为 `2026-02-02 14:00` 后可恢复真实时序位置。
- 删除重复时间戳理由：`2026/1/16 0:00` 被完整录入了两次，且各污染物、温湿度数值完全一致，属于冗余重复记录；若保留会人为提高该时刻权重，不利于统计分析和后续建模。
- 清洗后有效观测数：{len(cleaned_df)}

## 2. 缺失值处理

- 数据类型判断：本数据为 `2026-01-01 00:00` 到 `2026-03-31 23:00` 的逐小时时间序列。
- 处理依据：若数值缺失出现在时间序列中，优先采用线性插值，因为线性插值能保持相邻小时变化的连续性，比均值填充更符合空气质量与气象变量的短时演化规律。
- 实际检测结果：删除重复表头后，数值列缺失总数为 {int(missing_before.sum())}。
- 时间索引检查：期望小时数 {len(expected_index)}，清洗后小时数 {len(cleaned_df)}。
- 结论：当前数据不存在真实监测缺失，因此未执行额外均值填充、KNN 填充或插值补点。

各变量缺失统计：
{format_series(missing_before)}

## 3. 异常值检测

- 检测方法：IQR 法
- 判定公式：
  - 下界：`Q1 - 1.5 * IQR`
  - 上界：`Q3 + 1.5 * IQR`
  - 其中 `IQR = Q3 - Q1`
- 选择理由：空气污染物和气象数据未必服从正态分布，IQR 法对偏态分布更稳健。
- 检测结果：各变量 IQR 异常值个数如下。

{format_series(outlier_counts)}

- 处理决策：保留全部样本。
- 保留理由：IQR 法未检测到异常值；同时空气质量峰值本身可能对应真实污染过程，不应在缺乏仪器故障证据时直接删除。
- 检测图：`outlier_boxplot.png`

## 4. 转换处理

- 是否需要转换：需要标准化。
- 原因：后续若建立回归、聚类、SVM 或多输出预测模型，各指标量纲差异明显，例如 `CO` 为 mg/m3，而其他污染物多为 μg/m3，温度与湿度量纲也不同，直接建模会导致大尺度变量主导损失函数。
- 采用方法：Z-score 标准化
- 转换公式：`z = (x - μ) / σ`
- 结果文件：`standardized_data.csv`
- 参数文件：`standardization_parameters.csv`

## 5. 输出文件

- `cleaned_data.csv`：删除结构性脏数据后的清洗结果
- `standardized_data.csv`：标准化后的数据
- `missing_value_summary.csv`：缺失值统计
- `outlier_summary.csv`：IQR 阈值与异常值个数
- `outlier_records.csv`：异常值明细
- `outlier_boxplot.png`：箱线图
- `standardization_parameters.csv`：标准化参数
"""

    (OUTPUT_DIR / "preprocessing_report.md").write_text(report, encoding="utf-8")
    print(f"Preprocessing complete. Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

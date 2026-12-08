"""Cleaning steps that match the Data Wrangler export on the loan book.

The same function runs on pandas (sampled, in Demo 2) and on pyspark.pandas (full data, through
`spark_df.pandas_api()`), so training and scoring use one definition.
"""
from __future__ import annotations

PRODUCT_TYPES = ("mortgage", "heloc", "auto", "card", "personal")


def clean_loan_book(df):
    """Apply the Data Wrangler steps in the same order they were recorded.

    1. Drop exact duplicate rows.
    2. Strip whitespace from employment_type.
    3. Lowercase employment_type.
    4. Replace "self-employed" with "self_employed".
    5. Fill missing annual_income with the median.
    6. One-hot encode product_type into product_type_<value> columns.

    Works on pandas and pyspark.pandas DataFrames. Steps use only operations both support.
    """
    out = df.drop_duplicates()
    employment = out["employment_type"].str.strip().str.lower()
    employment = employment.str.replace("self-employed", "self_employed")
    out = out.assign(employment_type=employment)

    median_income = out["annual_income"].median()
    out = out.assign(annual_income=out["annual_income"].fillna(median_income))

    for product in PRODUCT_TYPES:
        out = out.assign(**{f"product_type_{product}": (out["product_type"] == product).astype("int64")})
    return out

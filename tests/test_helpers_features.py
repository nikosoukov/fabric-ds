from data_gen.loan_book import EMPLOYMENT_WEIGHTS, PRODUCT_WEIGHTS, PROVINCE_WEIGHTS
from ds_helpers.features import CATEGORIES, CODE_COLUMNS, MODEL_INPUT_COLS, NUMERIC_FEATURES, case_expression, category_code


def test_model_inputs_are_numeric_features_then_codes():
    assert MODEL_INPUT_COLS == NUMERIC_FEATURES + CODE_COLUMNS
    assert len(MODEL_INPUT_COLS) == 17 and len(set(MODEL_INPUT_COLS)) == 17
    assert CODE_COLUMNS == ["province_code", "product_type_code", "employment_type_code", "rate_type_code"]


def test_category_code_maps_known_missing_and_unknown_values():
    assert category_code("ON", CATEGORIES["province"]) == 0.0
    assert category_code("QC", CATEGORIES["province"]) == 1.0
    assert category_code("variable", CATEGORIES["rate_type"]) == 1.0
    assert category_code(None, CATEGORIES["rate_type"]) == -1.0
    assert category_code("ZZ", CATEGORIES["province"]) == -1.0


def test_case_expression_is_spark_sql_with_a_missing_branch():
    sql = case_expression("product_type", CATEGORIES["product_type"])
    assert sql.startswith("CASE WHEN product_type = 'mortgage' THEN 0.0")
    assert "WHEN product_type = 'personal' THEN 4.0" in sql
    assert sql.endswith("ELSE -1.0 END")


def test_codes_cover_every_category_the_generator_produces():
    assert set(CATEGORIES["province"]) == set(PROVINCE_WEIGHTS)
    assert set(CATEGORIES["product_type"]) == set(PRODUCT_WEIGHTS)
    assert set(CATEGORIES["employment_type"]) == set(EMPLOYMENT_WEIGHTS)
    assert set(CATEGORIES["rate_type"]) == {"fixed", "variable"}

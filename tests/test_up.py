from deltalake import DeltaTable

from data_gen.loan_book import generate_silver_customers
from deploy.up import write_delta


def test_write_delta_accepts_a_pandas_frame(tmp_path):
    frame = generate_silver_customers(n=1_000)
    uri = str(tmp_path / "customers")
    write_delta(uri, frame)
    table = DeltaTable(uri).to_pyarrow_dataset().to_table()
    assert table.num_rows == 1_000
    assert str(table.schema.field("customer_since").type) == "date32[day]"
    write_delta(uri, frame)  # overwrite is idempotent
    assert DeltaTable(uri).to_pyarrow_dataset().count_rows() == 1_000

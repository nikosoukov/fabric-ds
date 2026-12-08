def test_packages_import():
    import data_gen
    import ds_helpers

    assert data_gen is not None and ds_helpers is not None

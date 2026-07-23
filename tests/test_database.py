"""Database bootstrap tests."""

from app.database.sqlite import SQLiteDatabase


def test_database_initialization_creates_metadata_table(tmp_path):
    """Initialization must be repeatable and create the foundational schema."""
    database = SQLiteDatabase(f"sqlite:///{tmp_path / 'foundation.db'}")
    database.initialize()
    database.initialize()

    with database.connection() as connection:
        table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='application_metadata'"
        ).fetchone()

    assert table is not None

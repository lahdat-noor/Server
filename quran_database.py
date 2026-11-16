"""One unchanged ordered Quran SQL load; index construction remains in server."""
import sqlite3
import pandas as pd

def load_quran_database(db_path):
    """Load ordered canonical Quran rows for index construction by the server.
    
    The database is the display reference, not a source of evidence that words
    were spoken. Database and SQL failures propagate to the caller."""
    if not db_path.exists():
        raise FileNotFoundError(f"Quran database was not found: {db_path}")

    with sqlite3.connect(db_path) as conn:
        quran_df = pd.read_sql_query(
            """
            SELECT
                sora,
                sora_name_ar,
                aya_no,
                aya_text_emlaey,
                aya_text_tashkil
            FROM quran
            ORDER BY sora, aya_no
            """,
            conn
        )

    print(f"Total Quran ayahs loaded: {len(quran_df)}")
    return quran_df

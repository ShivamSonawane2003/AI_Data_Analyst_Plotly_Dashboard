
import pandas as pd
from sqlalchemy import create_engine

def load_file(file):
    if file.filename.endswith(".csv"):
        return pd.read_csv(file.file)
    if file.filename.endswith(".xlsx"):
        return pd.read_excel(file.file)
    raise ValueError("Unsupported file type")

def load_sql(conn, table):
    engine = create_engine(conn)
    return pd.read_sql_table(table, engine)

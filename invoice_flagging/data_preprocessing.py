import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib


# 🔹 Load data
from pathlib import Path
import sqlite3
import pandas as pd

def load_invoice_data():
    BASE_DIR = Path(__file__).resolve().parent.parent
    db_path = BASE_DIR / "data" / "inventory.db"

    conn = sqlite3.connect(db_path)

    query = """
    WITH purchase_agg AS (
        SELECT
            p.PONumber,
            COUNT(DISTINCT p.Brand) AS total_brands,
            SUM(p.Quantity) AS total_item_quantity,
            SUM(p.Dollars) AS total_item_dollars,
            AVG(julianday(p.ReceivingDate) - julianday(p.PODate)) AS avg_receiving_delay
        FROM purchases p
        GROUP BY p.PONumber
    )

    SELECT
        vi.PONumber,
        vi.Quantity AS invoice_quantity,
        vi.Dollars AS invoice_dollars,
        vi.Freight AS freight,
        (julianday(vi.InvoiceDate) - julianday(vi.PODate)) AS days_po_to_invoice,
        (julianday(vi.PayDate) - julianday(vi.InvoiceDate)) AS days_to_pay,
        pa.total_brands,
        pa.total_item_quantity,
        pa.total_item_dollars,
        pa.avg_receiving_delay
    FROM vendor_invoice vi
    LEFT JOIN purchase_agg pa
        ON vi.PONumber = pa.PONumber
    """

    final_df = pd.read_sql_query(query, conn)
    conn.close()

    return final_df


# 🔹 Create target label
def create_invoice_risk_label(row):
    if abs(row["invoice_dollars"] - row["total_item_dollars"]) > 5:
        return 1
    if row["avg_receiving_delay"] > 10:
        return 1
    return 0


# 🔹 Apply labels
def apply_labels(final_df):
    final_df["flag_invoice"] = final_df.apply(create_invoice_risk_label, axis=1)
    return final_df


# 🔹 Prepare features (NEW - clean approach)
def prepare_features(final_df, features, target):
    x = final_df[features]
    y = final_df[target]
    return x, y


# 🔹 Split data
def split_data(x, y):
    return train_test_split(
        x, y,
        test_size=0.2,
        random_state=42
    )


# 🔹 Scale features
def scale_features(x_train, x_test):
    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    joblib.dump(scaler, "models/scaler.pkl")

    return x_train_scaled, x_test_scaled
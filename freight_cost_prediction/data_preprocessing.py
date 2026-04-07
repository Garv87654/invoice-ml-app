import sqlite3 #sqlite3 → connect to database
from sklearn.model_selection import train_test_split #pandas → handle data
import pandas as pd #train_test_split → split data


def load_vendor_invoice_data(db_path: str): #Load data from SQLite database
    conn = sqlite3.connect(db_path) #Connect to database
    query = "SELECT * FROM vendor_invoice" #SQL query to get all data
    df = pd.read_sql_query(query, conn) #Convert SQL data → pandas DataFrame
    conn.close() #Close connection
    return df #Return data


def prepare_features(df: pd.DataFrame): #Separate input (X) and output (y)
    x = df[["Dollars"]]     # Feature(input)
    y = df["Freight"]       # Target(what we predict)
    return x, y


def split_data(x, y, test_size=0.2, random_state=42): #Split dataset into train and test sets.
    return train_test_split(x , y , test_size=test_size , random_state=random_state)



#################        Database → DataFrame → Features (x, y) → Train/Test Split         ###############
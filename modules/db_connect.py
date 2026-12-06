"""
query_orders.py - connect Python to PostgreSQL and read the orders table.

Setup (one time, in a terminal):
    pip install psycopg-binary

Run:
    python query_orders.py
"""
import os
from dotenv import load_dotenv
import psycopg2

load_dotenv()

# 1. Connection details (change if yours differ).
#    Password is read from an environment variable if set, else falls back to 'root'
#    (fine for local learning; never hardcode real passwords in code you share).
DB_CONFIG = {
    "host": os.getenv("HOST"),
    "port": os.getenv("PORT"),
    "dbname": os.getenv("DBNAME"),
    "user": os.getenv("USER"),
    "password": os.getenv("PGPASSWORD"),
}

def id_db_connect(id: int):
    with psycopg2.connect(**DB_CONFIG) as conn:  # noqa: SIM117
            # 3. A cursor is the object that sends SQL and fetches results.
            with conn.cursor() as cur:
    
                # --- Query 1: first 5 orders ---------------------------------
                cur.execute(
                "SELECT order_id, customer_id, order_date, status, total_amount FROM orders " \
                "WHERE order_id = %s",(id,)
                )
                
                for order_id, customer_id, order_date, status, total in cur.fetchall():
                                print(f"#{order_id:<6} cust={customer_id:<5} {order_date:%Y-%m-%d}  "
                                      f"{status:<10} Rs {total:>10,.2f}")
                
       



def main():
    # 2. Open a connection. 'with' closes it automatically when done.
    with psycopg2.connect(**DB_CONFIG) as conn:  # noqa: SIM117
        # 3. A cursor is the object that sends SQL and fetches results.
        with conn.cursor() as cur:

            # --- Query 1: first 5 orders ---------------------------------
            cur.execute(
                """
                SELECT order_id, customer_id, order_date, status, total_amount
                FROM   orders
                ORDER  BY order_date DESC
                LIMIT  5
                """
            )
            print("Latest 5 orders")
            print("-" * 60)
            for order_id, customer_id, order_date, status, total in cur.fetchall():
                print(f"#{order_id:<6} cust={customer_id:<5} {order_date:%Y-%m-%d}  "
                      f"{status:<10} Rs {total:>10,.2f}")

            # --- Query 2: with a parameter (the SAFE way) ----------------
            # Use %s placeholders, never f-strings, to avoid SQL injection.
            wanted_status = "delivered"
            cur.execute(
                "SELECT count(*), round(avg(total_amount), 2) FROM orders WHERE status = %s",
                (wanted_status,),          # note the comma: it must be a tuple
            )
            count, avg_amount = cur.fetchone()
            print(f"\n'{wanted_status}' orders: {count}, average value: Rs {avg_amount:,.2f}")

            # --- Query 3: orders per status ------------------------------
            cur.execute("SELECT status, count(*) FROM orders GROUP BY status ORDER BY 2 DESC")
            print("\nOrders by status")
            for status, n in cur.fetchall():
                print(f"  {status:<10} {n}")

            # --- Query 4: list all tables in the database ----------------
            cur.execute(
                """
                SELECT table_schema, table_name
                FROM information_schema.tables
                WHERE table_type = 'BASE TABLE'
                  AND table_schema NOT IN ('pg_catalog', 'information_schema')
                ORDER BY table_schema, table_name
                """
            )
            print("\nTables in the database")
            print("-" * 60)
            for table_schema, table_name in cur.fetchall():
                print(f"{table_schema}.{table_name}")



if __name__ == "__main__":
    main()
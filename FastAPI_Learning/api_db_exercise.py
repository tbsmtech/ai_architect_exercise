import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
import psycopg2

load_dotenv()

app = FastAPI()

DB_CONFIG = {
    "host": os.getenv("HOST", "localhost"),
    "port": int(os.getenv("PORT", "5432")),
    "dbname": os.getenv("DBNAME", "ai_analytics_db"),
    "user": os.getenv("USER", "postgres"),
    "password": os.getenv("PGPASSWORD", "root"),
}


# @app.get("/idsearch/{id}")
# def get_order(id: int):
#     conn = None
#     try:
#         conn = psycopg2.connect(**DB_CONFIG)
#         with conn:
#             with conn.cursor() as cur:
#                 query = (
#                     "SELECT order_id, customer_id, order_date, status, total_amount "
#                     "FROM orders WHERE order_id = %s"
#                 )
#                 cur.execute(query, (id,))
#                 row = cur.fetchone()

#         if row is None:
#             raise HTTPException(status_code=404, detail=f"Order {id} not found")

#         order_id, customer_id, order_date, status, total = row
#         return {
#             "order_id": order_id,
#             "customer_id": customer_id,
#             "order_date": order_date.isoformat() if order_date else None,
#             "status": status,
#             "total_amount": float(total) if total is not None else None,
#         }
#     except HTTPException:
#         raise
#     except psycopg2.Error as exc:
#         raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc
#     finally:
#         if conn is not None:
#             conn.close()

@app.get("/citysearch")
def get_customer_details(city: str, gender: str):
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        with conn:
            with conn.cursor() as cur:
                query = (
                    "SELECT  customer_id, first_name, last_name, email, phone, gender, segment "
                    "FROM customers WHERE city = %s and gender = %s"
                )
                cur.execute(query, (city, gender))
                rows = cur.fetchall()

        if rows is None:
            raise HTTPException(status_code=404, detail=f"Customer not found")

        customers = []

        for row in rows:
            customer_id, first_name, last_name, email, phone, gender, segment = row

            customers.append({
                "customer_id": customer_id,
                "first_name": first_name,
                "last_name": last_name,
                "email": email,
                "phone": phone,
                "gender": gender,
                "segment": segment
            })

        return customers
    
        # customer_id, first_name, last_name, email, phone, gender, segment = row
        # return {
        #     "customer_id": customer_id,
        #     "first_name" :first_name,
        #     "last_name" : last_name,
        #     "email" : email,
        #     "phone" : phone,
        #     "gender": gender,
        #     "segment": segment
        #      }
    except HTTPException:
        raise
    except psycopg2.Error as exc:
        raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()

@app.get("/sample")
def sample(id: int, name: str):
    return {
        "id":id,
        "name":name
    }
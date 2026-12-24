
import ssl
import certifi
from pathlib import Path
from getpass import getpass
from dotenv import dotenv_values
from neo4j import GraphDatabase

# Read configuration directly from neo4j.env
env_file = Path(__file__).with_name("neo4j.env")
config = dotenv_values(env_file)

uri = config.get("NEO4J_URI")
username = config.get("NEO4J_USERNAME")
database = config.get("NEO4J_DATABASE")
file_password = config.get("NEO4J_PASSWORD")

# Enter password privately in terminal
entered_password = getpass("Enter your original AuraDB database password: ")

# Compare without displaying either password
print("Password matches .env:", entered_password == file_password)

# Use the manually entered password for connection test
ssl_context = ssl.create_default_context(cafile=certifi.where())

direct_uri = uri.replace("neo4j+s://", "bolt://", 1)

driver = GraphDatabase.driver(
    direct_uri,
    auth=(username, entered_password),
    encrypted=True,
    ssl_context=ssl_context
)

try:
    driver.verify_connectivity()
    print("Neo4j authentication successful!")

    with driver.session(database=database) as session:
        result = session.run("RETURN 'Neo4j is working!' AS message")
        print(result.single()["message"])

except Exception as e:
    print("Error type:", type(e).__name__)
    print("Error:", str(e))

finally:
    driver.close()

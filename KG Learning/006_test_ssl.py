
import ssl
import socket
import certifi

hostname = "066f7f6e.databases.neo4j.io"
port = 7687

contexts = {
    "Python default certificates": ssl.create_default_context(),
    "Certifi certificates": ssl.create_default_context(
        cafile=certifi.where()
    )
}

for name, context in contexts.items():
    print(f"\nTesting: {name}")

    try:
        with socket.create_connection((hostname, port), timeout=10) as sock:
            with context.wrap_socket(sock, server_hostname=hostname) as secure:
                print("SSL connection successful!")
                print("TLS version:", secure.version())

    except Exception as error:
        print("SSL connection failed:", repr(error))


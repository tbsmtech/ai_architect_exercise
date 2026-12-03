import json
from pathlib import Path

json_path = Path(__file__).with_name("cust_details.json")
print(__file__);

with json_path.open(mode="r", encoding="utf-8") as cust_file:
    data = json.load(cust_file)

#print(data["custname"])
#print(data["manager"])

for i in data["roles"]:
    print(i)



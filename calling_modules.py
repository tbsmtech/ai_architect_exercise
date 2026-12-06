print("Vettrivel")



from modules.calc_engine import (
    add,
    subtract,
    multiply,
    divide,
    floor_divide,
    modulo,
    power,
)

first_num = 8
second_num = 3

print(f"add: {add(first_num, second_num)}")
print(f"subtract: {subtract(first_num, second_num)}")
print(f"multiply: {multiply(first_num, second_num)}")
print(f"divide: {divide(first_num, second_num)}")
print(f"floor_divide: {floor_divide(first_num, second_num)}")
print(f"modulo: {modulo(first_num, second_num)}")
print(f"power: {power(first_num, second_num)}")

print("Calling a db connect function and printing the order details")
from modules.db_connect import (id_db_connect)
id_db_connect(input("Enter order id:"))

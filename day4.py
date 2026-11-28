#practising loops
#for loop
for inti in range(1, 7):
    print(inti)

list=['a','b',5,6]
for i in list:
    print(i)


dictpeople=[
{"Name":"Tom", "Age":30, "City":"New York"},
{"Name":"Jack", "Age":30, "City": "Chicago"},
{"Name": "Harry", "Age": 25, "City": "Los Angles"}]

for person in dictpeople:
    for key, value in person.items():
        print(key, value)


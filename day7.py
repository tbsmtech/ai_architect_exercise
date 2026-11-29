#Set examples
Skillsets={"python","SQL","Langchain","Langgraph","Python"}
print("Printing before deletion")
print(Skillsets)

frozenSkillsets=frozenset(Skillsets)

to_be_removed=input("Enter the element to be removed :  ")

Skillsets.discard(to_be_removed)
print("Printing after deletion with discard function to check for error for missing value")
print(Skillsets)

print("Printing before exception handling with remove function to check for error for missing value")
try:
    Skillsets.remove(to_be_removed)
except KeyError: 
    print(f"{to_be_removed}  is not in the set or it is already deleted")

print(frozenSkillsets)
print(to_be_removed)

print("Iterating over the frozen set:")
for skill in frozenSkillsets:
    print(skill)


try:
    frozenSkillsets.discard(to_be_removed)
except AttributeError as error:
    print(f"Cannot discard from a frozenset: {error}")
    
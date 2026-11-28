task=["Eat","Code","Sleep"]

print("Before appending count of task is :", len(task))
print("\n tasklist are ",task)

task.append("Repeat")
print("\n After appending count of task is :", len(task))
print("\n tasklist are ",task)

print("before sorting:",task)
task.sort()
print("after sorting:",task)

task.reverse()
print("after reverse sorting:",task)

print("before loop")
boolfound_code=False

for i in task:
  #  print(i)
    if i == "Code":
        print("I love coding")
        boolfound_code=True
        break
    else:
            boolfound_code=True
            print("I miss coding becase i got  " , i)
print("after loop")

task.extend(["Repeat","Code","Eat"])
print("Count of task':", len(task))
print("tasklist are ",task)


task.sort()
intElementIdx=0
intElementvalue=''

for i in range(len(task)-1):
     if intElementIdx==len(task)-1:
         break
     strCurrValue=task[intElementIdx]
     strNxtValue=task[intElementIdx+1]
     if strCurrValue==strNxtValue:
            print("Duplicate element found at index:",intElementIdx)
            print("Duplicate element value is:",task[intElementIdx])
            intElementIdx+=1
          #  intElementvalue=task[intElementIdx]
     else:
            intElementIdx+=1
           # intElementvalue=task[intElementIdx]


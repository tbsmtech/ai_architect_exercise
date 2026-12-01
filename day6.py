#Dictionary examples
profile={
    "Name" :"Karthik",
    "Age" :"25",
    "Sex" :"M"
}
profile_address={
    "State" :"TN",
    "Country" :"IN",
    "City" :"Chennai"
}
print("Printing Profile  " , profile)
print("Printing Profile address " , profile_address)

profile["AADHAR"]="123456789012"
print("Added new element AADHAR to profile")
print(profile)

combined_profile= profile | profile_address
print("Merged both profile and profile address into one dictionary")
print(combined_profile)

print("Removed element AADHAR from merged Dictionary")
combined_profile.pop("AADHAR")
#print(combined_profile)

for i in combined_profile:
    print( i, "\t:" , combined_profile[i])  
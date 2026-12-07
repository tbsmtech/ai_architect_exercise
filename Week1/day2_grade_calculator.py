# grade_manager.py

# Using a list of dictionaries so duplicate names (like two Priyas) don't overwrite each other
students = []

def get_grade(mark):
    if mark >= 90:
        return "A"
    elif mark >= 80:
        return "B"
    elif mark >= 70:
        return "C"
    elif mark >= 60:
        return "D"
    else:
        return "E"


def add_student():
    # Validate name (cannot be empty)
    while True:
        name = input("Enter student name: ").strip()
        if name:
            break
        print("Name cannot be empty. Please try again.")

    # Validate mark (must be a number between 0 and 100)
    while True:
        raw_mark = input("Enter mark (0-100): ").strip()
        try:
            mark = int(raw_mark)
            if 0 <= mark <= 100:
                break
            else:
                print("Invalid mark. Please enter a number between 0 and 100.")
        except ValueError:
            print("Invalid input. Please enter a whole number.")

    students.append({"name": name, "mark": mark})
    print(f"Added {name} (Mark: {mark}, Grade: {get_grade(mark)})\n")


def show_results():
    # Handle checking results before adding any students
    if not students:
        print("\nNo students added yet. Add a student first!\n")
        return

    print("\n" + "-" * 30)
    print(f"{'Name':<15} {'Mark':<8} {'Grade'}")
    print("-" * 30)

    for s in students:
        grade = get_grade(s["mark"])
        print(f"{s['name']:<15} {s['mark']:<8} {grade}")

    print("-" * 30)

    # Calculate class stats
    marks = [s["mark"] for s in students]
    average = sum(marks) / len(marks)
    highest = max(marks)
    lowest = min(marks)

    print(f"Average: {average:.1f}")
    print(f"Highest: {highest}  Lowest: {lowest}\n")


def main():
    while True:
        print("1. Add student")
        print("2. Show results")
        print("3. Quit")
        choice = input("Choose an option (1-3): ").strip()

        if choice == "1":
            add_student()
        elif choice == "2":
            show_results()
        elif choice == "3":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.\n")


if __name__ == "__main__":
    main()
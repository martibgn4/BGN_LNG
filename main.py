
def example_function():
    print("Hello World!")


class Person:
    def __init__(self, name, age, net_worth=0, is_couple=False):
        self.name = name
        self.age = age
        self.net_worth = net_worth

class Couple:
    def __init__(self, person1, person2):
        self.person1 = person1
        self.person2 = person2

    def total_net_worth(self):
        return self.person1.net_worth + self.person2.net_worth

    def combined_age(self):
        return self.person1.age + self.person2.age

    def print_couple_names(self):
        print(f"Name of first person in the couple is {self.person1.name}")
        print(f"Name of second person in the couple is {self.person2.name}")





if __name__ == "__main__":

    a = 100
    b = 200

    c = a + b


    print(f"The result of a + b is {c}.")


    #
    # example_function()
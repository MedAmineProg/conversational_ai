import json
import random
from faker import Faker

fake = Faker()

def generate_working_hours():
    """Generates random working hours."""
    start_hour = random.randint(7, 10) # Start between 7 AM and 10 AM
    end_hour = random.randint(15, 19) # End between 3 PM and 7 PM
    return f"{start_hour % 12 if start_hour % 12 != 0 else 12} AM - {end_hour % 12 if end_hour % 12 != 0 else 12} PM"

def generate_availability_days():
    """Generates a random list of available weekdays."""
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    # Ensure at least 3 days, and typically weekdays
    num_days = random.randint(3, 5)
    available_days = random.sample(days[:5], k=min(num_days, 5)) # Prioritize weekdays
    if num_days > 5 and random.choice([True, False]): # Occasionally add a weekend day
        available_days.append(random.choice(days[5:]))
    return sorted(available_days, key=days.index)

def create_fake_agent_data(num_agents=10):
    """Creates a list of fake agent data."""
    agents_data = []
    for _ in range(num_agents):
        agent = {
            "name": fake.name(),
            "working_hours": generate_working_hours(),
            "availability_days": generate_availability_days()
        }
        agents_data.append(agent)
    return agents_data

if __name__ == "__main__":
    num_agents_to_generate = 20 # You can change this number
    fake_agents = create_fake_agent_data(num_agents_to_generate)
    
    # Define the output file path (relative to the script location or absolute)
    # For this example, let's assume it saves in the same directory as the script
    # or you can specify an absolute path like 'c:\Users\abidm\Call Assistant\agent_availability.json'
    output_file_path = 'agent_availability.json' 
    
    try:
        with open(output_file_path, 'w') as f:
            json.dump(fake_agents, f, indent=4)
        print(f"Successfully generated {num_agents_to_generate} fake agents to {output_file_path}")
    except IOError as e:
        print(f"Error writing to file {output_file_path}: {e}")
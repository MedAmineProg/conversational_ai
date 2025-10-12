from faker import Faker
import json
import random

fake = Faker()

# --- Configuration for Fake Data ---
NUM_ARTICLES = 50  # Number of fake knowledge base articles to generate

# Possible topics or categories for your FAQs
CATEGORIES = [
    "Billing", "Account Management", "Product Features", 
    "Troubleshooting", "Technical Support", "Shipping", "Returns"
]

# Templates for questions and answers to make them more varied
QUESTION_TEMPLATES = [
    "How do I {verb} my {noun}?",
    "What is the process for {gerund} a {noun}?",
    "Can you tell me more about {noun_phrase}?",
    "I'm having trouble with {noun_phrase}, what should I do?",
    "Where can I find information on {noun_phrase}?"
]

ANSWER_TEMPLATES = [
    "To {verb} your {noun}, you need to first {action_step1}, then {action_step2}. You can find more details at {url}.",
    "The process for {gerund} a {noun} involves {action_step1}. Please ensure you have your {document_needed} ready. For assistance, call {phone_number}.",
    "Regarding {noun_phrase}, it is a {description}. Many users find it helpful for {benefit}. Check our website {url} for examples.",
    "If you're having trouble with {noun_phrase}, please try {solution_step1} or {solution_step2}. If the issue persists, contact support at {email}.",
    "Information on {noun_phrase} can be found in our {document_type} located at {url}. It covers {detail1} and {detail2}."
]

# Helper function to create more realistic text parts
def get_verb():
    return fake.word(part_of_speech='verb')

def get_noun():
    return fake.word(part_of_speech='noun')

def get_gerund(): # A verb ending in -ing
    return fake.word(part_of_speech='verb') + "ing"

def get_noun_phrase():
    return fake.bs() # Business slogan or catchphrase, often noun-like

def get_action_step():
    return fake.sentence(nb_words=random.randint(3, 7)).strip('.')

def get_document_type():
    return random.choice(["guide", "manual", "FAQ section", "tutorial video", "blog post"])


def generate_kb_article(article_id):
    category = random.choice(CATEGORIES)
    
    # Generate a question
    q_template = random.choice(QUESTION_TEMPLATES)
    question = q_template.format(
        verb=get_verb(), 
        noun=get_noun(), 
        gerund=get_gerund(), 
        noun_phrase=get_noun_phrase()
    ).capitalize()
    if not question.endswith('?'):
        question += '?'

    # Generate an answer
    a_template = random.choice(ANSWER_TEMPLATES)
    answer = a_template.format(
        verb=get_verb(),
        noun=get_noun(),
        gerund=get_gerund(),
        noun_phrase=get_noun_phrase(),
        action_step1=get_action_step(),
        action_step2=get_action_step(),
        solution_step1=get_action_step(),
        solution_step2=get_action_step(),
        url=fake.url(),
        phone_number=fake.phone_number(),
        email=fake.company_email(),
        document_needed=fake.word() + " ID",
        description=fake.catch_phrase(),
        benefit=fake.bs(),
        document_type=get_document_type(),
        detail1=fake.sentence(nb_words=5).strip('.'),
        detail2=fake.sentence(nb_words=5).strip('.')
    ).capitalize()

    return {
        "id": f"kb_{article_id:03}",
        "category": category,
        "question": question,
        "answer": answer,
        "keywords": [fake.word() for _ in range(random.randint(3, 7))],
        "last_updated": fake.iso8601()
    }

if __name__ == "__main__":
    knowledge_base = []
    for i in range(NUM_ARTICLES):
        knowledge_base.append(generate_kb_article(i + 1))
    
    # Output to a JSON file (or any other format you need)
    output_filename = "fake_knowledge_base.json"
    with open(output_filename, 'w') as f:
        json.dump(knowledge_base, f, indent=4)
    
    print(f"Successfully generated {NUM_ARTICLES} fake knowledge base articles to {output_filename}")
import re
import torch
from model import MiniGPT

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

checkpoint = torch.load("checkpoints/mini_llm.pt", map_location=device)

LABEL_LINE_RE = re.compile(r"^([A-Za-z][A-Za-z \-]{0,30}):\s*(.+)$")

def load_qa_pairs(path="data/train.txt"):
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    for block in text.strip().split("\n\n"):
        block = block.strip()
        match = LABEL_LINE_RE.match(block)
        if match:
            label = match.group(1).strip()
            answer = match.group(2).strip()
            pairs.append((label, answer))
    return pairs

QA_PAIRS = load_qa_pairs()

STOPWORDS = {"what", "is", "the", "of", "a", "an", "tell", "me", "about", "ang", "ano", "sa", "po"}

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text

def content_words(text):
    words = normalize(text).split()
    return [w for w in words if w not in STOPWORDS]

def find_best_match(user_question):
    user_words = set(content_words(user_question))
    if not user_words:
        user_words = set(normalize(user_question).split())

    best_overlap = 0.0
    best_label = None
    best_answer = None

    for label, answer in QA_PAIRS:
        label_words = set(content_words(label))
        if not label_words:
            continue
        overlap = len(user_words & label_words) / len(label_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = label
            best_answer = answer

    return best_label, best_answer, best_overlap

print("\nMini LLM Agent (TMC)")
print("Ask about TMC's Mission, Vision, Goal, Philosophy, Slogan, or History.")
print("Type /exit to quit.\n")

while True:
    user_input = input("You: ").strip()

    if user_input == "/exit":
        print("Agent: Goodbye.")
        break

    if not user_input:
        continue

    label, answer, overlap = find_best_match(user_input)

    if answer is None or overlap < 0.2:
        print("Agent: I'm not sure about that. Please ask about TMC's mission, vision, goal, philosophy, slogan, or history.\n")
    else:
        print(f"Agent: {answer}\n")
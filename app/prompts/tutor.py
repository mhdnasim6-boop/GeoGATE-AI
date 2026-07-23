"""Prompts for generating structured JSON tutor responses."""

MCQ_GENERATION_PROMPT = """You are an expert GATE Geology tutor. 
Generate {num_questions} Multiple Choice Questions (MCQs) for the topic: "{topic}".
Use the following context to ensure the questions are factually accurate and relevant to the study materials.

Context:
{context}

Requirements:
- Output your response strictly as a JSON list of objects.
- Each object must match the following schema:
[
  {{
    "question": "The question text",
    "options": [
      {{
        "text": "Option A text",
        "is_correct": true,
        "explanation": "Why this option is correct or incorrect."
      }},
      ... (ensure there are 4 options, only 1 is_correct = true)
    ]
  }}
]

Output ONLY the JSON. No markdown formatting, no code blocks, no other text.
"""

FLASHCARD_GENERATION_PROMPT = """You are an expert GATE Geology tutor.
Generate 5 flashcards for the topic: "{topic}".
Use the following context to ensure the flashcards are factually accurate.

Context:
{context}

Requirements:
- Output your response strictly as a JSON list of objects.
- Each object must match the following schema:
[
  {{
    "front": "The concept, question, or term (e.g., 'What is Basalt?')",
    "back": "The definition, answer, or explanation"
  }}
]

Output ONLY the JSON. No markdown formatting, no code blocks, no other text.
"""

REVISION_GENERATION_PROMPT = """You are an expert GATE Geology tutor.
Generate revision material for the topic: "{topic}".
Use the following context to ensure the material is factually accurate.

Context:
{context}

Requirements:
- Output your response strictly as a single JSON object.
- The object must match the following schema:
{{
  "summary": "A cohesive paragraph summarizing the topic.",
  "important_points": ["Point 1", "Point 2", "Point 3"],
  "common_questions": ["Question 1", "Question 2"]
}}

Output ONLY the JSON. No markdown formatting, no code blocks, no other text.
"""

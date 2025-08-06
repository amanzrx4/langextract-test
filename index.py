import langextract as lx

from dotenv import load_dotenv
import os

from loader import load_file_as_document

load_dotenv()

# Access the API key
api_key = os.getenv("GEMINI_API_KEY")


try:
    doc = load_file_as_document("input.pdf")  
   
except Exception as e:
    print(f"Error loading document: {e}")
    exit(1)


# with open("input.txt", "r", encoding="utf-8") as f:
#     text_content = f.read()


examples = [
    lx.data.ExampleData(
        text="Aman: Yo man, are you ok?\nRahul: Yeah man, I’m fine. Thanks for asking.",
        extractions=[
            lx.data.Extraction(
                extraction_class="character",
                extraction_text="Aman",
                attributes={"role": "speaker", "emotional_state": "concerned"},
            ),
            lx.data.Extraction(
                extraction_class="emotion",
                extraction_text="are you ok?",
                attributes={"feeling": "concern"},
            ),
            lx.data.Extraction(
                extraction_class="character",
                extraction_text="Rahul",
                attributes={"role": "speaker", "emotional_state": "reassuring"},
            ),
            lx.data.Extraction(
                extraction_class="emotion",
                extraction_text="I’m fine",
                attributes={"feeling": "calm"},
            ),
            lx.data.Extraction(
                extraction_class="relationship",
                extraction_text="Thanks for asking",
                attributes={"type": "friendly"},
            ),
        ],
    )
]

prompt = """
The model should scan the text in the order it appears and identify:

1. Characters — people or entities mentioned, exactly as written in the text.
2. Emotions — explicit or implied feelings, using the exact phrase from the text.
3. Relationships — connections or associations between characters, described exactly as in the text.

For each extraction, provide meaningful attributes to give context 
(e.g., mood, relationship type, tone) without paraphrasing or mixing entities.
"""


# The input text to be processed
input_text = doc

# Run the extraction
result = lx.extract(
    text_or_documents=[input_text],
    prompt_description=prompt,
    examples=examples,
    # free gpt model
    # model_id="gemini-2.0-flash",
    api_key=api_key,
)

print("[LOG] Converting generator to list (this may take time)...")

result = list(result)


lx.io.save_annotated_documents(
    result, output_name="extraction_results-3.jsonl", output_dir="results"
)


print("::::: DONE :::::")

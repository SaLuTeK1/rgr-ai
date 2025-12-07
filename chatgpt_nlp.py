from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def ask_chatgpt(prompt: str) -> str:
    response = client.chat.completions.create(
        model="gpt-5.1",
        messages=[
            {"role": "developer", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    prompts = [
        "Переклади англійською: 'Штучний інтелект змінює світ освіти.'",
        "Класифікуй цей текст як 'позитивний', 'негативний' або 'нейтральний': 'Мені дуже подобається цей курс!'",
        "Коротко (до 3 речень) підсумуй: що таке Narrow AI?",
        "Хто є автором роману 'To the Lighthouse' і в якому році він був опублікований?",
        "Згенеруй 5 назв фільмів у жанрі наукова фантастика про штучний інтелект."
    ]

    for i, p in enumerate(prompts, start=1):
        answer = ask_chatgpt(p)
        print(f"\n=== Запит {i} ===")
        print("Промпт:", p)
        print("Відповідь:", answer)

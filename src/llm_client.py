from openai import OpenAI

def make_openai_client(api_key: str):
    # ✅ Pas de proxies ici
    return OpenAI(api_key=api_key)

def chat_complete(client: OpenAI, model: str, prompt: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Tu es un assistant RAG. Réponds uniquement à partir des sources fournies."},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )
    return resp.choices[0].message.content

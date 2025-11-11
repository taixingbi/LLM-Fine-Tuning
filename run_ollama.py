from ollama import Client

client = Client(host='http://localhost:11434')
models = ["llama3.1:8b", "phi3:3.8b", "mistral:7b"]
question = "Explain KV Cache in LLM like I'm 12."

for m in models:
    print(f"\n### {m}\n")
    res = client.chat(
        model=m,
        messages=[
            {'role': 'user', 'content': question}
        ]
    )
    print(res['message']['content'])

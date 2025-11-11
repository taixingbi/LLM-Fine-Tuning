from sglang import Runtime, function

rt = Runtime(model="meta-llama/Meta-Llama-3-8B-Instruct")

@function
def my_agent(s):
    s += "Explain KV Cache in LLM"
    return s.gen()

print(my_agent(rt))

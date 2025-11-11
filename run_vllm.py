# run_vllm_safe.py
import multiprocessing as mp
from vllm import LLM, SamplingParams

def main():
    params = SamplingParams(max_tokens=30)

    llm = LLM(
        model="microsoft/Phi-3-mini-4k-instruct",
        enforce_eager=True,          # CPU on Apple Silicon
        dtype="float32",
        tensor_parallel_size=1,
        disable_sliding_window=True, # keep prefix caching, avoid clash
        max_num_seqs=1,              # simpler scheduling on CPU
    )

    out = llm.generate("Explain what is vLLM?", params)
    print(out[0].outputs[0].text)

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)  # important on macOS
    main()

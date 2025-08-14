import pandas as pd
import json

# Sample data
data = [
    {
        "model_input": "What is the capital of France?",
        "output": [
            "The capital of France is Paris.",
            "France's capital city is Paris.",
            "Paris is the capital of France."
        ],
        "generator": "meta-llama/Llama-2-7b-hf"
    },
    {
        "model_input": "Explain the theory of relativity in one sentence.",
        "output": [
            "Einstein's theory of relativity describes how space, time, and motion are interconnected, with special relativity addressing constant speeds and general relativity explaining gravity as the curvature of spacetime.",
            "The theory of relativity, developed by Einstein, unifies space and time, showing that the laws of physics remain consistent across different observers and that gravity arises from spacetime curvature."
        ],
        "generator": "meta-llama/Llama-2-7b-hf"
    }
]

# Option 1: Store 'output' as a Python list
df = pd.DataFrame(data)

# Option 2: Store 'output' as a JSON-encoded string
df_json = pd.DataFrame([
    {**item, "output": json.dumps(item["output"])} for item in data
])

# Save to Parquet
df.to_parquet("/home/mshahidul/perplexity_paper/results/input.parquet", engine="pyarrow", index=False)
# Or for JSON-encoded output:
# df_json.to_parquet("input.parquet", engine="pyarrow", index=False)
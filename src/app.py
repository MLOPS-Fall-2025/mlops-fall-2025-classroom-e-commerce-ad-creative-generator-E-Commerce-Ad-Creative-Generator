from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline
from prometheus_fastapi_instrumentator import Instrumentator
import time

app = FastAPI(title="Ad Generator")

# 1. Add Prometheus Monitoring
Instrumentator().instrument(app).expose(app)

# 2. Load Model (Using distilgpt2 for speed on CPU)
print("Loading model...")
generator = pipeline('text-generation', model='distilgpt2')

# 3. Define Input Schema
class ProductInput(BaseModel):
    name: str
    description: str

# 4. Define API Endpoint
@app.post("/generate")
def generate(input: ProductInput):
    start_time = time.time()
    
    # Create a prompt
    prompt = f"Product: {input.name}. Description: {input.description}. Marketing Ad:"
    
    try:
        # Generate text
        res = generator(prompt, max_length=60, num_return_sequences=1)
        generated_text = res[0]['generated_text']
        
        # Calculate latency
        latency = time.time() - start_time
        
        return {
            "input": input.name,
            "ad_creative": generated_text,
            "latency_seconds": latency,
            "model_version": "distilgpt2-v1"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok"}
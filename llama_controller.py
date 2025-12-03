"""
Llama Controller for Patient Simulation and Evaluation
Handles Llama model loading and inference using Hugging Face API
"""

import os
import sys
try:
    from huggingface_hub import InferenceClient
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("⚠️  huggingface_hub not installed. Install with: pip install huggingface_hub")

class LlamaController:
    def __init__(self, model_path=None, n_ctx=4096, n_gpu_layers=0, verbose=False):
        """
        Initialize Llama model using Hugging Face Inference API
        
        Args:
            model_path: Model ID for Hugging Face (default: meta-llama/Meta-Llama-3-8B)
                        Note: The original 'model_path' argument is kept for compatibility 
                        but treated as the model ID if provided.
            n_ctx: Context window size (kept for compatibility, handled by API)
            n_gpu_layers: Ignored for API
            verbose: Print initialization details
        """
        if not HF_AVAILABLE:
            raise ImportError("huggingface_hub is required. Install it first.")
        
        # Use provided model path as ID or default to Llama 3 8B
        self.model_id = model_path if model_path else "meta-llama/Meta-Llama-3-8B"
        
        api_key = os.environ.get("HF_TOKEN")
        if not api_key:
            print("[WARN] HF_TOKEN environment variable not found. Please set it to your Hugging Face API key.")
            # We don't raise error here to allow instantiation, but generation will fail
        
        print(f"Initializing Hugging Face Inference Client with model: {self.model_id}")
        print(f"Provider: featherless-ai")
        
        self.client = InferenceClient(
            provider="featherless-ai",
            api_key=api_key,
        )
        
        print("[OK] Inference Client initialized\n")
    
    def generate(self, prompt, max_tokens=512, temperature=0.7, stop=None, top_p=0.9):
        """
        Generate response from Llama via API
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0-1.0)
            stop: Stop sequences (list of strings)
            top_p: Nucleus sampling parameter
        
        Returns:
            Generated text
        """
        if stop is None:
            stop = ["</s>", "Human:", "Doctor:", "<|eot_id|>"]
        
        try:
            # The API might not support all parameters exactly the same way as llama.cpp
            # but we map what we can.
            response = self.client.text_generation(
                prompt,
                model=self.model_id,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,  # Updated from stop_sequences
                do_sample=True,
                return_full_text=False 
            )
            return response.strip()
            
        except Exception as e:
            print(f"❌ API Generation Error: {e}")
            return f"Error generating response: {e}"
    
    def generate_json(self, prompt, max_tokens=800, temperature=0.3):
        """
        Generate JSON response (lower temperature for structured output)
        """
        return self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=["</s>", "<|eot_id|>", "\n\n\n"]
        )

# Test the controller
if __name__ == "__main__":
    
    print("="*60)
    print("Testing Llama Controller (Hugging Face API)")
    print("="*60 + "\n")
    
    # Check for API key
    if "HF_TOKEN" not in os.environ:
        print("[WARN] HF_TOKEN not set. Testing will likely fail.")
        print("Set it with: $env:HF_TOKEN='your_key' (PowerShell) or set HF_TOKEN=your_key (CMD)")
    
    # Initialize
    # We can pass a specific model ID if we want, or use default
    llama = LlamaController("meta-llama/Meta-Llama-3-8B")
    
    # Test prompt
    test_prompt = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful medical communication assistant.

<|eot_id|><|start_header_id|>user<|end_header_id|>

Explain what empathy means in doctor-patient communication in 2 sentences.

<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
    
    print("Test Prompt:")
    print("-" * 60)
    print(test_prompt)
    print("-" * 60)
    
    print("\nGenerating response...\n")
    response = llama.generate(test_prompt, max_tokens=100, temperature=0.7)
    
    print("Response:")
    print("-" * 60)
    print(response)
    print("-" * 60)
    
    print("\n✅ Llama Controller Test Complete")

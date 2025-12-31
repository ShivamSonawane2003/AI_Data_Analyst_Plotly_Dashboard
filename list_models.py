#!/usr/bin/env python3
"""
Simple script to list all available Ollama models
Run: python list_models.py
"""

from llm_insights import get_available_models
import json

def main():
    print("Fetching available Ollama models...\n")
    models, error = get_available_models()
    
    if error:
        print(f"ERROR: {error}")
        return
    
    if not models:
        print("WARNING: No models found in Ollama.")
        print("To install a model, run: ollama pull <model_name>")
        print("Example: ollama pull gemma2:1b")
        return
    
    print(f"Found {len(models)} model(s):\n")
    print("-" * 80)
    
    for i, model in enumerate(models, 1):
        print(f"\n{i}. Model Name: {model['name']}")
        if model.get('size'):
            # Convert bytes to human readable format
            size = model['size']
            if size:
                if size < 1024:
                    size_str = f"{size} B"
                elif size < 1024 * 1024:
                    size_str = f"{size / 1024:.2f} KB"
                elif size < 1024 * 1024 * 1024:
                    size_str = f"{size / (1024 * 1024):.2f} MB"
                else:
                    size_str = f"{size / (1024 * 1024 * 1024):.2f} GB"
                print(f"   Size: {size_str}")
        if model.get('modified_at'):
            print(f"   Modified: {model['modified_at']}")
        if model.get('digest'):
            print(f"   Digest: {model['digest'][:16]}...")
    
    print("\n" + "-" * 80)
    print(f"\nTotal: {len(models)} model(s) available")
    print("\nTo use a specific model, you can set it in llm_insights.py")
    print("or the application will auto-detect and use an available model.")

if __name__ == "__main__":
    main()


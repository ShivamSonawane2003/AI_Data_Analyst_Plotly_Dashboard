
from ollama import Client
import httpx
import os

def normalize_host(host):
    """Normalize host URL to ensure it's in the correct format"""
    if not host:
        return 'http://localhost:11434'
    
    host = host.strip()
    
    # If it's just an IP address or hostname without protocol
    if not host.startswith(('http://', 'https://')):
        # Handle common cases
        if host in ['0.0.0.0', 'localhost', '127.0.0.1']:
            host = 'http://localhost:11434'
        elif ':' not in host:
            # No port specified, add default
            host = f'http://{host}:11434'
        else:
            # Has port but no protocol
            host = f'http://{host}'
    
    return host

def get_ollama_client(timeout=120.0):
    """Get configured Ollama client"""
    try:
        host_env = os.getenv('OLLAMA_HOST', 'http://localhost:11434')
        host = normalize_host(host_env)
        return Client(host=host, timeout=timeout)
    except Exception:
        return None

def get_available_models():
    """Get list of all available models in Ollama"""
    host = normalize_host(os.getenv('OLLAMA_HOST', 'http://localhost:11434'))
    try:
        client = Client(host=host, timeout=30.0)
        models_response = client.list()
        models = []
        for model in models_response.models:
            if model.model:
                model_info = {
                    'name': model.model,
                    'size': model.size,
                    'modified_at': model.modified_at.isoformat() if model.modified_at else None,
                    'digest': model.digest
                }
                models.append(model_info)
        return models, None
    except httpx.ConnectError as e:
        error_msg = str(e)
        if "0.0.0.0" in error_msg or "0.0.0.0" in host:
            return None, f"Invalid Ollama host configuration. Please unset OLLAMA_HOST or set it to 'http://localhost:11434'. Current host: {host}"
        return None, f"Cannot connect to Ollama at {host}. Error: {error_msg}. Please ensure Ollama is running."
    except ConnectionError as e:
        error_msg = str(e)
        if "0.0.0.0" in error_msg or "0.0.0.0" in host:
            return None, f"Invalid Ollama host configuration. Please set OLLAMA_HOST to 'http://localhost:11434'. Current host: {host}"
        return None, f"Connection error: {error_msg}"
    except Exception as e:
        return None, f"Error: {str(e)}"

def generate_insights(summary, model_name=None):
    try:
        # Try to create a client with explicit configuration
        # Check if OLLAMA_HOST is set, otherwise use default
        host_env = os.getenv('OLLAMA_HOST', 'http://localhost:11434')
        host = normalize_host(host_env)
        
        # Create client with timeout
        client = Client(host=host, timeout=3000.0)
        
        prompt = f'''
        You are a senior data analyst.
        Generate insights, anomalies and recommendations.

        Dataset Summary:
        {summary}
        '''
        
        # Use provided model or try to find one
        if not model_name:
            model_name = "gemma3:1b"
        
        try:
            response = client.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}]
            )
        except Exception as model_error:
            # If model doesn't exist, try to find an available model
            try:
                models_response = client.list()
                available_models = [model.model for model in models_response.models if model.model]
                
                if not available_models:
                    return f"⚠️ No models found in Ollama. Please pull a model first (e.g., 'ollama pull gemma2:1b'). Original error: {str(model_error)}"
                
                # Try common model names
                possible_models = ["gemma2:1b", "gemma2", "llama3.2:1b", "llama3.2", "mistral", "phi3"]
                model_name = None
                
                for model in possible_models:
                    if any(model in m or m.startswith(model.split(':')[0]) for m in available_models):
                        model_name = model
                        break
                
                if not model_name:
                    # Use first available model
                    model_name = available_models[0]
                
                # Retry with the found model
                response = client.chat(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}]
                )
            except Exception as list_error:
                error_msg = str(list_error)
                if "0.0.0.0" in error_msg or "0.0.0.0" in host:
                    return f"⚠️ Invalid Ollama host configuration. The host '0.0.0.0' is not valid. Please set OLLAMA_HOST to 'http://localhost:11434' or ensure Ollama is running. Error: {error_msg}"
                return f"⚠️ Cannot connect to Ollama at {host}. Error: {error_msg}. Please ensure Ollama is running and accessible at {host}."
        # Access response content
        return response.message.content
        
    except httpx.ConnectError as e:
        error_msg = str(e)
        if "0.0.0.0" in error_msg or "0.0.0.0" in host:
            return f"⚠️ Invalid Ollama host configuration detected. Please unset OLLAMA_HOST or set it to 'http://localhost:11434'. Current host: {host}. Error: {error_msg}"
        return f"⚠️ Cannot connect to Ollama at {host}. Please check that Ollama is running. You can start it from the command line or ensure the service is running. Error: {error_msg}"
    except ConnectionError as e:
        error_msg = str(e)
        if "0.0.0.0" in error_msg or "0.0.0.0" in host:
            return f"⚠️ Invalid Ollama host configuration. Please set OLLAMA_HOST to 'http://localhost:11434' or unset it to use defaults. Current host: {host}"
        return f"⚠️ Connection error: {error_msg}. Please ensure Ollama is running and accessible at {host}."
    except Exception as e:
        return f"⚠️ Error generating insights: {str(e)}. You can still view the data summary and charts below."

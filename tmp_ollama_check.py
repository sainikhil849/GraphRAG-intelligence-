import os
import requests
from dotenv import load_dotenv
load_dotenv()
base_url = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
print('OLLAMA_BASE_URL', base_url)
print('OLLAMA_LLM_MODEL', os.getenv('OLLAMA_LLM_MODEL'))
print('OLLAMA_EMBED_MODEL', os.getenv('OLLAMA_EMBED_MODEL'))
try:
    r = requests.get(base_url + '/api/tags', timeout=10)
    print('status', r.status_code)
    print(r.text)
except Exception as exc:
    print('ERR', repr(exc))

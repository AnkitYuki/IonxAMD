#!/usr/bin/env python3
import requests

def query_model(prompt, base_url, model_name, api_key=None):

    url = f"{base_url}/v1/chat/completions"

    headers = {"Content-Type": "application/json"}

    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0
    }

    response = requests.post(url, json=payload, headers=headers, timeout=180)

    data = response.json()

    if "choices" not in data:
        print("Model server returned error:")
        print(data)
        raise RuntimeError("Invalid response")

    return data["choices"][0]["message"]["content"]

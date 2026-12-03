#!/bin/bash 

curl -s http://localhost:4000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "small",
    "messages": [{"role": "user", "content": "ROMEO"}],
    "max_tokens": 300,
    "temperature": 0.7
  }' | jq -r '.choices[0].message.content'

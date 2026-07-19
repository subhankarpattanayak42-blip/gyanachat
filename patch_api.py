import re

with open('api.py', 'r') as f:
    content = f.read()

# Add CORS import + route
new_top = '''"""Lightweight Flask API for GyanaChat inference."""

import os
import sys
import json
import torch
from functools import lru_cache

from flask import Flask, request, jsonify, send_from_directory

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gyanachat.model import GyanaGPT
from gyanachat.bpe_tokenizer import BPETokenizer
from gyanachat.config import GyanaConfig

app = Flask(__name__, static_folder='ui')


@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response


@app.route("/")
def index():
    return send_from_directory('ui', 'index.html')

'''

# Replace everything up to the first CKPT_PATH line
content = re.sub(r'.*?CKPT_PATH = os\.environ', new_top + 'CKPT_PATH = os.environ', content, count=1, flags=re.DOTALL)

with open('api.py', 'w') as f:
    f.write(content)

print('api.py patched successfully')

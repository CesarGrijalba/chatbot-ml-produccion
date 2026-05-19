---
title: Chatbot ML Produccion
emoji: 🤖
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
---

# Chatbot con dos modelos de Machine Learning

Este proyecto implementa un chatbot con dos modelos de Machine Learning.

## Modelos usados

1. `Qwen/Qwen2.5-0.5B-Instruct`
   - Modelo generativo encargado de responder al usuario.

2. `pysentimiento/robertuito-emotion-analysis`
   - Modelo encargado de detectar la emoción del mensaje del usuario.

## Funcionamiento

El usuario escribe un mensaje.  
El sistema analiza la emoción del mensaje usando el segundo modelo.  
Luego el modelo generativo responde teniendo en cuenta esa emoción.

## Emociones que puede detectar

- Alegría
- Tristeza
- Enojo o ira
- Miedo
- Sorpresa
- Rechazo o disgusto
- Neutral u otra emoción

## Tecnologías

- Python
- Gradio
- Transformers
- PyTorch
- Hugging Face Spaces
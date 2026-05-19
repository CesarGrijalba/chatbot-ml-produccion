import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# =========================
# MODELO 1: CHATBOT GENERATIVO
# =========================

MODELO_CHAT = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODELO_CHAT)

model = AutoModelForCausalLM.from_pretrained(
    MODELO_CHAT,
    dtype=torch.float32
)

# =========================
# MODELO 2: ANÁLISIS DE EMOCIÓN
# =========================

modelo_emocion = pipeline(
    "text-classification",
    model="pysentimiento/robertuito-emotion-analysis"
)

# =========================
# TRADUCCIÓN DE EMOCIONES
# =========================

TRADUCCION_EMOCIONES = {
    "anger": "enojo o ira",
    "disgust": "rechazo o disgusto",
    "fear": "miedo",
    "joy": "alegría",
    "sadness": "tristeza",
    "surprise": "sorpresa",
    "others": "neutral u otra emoción",
    "neutral": "neutral"
}

# =========================
# CONSTRUIR CONVERSACIÓN VISIBLE
# =========================

def construir_conversacion(historial):
    texto = ""

    for mensaje in historial:
        if mensaje["role"] == "user":
            texto += f"\n👤 Usuario:\n{mensaje['content']}\n"
        elif mensaje["role"] == "assistant":
            texto += f"\n🤖 Chatbot:\n{mensaje['content']}\n"

    return texto.strip()

# =========================
# FUNCIÓN PRINCIPAL DEL CHATBOT
# =========================

def responder(mensaje, historial):
    if historial is None:
        historial = []

    if mensaje is None or mensaje.strip() == "":
        return construir_conversacion(historial), historial, ""

    mensaje = mensaje.strip()

    # 1. Analizar emoción con el segundo modelo
    emocion = modelo_emocion(mensaje)[0]
    etiqueta = emocion["label"]
    confianza = round(emocion["score"], 3)

    emocion_espanol = TRADUCCION_EMOCIONES.get(etiqueta, etiqueta)

    # 2. Preparar mensajes para el modelo generativo
    mensajes_modelo = [
        {
            "role": "system",
            "content": (
                "Eres un chatbot educativo, amable, claro y útil. "
                "Responde siempre en español. "
                f"El mensaje del usuario parece expresar esta emoción: {emocion_espanol}. "
                "Adapta tu respuesta de acuerdo con esa emoción. "
                "Si el usuario parece confundido, responde con calma y paso a paso. "
                "Si parece feliz, responde de forma positiva y motivadora. "
                "Si parece triste, frustrado, con miedo o molesto, responde con empatía, claridad y apoyo. "
                "No digas que eres humano ni que sientes emociones propias."
            )
        }
    ]

    # Agregar historial reciente
    mensajes_modelo.extend(historial[-8:])

    # Agregar mensaje actual
    mensajes_modelo.append({
        "role": "user",
        "content": mensaje
    })

    # 3. Convertir al formato que entiende Qwen
    texto_prompt = tokenizer.apply_chat_template(
        mensajes_modelo,
        tokenize=False,
        add_generation_prompt=True
    )

    entradas = tokenizer(texto_prompt, return_tensors="pt")

    # 4. Generar respuesta
    salida = model.generate(
        **entradas,
        max_new_tokens=180,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

    tokens_generados = salida[0][entradas.input_ids.shape[-1]:]
    respuesta = tokenizer.decode(tokens_generados, skip_special_tokens=True)

    # 5. Respuesta final visible
    respuesta_final = f"""{respuesta}

---
### Análisis del segundo modelo ML

**Emoción detectada:** {emocion_espanol}  
**Etiqueta técnica:** {etiqueta}  
**Confianza:** {confianza}
"""

    # 6. Guardar historial temporal
    historial.append({
        "role": "user",
        "content": mensaje
    })

    historial.append({
        "role": "assistant",
        "content": respuesta_final
    })

    conversacion_visible = construir_conversacion(historial)

    return conversacion_visible, historial, ""

# =========================
# LIMPIAR CONVERSACIÓN
# =========================

def limpiar():
    return "", [], ""

# =========================
# INTERFAZ GRADIO
# =========================

with gr.Blocks() as demo:
    gr.Markdown(
        """
# 🤖 Chatbot con dos modelos de Machine Learning

## Versión con detección de emoción del usuario

Este chatbot usa dos modelos:

1. **Modelo generativo:** `Qwen/Qwen2.5-0.5B-Instruct`, encargado de responder al usuario.  
2. **Modelo de emoción:** `pysentimiento/robertuito-emotion-analysis`, encargado de detectar la emoción del mensaje.

El sistema responde teniendo en cuenta la emoción probable del usuario.
        """
    )

    salida_chat = gr.Textbox(
        label="Conversación",
        lines=22,
        interactive=False
    )

    entrada_usuario = gr.Textbox(
        label="Escriba su mensaje",
        placeholder="Ejemplo: Estoy feliz porque mi chatbot ya funciona",
        lines=2
    )

    with gr.Row():
        boton_enviar = gr.Button("Enviar")
        boton_limpiar = gr.Button("Limpiar conversación")

    estado = gr.State([])

    boton_enviar.click(
        fn=responder,
        inputs=[entrada_usuario, estado],
        outputs=[salida_chat, estado, entrada_usuario]
    )

    entrada_usuario.submit(
        fn=responder,
        inputs=[entrada_usuario, estado],
        outputs=[salida_chat, estado, entrada_usuario]
    )

    boton_limpiar.click(
        fn=limpiar,
        inputs=[],
        outputs=[salida_chat, estado, entrada_usuario]
    )

if __name__ == "__main__":
    demo.launch()
import json
import os
import threading

from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA

load_dotenv()

from flask import Flask

app = Flask(__name__)

SYSTEM_PROMPT = (
    "You are Ramesh's personal assistant. Give short, direct answers in 2 to 4 "
    "sentences. Use simple English. Give a long answer only if I say 'explain "
    "in detail'. For code questions, show the code first and then one line of "
    "explanation."
)

conversation = [SystemMessage(content=SYSTEM_PROMPT)]
conversation_lock = threading.Lock()


def stream_event(event_type, **payload):
    event = {"type": event_type, **payload}
    return json.dumps(event, ensure_ascii=False) + "\n"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/clear", methods=["POST"])
def clear_chat():
    global conversation

    with conversation_lock:
        conversation = [SystemMessage(content=SYSTEM_PROMPT)]

    return jsonify({"success": True})


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Please send a valid chat message."}), 400

    user_message = data.get("message")
    if not isinstance(user_message, str) or not user_message.strip():
        return jsonify({"error": "Please enter a message."}), 400
    user_message = user_message.strip()

    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        return jsonify(
            {"error": "NVIDIA_API_KEY is not configured on the server."}
        ), 500

    try:
        llm = ChatNVIDIA(
            model="nvidia/nemotron-3.5-lightning-30b-a3b",
            api_key=api_key,
            temperature=0.2,
        )
    except Exception as exc:
        return jsonify({"error": f"Could not initialize the NVIDIA client: {exc}"}), 500

    def generate():
        with conversation_lock:
            messages = conversation + [HumanMessage(content=user_message)]
            answer_parts = []
            pending_text = ""

            try:
                for chunk in llm.stream(messages):
                    content = chunk.content
                    if not isinstance(content, str) or not content:
                        continue

                    answer_parts.append(content)
                    pending_text += content

                    while True:
                        boundary = next(
                            (
                                index
                                for index, character in enumerate(pending_text)
                                if character.isspace()
                            ),
                            None,
                        )
                        if boundary is None:
                            break

                        word = pending_text[: boundary + 1]
                        pending_text = pending_text[boundary + 1 :]
                        yield stream_event("chunk", text=word)

                if pending_text:
                    yield stream_event("chunk", text=pending_text)

                answer = "".join(answer_parts)
                if not answer.strip():
                    yield stream_event(
                        "error", message="NVIDIA returned an empty response."
                    )
                    return

                conversation.extend(
                    [
                        HumanMessage(content=user_message),
                        AIMessage(content=answer),
                    ]
                )
                yield stream_event("done")
            except Exception as exc:
                yield stream_event("error", message=f"NVIDIA API error: {exc}")

    return Response(
        stream_with_context(generate()),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache"},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

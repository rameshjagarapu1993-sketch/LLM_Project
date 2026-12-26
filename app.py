import json
import logging
import os
import threading
import time
import uuid

from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA

load_dotenv()

from flask import Flask

app = Flask(__name__)
app.logger.setLevel(logging.INFO)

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


def log_chat_metrics(
    request_id,
    started_at,
    status,
    queue_ms=None,
    provider_ttft_ms=None,
    provider_total_ms=None,
    input_tokens=0,
    output_tokens=0,
):
    app.logger.info(
        "chat_metrics %s",
        json.dumps(
            {
                "request_id": request_id,
                "status": status,
                "queue_ms": queue_ms,
                "provider_ttft_ms": provider_ttft_ms,
                "provider_total_ms": provider_total_ms,
                "total_ms": round((time.perf_counter() - started_at) * 1000, 1),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }
        ),
    )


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
    request_started = time.perf_counter()
    request_id = str(uuid.uuid4())

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        log_chat_metrics(request_id, request_started, "invalid_request")
        return jsonify({"error": "Please send a valid chat message."}), 400

    user_message = data.get("message")
    if not isinstance(user_message, str) or not user_message.strip():
        log_chat_metrics(request_id, request_started, "invalid_request")
        return jsonify({"error": "Please enter a message."}), 400
    user_message = user_message.strip()

    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        log_chat_metrics(request_id, request_started, "missing_api_key")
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
        log_chat_metrics(request_id, request_started, "client_initialization_error")
        return jsonify({"error": f"Could not initialize the NVIDIA client: {exc}"}), 500

    def generate():
        queue_started = time.perf_counter()
        queue_ms = None
        provider_started = None
        provider_ttft_ms = None
        input_tokens = None
        output_tokens = None
        status = "incomplete"

        with conversation_lock:
            queue_ms = (time.perf_counter() - queue_started) * 1000
            messages = conversation + [HumanMessage(content=user_message)]
            answer_parts = []
            pending_text = ""

            try:
                provider_started = time.perf_counter()
                for chunk in llm.stream(messages):
                    usage = chunk.usage_metadata
                    if usage:
                        input_tokens = usage.get("input_tokens")
                        output_tokens = usage.get("output_tokens")

                    content = chunk.content
                    if not isinstance(content, str) or not content:
                        continue

                    if provider_ttft_ms is None:
                        provider_ttft_ms = (
                            time.perf_counter() - provider_started
                        ) * 1000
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
                    status = "empty_response"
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
                status = "success"
                yield stream_event("done")
            except Exception as exc:
                status = "provider_error"
                yield stream_event("error", message=f"NVIDIA API error: {exc}")
            finally:
                provider_total_ms = (
                    (time.perf_counter() - provider_started) * 1000
                    if provider_started is not None
                    else None
                )
                log_chat_metrics(
                    request_id,
                    request_started,
                    status,
                    queue_ms=round(queue_ms, 1) if queue_ms is not None else None,
                    provider_ttft_ms=(
                        round(provider_ttft_ms, 1)
                        if provider_ttft_ms is not None
                        else None
                    ),
                    provider_total_ms=(
                        round(provider_total_ms, 1)
                        if provider_total_ms is not None
                        else None
                    ),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )

    return Response(
        stream_with_context(generate()),
        mimetype="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Request-ID": request_id,
        },
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

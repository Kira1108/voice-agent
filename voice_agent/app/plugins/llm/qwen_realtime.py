"""Qwen realtime speech model (speech in, speech out) as one pipeline component.

    WebRTC input ──AudioFrame 16 kHz──▶ QwenRealtimeComponent ──AudioFrame 24 kHz──▶ WebRTC output
                                             ⇅ websocket (DashScope Realtime API)

The model does everything between the mic and the speaker: VAD, recognition, the reply and its voice. The
component only translates. Our audio goes up as input_audio_buffer.append; the server's events come back as
the frames and events the rest of the system already knows:

    input_audio_buffer.speech_started   UserStartedSpeakingFrame; interrupts the reply being played
    input_audio_buffer.speech_stopped   UserStoppedSpeakingFrame; latency marks (VAD, then LLM = model)
    response.audio.delta                AudioFrame, the first one is_first
    response.done                       an empty is_end AudioFrame
    transcripts (the user's, the reply)  ConversationContext, so the page shows the conversation

Tools: the model may answer a turn with function calls instead of (or after a few words of) speech. Such a
response ends without closing the reply: the component runs the tools, sends their results back with a
response.create, and the next response carries on the same reply (same utterance id, no second is_first),
so for the rest of the system it is one reply with a pause in it. Speaking again cancels running tools.

The server stops generating by itself when the user speaks again (turn_detection.interrupt_response); it
generates much faster than real time though, so what has to be cut is usually the playback here: the
component broadcasts an InterruptFrame and drops whatever still arrives for the cancelled response.

Limits of the API, not of this component:
  - the conversation history lives on the server, and an interrupted reply cannot be truncated: the model
    remembers what it generated, not what the user heard. The ConversationContext here is for display only.
  - a reply comes as audio plus a separate transcript, not aligned by sentence: the transport cannot tell
    which sentences were heard, so an interrupted reply shows its whole text, marked as interrupted.
"""
import asyncio
import base64
import inspect
import json
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from app.config import get_config
from app.context import ConversationContext
from app.frame import (
    AudioFrame,
    BotStoppedSpeakingFrame,
    InterruptFrame,
    StopFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from app.metrics.latency import mark
from app.pipeline.component import PipelineComponent

from .stfr import get_current_time
from .web_tools import web_fetch, web_search

INPUT_RATE = 16000   # what the API takes by default, and what the transports deliver
OUTPUT_RATE = 24000  # what it returns by default
SEND_BYTES = INPUT_RATE * 2 // 10  # audio goes up in 100 ms pieces, not one message per 20 ms WebRTC frame
UNHEARD = "（没听清）"
MAX_TOOL_OUTPUT = 4000  # characters of a tool result sent back to the model

DEFAULT_TOOLS = (get_current_time, web_search, web_fetch)
PERSONA = "你是一个友好的语音助手，用简短、口语化的句子回答，和用户说同一种语言。"
TOOL_HINT = (
    "需要查时间、天气、新闻、价格这类你不确定或会变的信息时，调用工具，不要编。"
    "调用工具之前，先用一句很短的话告诉用户你去查一下（比如“我查一下”），再调用。"
)


def tool_schema(func: Callable) -> dict:
    """The realtime API's function definition for a plain (sync or async) Python function: the name, the
    docstring's first paragraph, and its parameters with the descriptions of its "Args:" section."""
    doc = inspect.getdoc(func) or ""
    description = doc.split("\n\n")[0].replace("\n", " ").strip()
    args_doc = dict(re.findall(r"^\s+(\w+):\s*(.+)$", doc.split("Args:", 1)[1], re.M)) if "Args:" in doc else {}
    types = {str: "string", int: "integer", float: "number", bool: "boolean"}
    properties, required = {}, []
    for name, param in inspect.signature(func).parameters.items():
        prop = {"type": types.get(param.annotation, "string")}
        if name in args_doc:
            prop["description"] = args_doc[name]
        properties[name] = prop
        if param.default is inspect.Parameter.empty:
            required.append(name)
    parameters = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    return {"type": "function", "function": {"name": func.__name__, "description": description, "parameters": parameters}}


@dataclass
class _Response:
    id: str
    utterance_id: int | None
    origin_ts: float | None
    first_pending: bool = True  # no audio of the reply pushed yet (carried over to a continuation)


@dataclass
class _ToolRound:
    """Tool calls of a reply being run; the reply carries on in the response that follows their results."""
    reply: _Response
    call_ids: list[str]
    job: asyncio.Task | None = field(default=None, repr=False)


class QwenRealtimeComponent(PipelineComponent):
    """AudioFrame in, AudioFrame out: the whole voice agent in one realtime model.

    `connect` replaces opening the websocket (a fake in tests); it returns an object with `send(str)`,
    `close()` and async iteration over the server's messages.
    """

    control_frames = (StopFrame, BotStoppedSpeakingFrame)

    def __init__(self,
            voice: str = "longanqian",
            instructions: str | None = None,
            silence_duration_ms: int = 500,
            threshold: float = 0.5,
            *,
            tools: Sequence[Callable] = DEFAULT_TOOLS,
            filler: bool = True,
            url: str | None = None,
            api_key: str | None = None,
            connect: Callable[[], Awaitable] | None = None,
            context: ConversationContext | None = None,
            controller=None,
            downstream=None,
        ):
        self.context = context or ConversationContext()  # before super().__init__, which may bind
        super().__init__(controller, downstream)
        config = get_config()
        self.url = url or config.qwen_realtime_url
        self.api_key = api_key or config.dashscope_api_key
        self.session_config = {
            "modalities": ["text", "audio"],
            "voice": voice,
            "input_audio_transcription": {"model": "qwen3-asr-flash-realtime"},
            "turn_detection": {"type": "server_vad", "threshold": threshold, "silence_duration_ms": silence_duration_ms},
        }
        self.tools = {t.__name__: t for t in tools}
        if self.tools:
            self.session_config["tools"] = [tool_schema(t) for t in tools]
            instructions = (instructions or PERSONA) + ("\n" + TOOL_HINT if filler else "")
        if instructions:
            self.session_config["instructions"] = instructions
        self._connect = connect or self._open
        self._ws = None
        self._reader: asyncio.Task | None = None
        self._buffer = bytearray()
        self._sent_ms = 0.0           # audio sent so far: the clock of the server's audio_start/end_ms
        self._utterances = 0
        self._items: dict[str, int] = {}          # the user's conversation item -> its utterance id
        self._origin: dict[int, float] = {}       # utterance id -> when its speech ended (wall clock)
        self._last_uid: int | None = None         # the latest utterance that ended: the next reply answers it
        self._response: _Response | None = None   # the response being generated
        self._reply_uids: dict[str, int | None] = {}  # response id -> utterance id, for its transcript
        self._cancelled: set[str] = set()         # responses cut off here: their late events are dropped
        self._speaking: int | None = None         # utterance id of a reply pushed and not played to the end
        self._in_context: set[int] = set()        # turns whose user text is in the context
        self._pending_reply: dict[int, str] = {}  # reply text that came before the user's transcript
        self._reply_text: dict[int, str] = {}     # the reply so far, across the responses of a tool round
        self._tools: _ToolRound | None = None     # tools being run for the current reply
        self._continuing: _Response | None = None  # results sent: the next response carries on this reply

    def bind(self, controller):
        super().bind(controller)
        self.context.bind(controller)

    # ---- the connection

    async def _open(self):
        import websockets

        if not self.api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is not set")
        # proxy=None: the realtime endpoint is reached directly, whatever HTTP(S)_PROXY says
        return await websockets.connect(
            self.url, additional_headers={"Authorization": f"Bearer {self.api_key}"}, proxy=None, max_size=None,
        )

    async def _send(self, event: dict):
        await self._ws.send(json.dumps(event))

    async def _ensure_connected(self):
        if self._ws is not None:
            return
        self.logger.info(f"connecting to {self.url.split('?')[0]}")
        self._ws = await self._connect()
        self._buffer.clear()
        self._sent_ms = 0.0  # a new server session counts audio from zero
        await self._send({"type": "session.update", "session": self.session_config})
        self._reader = asyncio.create_task(self._read(self._ws))

    async def _read(self, ws):
        try:
            async for message in ws:
                try:
                    self._on_event(json.loads(message))
                except Exception:
                    self.logger.exception("failed to handle a server event")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.logger.error(f"realtime connection lost: {e}")
        if self._ws is ws:
            # the next audio opens a new server session: the model starts over without the conversation
            self._ws = None
            round_, self._tools = self._tools, None
            if round_ is not None:
                round_.job.cancel()
            # a reply waiting on tools or on its continuation is over too: close it for the transport
            self._response = self._response or self._continuing or (round_.reply if round_ else None)
            self._continuing = None
            self._end_response()

    async def _close(self):
        if self._reader is not None:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
        if self._ws is not None:
            ws, self._ws = self._ws, None
            try:
                await ws.close()
            except Exception:
                pass

    # ---- audio up

    async def handle(self, frame):
        if not isinstance(frame, AudioFrame) or not frame.audio_data:
            return
        if frame.sample_rate and frame.sample_rate != INPUT_RATE:
            self.logger.warning(f"input audio at {frame.sample_rate} Hz, expected {INPUT_RATE}: dropped")
            return
        await self._ensure_connected()
        self._buffer += frame.audio_data
        while len(self._buffer) >= SEND_BYTES:
            piece, self._buffer = bytes(self._buffer[:SEND_BYTES]), self._buffer[SEND_BYTES:]
            await self._send({"type": "input_audio_buffer.append", "audio": base64.b64encode(piece).decode()})
            self._sent_ms += len(piece) / 2 / INPUT_RATE * 1000

    # ---- events down

    async def on_control(self, frame):
        if isinstance(frame, BotStoppedSpeakingFrame):
            if frame.utterance_id == self._speaking:
                self._speaking = None
        else:
            await super().on_control(frame)

    def _notify(self, frame):
        if self.controller is not None:
            self.controller.receive(frame)

    def _on_event(self, e: dict):
        handler = {
            "input_audio_buffer.speech_started": self._on_speech_started,
            "input_audio_buffer.speech_stopped": self._on_speech_stopped,
            "conversation.item.input_audio_transcription.completed": self._on_user_transcript,
            "conversation.item.input_audio_transcription.failed": self._on_user_transcript,
            "response.created": self._on_response_created,
            "response.audio.delta": self._on_audio,
            "response.audio_transcript.done": self._on_reply_transcript,
            "response.done": self._on_response_done,
            "error": self._on_error,
        }.get(e.get("type"))
        if handler is not None:
            handler(e)

    def _on_speech_started(self, e: dict):
        self._utterances += 1
        uid = self._items[e.get("item_id", "")] = self._utterances
        self.logger.info(f"[#{uid}] speech started")
        self._notify(UserStartedSpeakingFrame(utterance_id=uid))
        # the server cancels the response it is generating; what was already sent is still playing here
        if self._response is not None:
            self._cancelled.add(self._response.id)
            self._response = None
        self._cancel_tools()
        if self._speaking is not None:
            cut, self._speaking = self._speaking, None
            self.logger.info(f"[#{uid}] user spoke over the reply to #{cut}: interrupting it")
            self._notify(InterruptFrame(utterance_id=cut))

    def _on_speech_stopped(self, e: dict):
        uid = self._items.get(e.get("item_id", ""))
        now = time.time()
        # audio_end_ms is on the clock of the audio sent: how long ago that was, in real time
        lag = max(0.0, self._sent_ms - e.get("audio_end_ms", self._sent_ms)) / 1000
        self._origin[uid] = now - lag
        mark(self.controller, uid, "speech_end", ts=now - lag)
        mark(self.controller, uid, "vad_end", ts=now)
        self._last_uid = uid
        self.logger.info(f"[#{uid}] speech ended")
        self._notify(UserStoppedSpeakingFrame(utterance_id=uid))

    def _on_response_created(self, e: dict):
        rid = e["response"]["id"]
        if self._continuing is not None:
            # the answer after the tool results: same reply, same utterance, its first audio may be pushed
            go_on, self._continuing = self._continuing, None
            self._response = _Response(rid, go_on.utterance_id, go_on.origin_ts, go_on.first_pending)
        else:
            uid = self._last_uid
            self._response = _Response(rid, uid, self._origin.get(uid))
        self._reply_uids[rid] = self._response.utterance_id

    def _on_audio(self, e: dict):
        r = self._response
        if r is None or e.get("response_id") != r.id:
            return  # a cancelled response, still arriving
        if r.first_pending:
            mark(self.controller, r.utterance_id, "llm_first")
            self._speaking = r.utterance_id
        self.push(AudioFrame(
            audio_data=base64.b64decode(e["delta"]),
            sample_rate=OUTPUT_RATE,
            utterance_id=r.utterance_id,
            origin_ts=r.origin_ts,
            is_first=r.first_pending,
        ))
        r.first_pending = False

    def _on_response_done(self, e: dict):
        response = e.get("response", {})
        rid, status = response.get("id"), response.get("status")
        if status not in ("completed", "cancelled"):
            self.logger.warning(f"response {rid} {status}: {response.get('status_details')}")
        if self._response is None or self._response.id != rid:
            return
        calls = [o for o in response.get("output", []) if o.get("type") == "function_call"]
        if calls and status == "completed":
            reply, self._response = self._response, None
            self._run_tools(reply, calls)
            return
        self._end_response()

    def _end_response(self):
        """The reply is over: the end frame closes it for the transport (nothing pushed after an interrupt)."""
        r, self._response = self._response, None
        if r is None or r.id in self._cancelled:
            return
        self.push(AudioFrame(
            audio_data=b"", sample_rate=OUTPUT_RATE, utterance_id=r.utterance_id, origin_ts=r.origin_ts,
            is_first=r.first_pending, is_end=True,
        ))

    # ---- tools

    def _run_tools(self, reply: _Response, calls: list[dict]):
        round_ = _ToolRound(reply, [c["call_id"] for c in calls])
        round_.job = asyncio.get_running_loop().create_task(self._tool_round(round_, calls))
        self._tools = round_

    async def _call(self, name: str, arguments: str) -> str:
        func = self.tools.get(name)
        if func is None:
            return f"没有这个工具：{name}"
        try:
            result = func(**json.loads(arguments or "{}"))
            if inspect.isawaitable(result):
                result = await result
        except Exception as e:
            return f"工具出错：{e}"
        return str(result)[:MAX_TOOL_OUTPUT]

    async def _tool_round(self, round_: _ToolRound, calls: list[dict]):
        tag = f"[#{round_.reply.utterance_id}]"
        started = time.perf_counter()
        for c in calls:
            self.logger.info(f"{tag} tool call {c.get('name')}({c.get('arguments')})")
        outputs = await asyncio.gather(*(self._call(c.get("name", ""), c.get("arguments", "")) for c in calls))
        if self._tools is not round_:
            return  # the user spoke meanwhile
        self.logger.info(f"{tag} {len(calls)} tool(s) done in {time.perf_counter() - started:.2f}s")
        self._tools = None
        self._continuing = round_.reply
        try:
            for call_id, output in zip(round_.call_ids, outputs):
                await self._send({"type": "conversation.item.create",
                                  "item": {"type": "function_call_output", "call_id": call_id, "output": output}})
            await self._send({"type": "response.create"})
        except Exception as e:
            self.logger.error(f"{tag} could not send the tool results: {e}")
            self._continuing = None
            self._response = round_.reply
            self._end_response()

    def _cancel_tools(self):
        """The user spoke: drop the tool round and the continuation; the calls are answered as cancelled,
        so the server's history has a result for each of them."""
        self._continuing = None
        round_, self._tools = self._tools, None
        if round_ is None:
            return
        round_.job.cancel()
        self.logger.info(f"[#{round_.reply.utterance_id}] tools cancelled: the user spoke")

        async def answer_cancelled():
            try:
                for call_id in round_.call_ids:
                    await self._send({"type": "conversation.item.create", "item": {
                        "type": "function_call_output", "call_id": call_id, "output": "用户打断了，没有执行"}})
            except Exception:
                pass

        if self._ws is not None:
            asyncio.get_running_loop().create_task(answer_cancelled())

    async def cleanup(self):
        if self._tools is not None:
            self._tools.job.cancel()
            self._tools = None
        await self._close()

    def _on_error(self, e: dict):
        error = e.get("error", {})
        self.logger.error(f"realtime error {error.get('code') or error.get('type')}: {error.get('message', e)}")

    # ---- the conversation, for display

    def _on_user_transcript(self, e: dict):
        uid = self._items.get(e.get("item_id", ""))
        if uid is None or uid in self._in_context:
            return
        text = (e.get("transcript") or "").strip() or UNHEARD
        self.logger.info(f"[#{uid}] user: {text!r}")
        self.context.add_user(uid, text)
        self._in_context.add(uid)
        if uid in self._pending_reply:
            self.context.set_generated(uid, self._pending_reply.pop(uid))

    def _on_reply_transcript(self, e: dict):
        uid = self._reply_uids.pop(e.get("response_id", ""), None)
        text = (e.get("transcript") or "").strip()
        if uid is None or not text:
            return
        cut = " (cancelled)" if e.get("response_id") in self._cancelled else ""
        self.logger.info(f"[#{uid}] reply{cut}: {text!r}")
        # a reply with a tool round comes in two responses: "我查一下。" then the answer
        text = self._reply_text[uid] = self._reply_text.get(uid, "") + text
        if uid in self._in_context:
            self.context.set_generated(uid, text)
        else:
            self._pending_reply[uid] = text  # the user's transcript is still on its way

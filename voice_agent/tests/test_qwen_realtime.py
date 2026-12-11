"""Qwen realtime: our audio goes up, the server's events come back as the frames the pipeline knows."""
import asyncio
import base64
import json

from app.frame import (
    AudioFrame,
    BotStoppedSpeakingFrame,
    InterruptFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from app.plugins.llm.qwen_realtime import SEND_BYTES, QwenRealtimeComponent


class FakeServer:
    """Stands in for the websocket: records what is sent, plays back the events it is given."""

    def __init__(self):
        self.sent = []
        self.events = asyncio.Queue()

    async def send(self, message):
        self.sent.append(json.loads(message))

    async def close(self):
        self.events.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        event = await self.events.get()
        if event is None:
            raise StopAsyncIteration
        return json.dumps(event)

    def emit(self, type, **fields):
        self.events.put_nowait({"type": type, **fields})


class Sink:
    def __init__(self):
        self.frames = []

    def put(self, frame):
        self.frames.append(frame)


def audio(ms: int) -> AudioFrame:
    return AudioFrame(audio_data=b"\x01\x00" * (16 * ms), sample_rate=16000)


async def settle():
    """Let the reader handle what the server sent, and the controller broadcast what came of it."""
    await asyncio.sleep(0.02)


async def connected(controller=None, **kwargs):
    server = FakeServer()

    async def connect():
        return server

    comp = QwenRealtimeComponent(connect=connect, api_key="k", **kwargs)
    comp.downstream = Sink()
    if controller is not None:
        comp.bind(controller)
    await comp.handle(audio(20))   # opens the connection
    return comp, server


def pcm(n: int) -> str:
    return base64.b64encode(b"\x02\x00" * n).decode()


def turn(server, item="u1", rid="r1", reply="你好呀。"):
    server.emit("input_audio_buffer.speech_started", audio_start_ms=0, item_id=item)
    server.emit("input_audio_buffer.speech_stopped", audio_end_ms=100, item_id=item)
    server.emit("response.created", response={"id": rid})
    server.emit("response.audio.delta", response_id=rid, delta=pcm(240))
    server.emit("response.audio.delta", response_id=rid, delta=pcm(240))
    server.emit("response.audio_transcript.done", response_id=rid, transcript=reply)


async def test_the_session_is_set_up_and_audio_goes_up_in_100ms_pieces():
    comp, server = await connected(voice="longanqian", instructions="你是小助手")
    for _ in range(9):
        await comp.handle(audio(20))
    update, *appends = server.sent
    assert update["type"] == "session.update"
    assert update["session"]["voice"] == "longanqian" and update["session"]["instructions"].startswith("你是小助手")
    assert update["session"]["turn_detection"]["type"] == "server_vad"
    assert [a["type"] for a in appends] == ["input_audio_buffer.append", "input_audio_buffer.append"]
    assert all(len(base64.b64decode(a["audio"])) == SEND_BYTES for a in appends)   # 200 ms sent, nothing lost
    await comp.cleanup()


async def test_a_turn_comes_back_as_events_audio_frames_and_the_conversation(controller, broadcasts):
    comp, server = await connected(controller)
    turn(server)
    server.emit("conversation.item.input_audio_transcription.completed", item_id="u1", transcript="嘿，你好。")
    server.emit("response.done", response={"id": "r1", "status": "completed"})
    await settle()
    events = [type(f) for f in broadcasts if isinstance(f, (UserStartedSpeakingFrame, UserStoppedSpeakingFrame))]
    assert events == [UserStartedSpeakingFrame, UserStoppedSpeakingFrame]
    frames = comp.downstream.frames
    assert [(f.is_first, f.is_end, len(f.audio_data)) for f in frames] == [(True, False, 480), (False, False, 480), (False, True, 0)]
    assert {f.utterance_id for f in frames} == {1} and {f.sample_rate for f in frames} == {24000}
    assert frames[0].origin_ts is not None
    said = comp.context.snapshot()[-1]
    assert said["user"] == "嘿，你好。" and said["generated"] == "你好呀。"
    await comp.cleanup()


async def test_the_reply_text_may_come_before_the_users_transcript(controller):
    comp, server = await connected(controller)
    turn(server, reply="能听到。")
    server.emit("conversation.item.input_audio_transcription.completed", item_id="u1", transcript="能听到吗？")
    await settle()
    said = comp.context.snapshot()[-1]
    assert said["user"] == "能听到吗？" and said["generated"] == "能听到。"
    await comp.cleanup()


async def test_speaking_over_the_reply_interrupts_it_and_its_late_audio_is_dropped(controller, broadcasts):
    comp, server = await connected(controller)
    turn(server)
    await settle()
    server.emit("input_audio_buffer.speech_started", audio_start_ms=200, item_id="u2")
    server.emit("response.audio.delta", response_id="r1", delta=pcm(240))   # already on its way
    server.emit("response.done", response={"id": "r1", "status": "cancelled"})
    await settle()
    assert [f.utterance_id for f in broadcasts if isinstance(f, InterruptFrame)] == [1]
    assert len(comp.downstream.frames) == 2 and not any(f.is_end for f in comp.downstream.frames)
    await comp.cleanup()


async def test_a_reply_played_to_the_end_is_not_interrupted_by_the_next_turn(controller, broadcasts):
    comp, server = await connected(controller)
    turn(server)
    server.emit("response.done", response={"id": "r1", "status": "completed"})
    await settle()
    controller.receive(BotStoppedSpeakingFrame(utterance_id=1))
    await asyncio.sleep(0.01)
    server.emit("input_audio_buffer.speech_started", audio_start_ms=900, item_id="u2")
    await settle()
    assert not any(isinstance(f, InterruptFrame) for f in broadcasts)
    await comp.cleanup()


async def test_a_lost_connection_ends_the_reply_and_the_next_audio_reconnects():
    comp, server = await connected()
    server.emit("input_audio_buffer.speech_started", audio_start_ms=0, item_id="u1")
    server.emit("input_audio_buffer.speech_stopped", audio_end_ms=100, item_id="u1")
    server.emit("response.created", response={"id": "r1"})
    server.emit("response.audio.delta", response_id="r1", delta=pcm(240))
    await server.close()
    await settle()
    assert comp.downstream.frames[-1].is_end                            # the transport is not left waiting
    sent_before = len(server.sent)
    await comp.handle(audio(20))
    assert server.sent[sent_before]["type"] == "session.update"         # a new server session
    await comp.cleanup()


# ---- tools

from app.plugins.llm.qwen_realtime import tool_schema
from app.plugins.llm.web_tools import web_search


def test_tool_schema_comes_from_the_signature_and_docstring():
    schema = tool_schema(web_search)["function"]
    assert schema["name"] == "web_search" and schema["description"].startswith("Search the web")
    params = schema["parameters"]
    assert params["required"] == ["query"]
    assert params["properties"]["count"] == {"type": "integer", "description": "how many results, 1 to 10."}


async def test_the_session_offers_the_tools_and_asks_for_a_word_before_calling_them():
    gate = asyncio.Event()

    async def lookup(city: str) -> str:
        """Weather of a city."""
        await gate.wait()
        return f"{city}：晴"

    comp, server = await connected(tools=[lookup])
    session = server.sent[0]["session"]
    assert [t["function"]["name"] for t in session["tools"]] == ["lookup"]
    assert "先用一句很短的话" in session["instructions"]
    await comp.cleanup()


def tool_turn(server, rid="r1", say=None):
    server.emit("input_audio_buffer.speech_started", audio_start_ms=0, item_id="u1")
    server.emit("input_audio_buffer.speech_stopped", audio_end_ms=100, item_id="u1")
    server.emit("response.created", response={"id": rid})
    output = []
    if say:
        server.emit("response.audio.delta", response_id=rid, delta=pcm(240))
        server.emit("response.audio_transcript.done", response_id=rid, transcript=say)
        output.append({"type": "message"})
    output.append({"type": "function_call", "name": "lookup", "call_id": "c1", "arguments": '{"city": "北京"}'})
    server.emit("response.done", response={"id": rid, "status": "completed", "output": output})


async def test_a_tool_round_is_one_reply_with_a_pause_in_it(controller):
    async def lookup(city: str) -> str:
        """Weather of a city."""
        return f"{city}：晴"

    comp, server = await connected(controller, tools=[lookup])
    tool_turn(server, say="我查一下。")
    await settle()
    assert [(f.is_first, f.is_end) for f in comp.downstream.frames] == [(True, False)]   # not ended by the call
    result, create = server.sent[-2:]
    assert result["item"] == {"type": "function_call_output", "call_id": "c1", "output": "北京：晴"}
    assert create == {"type": "response.create"}

    server.emit("response.created", response={"id": "r2"})
    server.emit("response.audio.delta", response_id="r2", delta=pcm(240))
    server.emit("response.audio_transcript.done", response_id="r2", transcript="北京今天晴。")
    server.emit("conversation.item.input_audio_transcription.completed", item_id="u1", transcript="北京天气？")
    server.emit("response.done", response={"id": "r2", "status": "completed", "output": [{"type": "message"}]})
    await settle()
    frames = comp.downstream.frames
    assert [(f.is_first, f.is_end) for f in frames] == [(True, False), (False, False), (False, True)]
    assert {f.utterance_id for f in frames} == {1}
    assert comp.context.snapshot()[-1]["generated"] == "我查一下。北京今天晴。"
    await comp.cleanup()


async def test_without_a_word_first_the_answer_after_the_tools_starts_the_reply(controller):
    async def lookup(city: str) -> str:
        """Weather of a city."""
        return "晴"

    comp, server = await connected(controller, tools=[lookup])
    tool_turn(server)
    await settle()
    assert comp.downstream.frames == []
    server.emit("response.created", response={"id": "r2"})
    server.emit("response.audio.delta", response_id="r2", delta=pcm(240))
    await settle()
    assert comp.downstream.frames[0].is_first and comp.downstream.frames[0].utterance_id == 1
    await comp.cleanup()


async def test_speaking_during_the_tools_cancels_them_and_the_reply(controller, broadcasts):
    gate, ran = asyncio.Event(), []

    async def lookup(city: str) -> str:
        """Weather of a city."""
        await gate.wait()
        ran.append(city)
        return "晴"

    comp, server = await connected(controller, tools=[lookup])
    tool_turn(server, say="我查一下。")
    await settle()
    server.emit("input_audio_buffer.speech_started", audio_start_ms=900, item_id="u2")
    await settle()
    gate.set()
    await settle()
    assert ran == []                                                      # cancelled before it finished
    assert [f.utterance_id for f in broadcasts if isinstance(f, InterruptFrame)] == [1]   # the filler is cut
    sent = [e for e in server.sent if e["type"] != "input_audio_buffer.append"]
    assert sent[-1]["item"]["output"] == "用户打断了，没有执行"                 # answered, but no response.create
    assert not any(e["type"] == "response.create" for e in sent)
    await comp.cleanup()

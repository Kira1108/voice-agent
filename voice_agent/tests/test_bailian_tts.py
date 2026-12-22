"""BailianTTS: one duplex WebSocket, one task per sentence; a sentence given up midway drops the connection."""
import asyncio
import json

import numpy as np

from app.frame import TextFrame
from app.plugins.tts.bailian_tts import BailianTTS
from app.plugins.tts.component import VolTTSComponent


class FakeServer:
    """A connection: answers run-task with task-started, then a finished text with its audio."""

    def __init__(self, audio_chunks=2, fail=None, closed=False):
        self.sent, self.inbox, self.closed = [], asyncio.Queue(), closed
        self.audio_chunks, self.fail = audio_chunks, fail

    async def send(self, message):
        if self.closed:
            raise ConnectionError("closed")
        msg = json.loads(message)
        self.sent.append(msg)
        action, task = msg["header"]["action"], msg["header"]["task_id"]
        if action == "run-task":
            self.inbox.put_nowait(json.dumps({"header": {"event": "task-started", "task_id": task}}))
        elif action == "finish-task":
            for _ in range(self.audio_chunks):
                self.inbox.put_nowait(b"\x01\x00" * 2400)          # 0.1 s at 24 kHz
            event = {"event": "task-failed", "error_message": self.fail} if self.fail else {"event": "task-finished"}
            self.inbox.put_nowait(json.dumps({"header": {**event, "task_id": task}}))

    async def recv(self):
        if self.closed:
            raise ConnectionError("closed")
        return await self.inbox.get()

    async def close(self):
        self.closed = True


class Servers:
    """Hands out connections in order; the last one is reused for any further connect."""

    def __init__(self, *servers):
        self.queue, self.opened = list(servers), []

    async def connect(self):
        server = self.queue.pop(0) if len(self.queue) > 1 else self.queue[0]
        self.opened.append(server)
        return server


def actions(server):
    return [m["header"]["action"] for m in server.sent]


async def collect(tts, text):
    return [chunk async for chunk in tts.synthesize_stream(text)]


async def test_one_task_per_sentence_on_one_reused_connection():
    server = FakeServer()
    servers = Servers(server)
    tts = BailianTTS(connect=servers.connect, api_key="k")
    chunks = await collect(tts, "你好。") + await collect(tts, "再见。")
    assert sum(len(c) for c in chunks) == 4 * 2400 and chunks[0].dtype == np.float32
    assert len(servers.opened) == 1                                     # connected once, in the background
    assert actions(server) == ["run-task", "continue-task", "finish-task"] * 2
    run = server.sent[0]["payload"]
    assert run["model"] == "qwen-audio-3.1-tts-flash" and run["parameters"]["voice"] == "longanhuan_v3.1"
    assert server.sent[1]["payload"]["input"]["text"] == "你好。"
    await tts.aclose()


async def test_a_closed_connection_is_reopened_and_the_sentence_tried_again():
    dead, alive = FakeServer(closed=True), FakeServer()
    tts = BailianTTS(connect=Servers(dead, alive).connect, api_key="k")
    chunks = await collect(tts, "你好。")
    assert sum(len(c) for c in chunks) == 2 * 2400 and actions(alive)[0] == "run-task"
    await tts.aclose()


async def test_a_sentence_given_up_midway_drops_the_connection_and_opens_a_new_one():
    first, second = FakeServer(audio_chunks=50), FakeServer()
    servers = Servers(first, second)
    tts = BailianTTS(connect=servers.connect, api_key="k")
    gen = tts.synthesize_stream("从前有座山，山里有座庙。")
    await gen.__anext__()
    await gen.aclose()                                                  # interrupted after the first chunk
    await asyncio.sleep(0.01)
    assert first.closed and len(servers.opened) == 2                    # the new one is already open
    chunks = await collect(tts, "换一个。")                              # none of the old sentence's audio
    assert sum(len(c) for c in chunks) == 2 * 2400 and actions(second) == ["run-task", "continue-task", "finish-task"]
    await tts.aclose()


async def test_a_failed_task_raises_and_the_next_sentence_uses_a_new_connection():
    broken, fine = FakeServer(fail="voice not found"), FakeServer()
    tts = BailianTTS(connect=Servers(broken, fine).connect, api_key="k")
    try:
        await collect(tts, "你好。")
        raise AssertionError("expected a failure")
    except RuntimeError as e:
        assert "voice not found" in str(e)
    assert sum(len(c) for c in await collect(tts, "你好。")) == 2 * 2400
    await tts.aclose()


class Sink:
    def __init__(self):
        self.frames = []

    def put(self, frame):
        self.frames.append(frame)


async def test_in_the_tts_component_each_sentence_is_marked_for_what_was_heard():
    tts = BailianTTS(connect=Servers(FakeServer()).connect, api_key="k")
    comp = VolTTSComponent(tts)
    comp.downstream = Sink()
    await comp.handle(TextFrame(text="你好。", utterance_id=1))
    audio = [f for f in comp.downstream.frames if f.audio_data]
    assert [f.text for f in audio] == ["你好。", None]                    # the sentence on its first chunk
    assert {f.sample_rate for f in audio} == {24000} and comp.downstream.frames[-1].is_end
    await tts.aclose()

"""VolTTS2Component: one bidirectional TTS session per reply, fed sentence by sentence."""
import asyncio

import numpy as np

from app.frame import TextStreamFrame
from app.plugins.tts.component import VolTTS2Component


class FakeSession:
    """Returns one audio chunk per sentence sent, once the reply is finished."""

    def __init__(self):
        self.sent, self.finished, self.cancelled = [], False, False
        self._done = asyncio.Event()

    async def send_text(self, text):
        self.sent.append(text)

    async def finish(self):
        self.finished = True
        self._done.set()

    async def cancel(self):
        self.cancelled = True
        self._done.set()

    async def __aiter__(self):
        await self._done.wait()
        for _ in self.sent:
            yield np.zeros(240, dtype=np.float32)


class FakeVolTTS2:
    sample_rate = 24000

    def __init__(self):
        self.sessions = []

    async def open_session(self):
        self.sessions.append(FakeSession())
        return self.sessions[-1]

    async def aclose(self):
        pass


class Sink:
    def __init__(self):
        self.frames = []

    def put(self, frame):
        self.frames.append(frame)


def text(t, uid, is_first=False, is_end=False):
    return TextStreamFrame(text=t, utterance_id=uid, is_first=is_first, is_end=is_end)


async def test_a_reply_of_several_sentences_is_one_session_ending_with_an_end_frame():
    tts = FakeVolTTS2()
    comp = VolTTS2Component(tts)
    comp.downstream = Sink()
    await comp.handle(text("从前有座山。", 1, is_first=True))
    await comp.handle(text("山里有座庙。", 1))            # the same reply: no new session
    await comp.handle(text("", 1, is_end=True))
    assert len(tts.sessions) == 1 and tts.sessions[0].sent == ["从前有座山。", "山里有座庙。"]
    frames = comp.downstream.frames
    assert [(f.is_first, f.is_end, len(f.audio_data)) for f in frames] == [(True, False, 480), (False, False, 480), (False, True, 0)]
    assert {f.utterance_id for f in frames} == {1}


async def test_a_new_reply_without_the_end_of_the_previous_one_starts_a_new_session():
    tts = FakeVolTTS2()
    comp = VolTTS2Component(tts)
    comp.downstream = Sink()
    await comp.handle(text("第一句。", 1, is_first=True))   # its end never comes (the LLM was cancelled)
    await comp.handle(text("新的回复。", 2))
    await asyncio.sleep(0)
    assert len(tts.sessions) == 2 and tts.sessions[0].cancelled
    await comp.handle(text("", 2, is_end=True))
    assert comp.downstream.frames[-1].is_end and comp.downstream.frames[-1].utterance_id == 2


# ---- the agents in front of it: NaiveAgentComponent (chatbot) and STFRComponent

from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.frame import InterruptFrame, TextFrame
from app.plugins.llm.naive_agent import NaiveAgentComponent
from app.plugins.llm.stfr import Responder, STFRComponent, Thinker


class Chain:
    """agent → VolTTS2Component → collected audio frames."""

    def __init__(self, agent):
        self.tts = FakeVolTTS2()
        self.voice = VolTTS2Component(self.tts)
        self.out = Sink()
        self.voice.downstream = self.out
        self.agent = agent
        agent.downstream = self           # the agent pushes here; handled by the TTS in order

    def put(self, frame):
        self.pending.append(frame)

    pending: list

    async def say(self, text, uid):
        self.pending = []
        await self.agent.handle(TextFrame(text=text, utterance_id=uid))
        for frame in self.pending:
            await self.voice.handle(frame)

    def replies(self):
        return [(f.utterance_id, f.is_first, f.is_end) for f in self.out.frames]


def streaming(*pieces):
    """A model streaming like a real one: pieces apart in time (stream_text merges what comes within 0.1 s)."""
    async def stream(messages, info: AgentInfo):
        for i, p in enumerate(pieces):
            if i:
                await asyncio.sleep(0.15)
            yield p
    return FunctionModel(stream_function=stream)


async def test_the_chatbot_reply_is_one_session_per_turn():
    chain = Chain(NaiveAgentComponent(model=streaming("你好呀。", "今天想聊点什么？")))
    await chain.say("你好", 1)
    await chain.say("随便聊聊", 2)
    assert [s.sent for s in chain.tts.sessions] == [["你好呀。", "今天想聊点什么？"]] * 2
    assert chain.replies() == [(1, True, False), (1, False, False), (1, False, True),
                               (2, True, False), (2, False, False), (2, False, True)]


async def test_a_barge_in_mid_reply_cancels_the_session_and_the_next_reply_starts_clean():
    chain = Chain(NaiveAgentComponent(model=streaming("从前有座山。", "山里有座庙。")))
    chain.pending = []
    await chain.agent.handle(TextFrame(text="讲故事", utterance_id=1))
    await chain.voice.handle(chain.pending[0])          # one sentence in, then the user cuts in
    chain.voice.interrupt(InterruptFrame(utterance_id=1))
    await asyncio.sleep(0)
    assert chain.tts.sessions[0].cancelled
    await chain.say("换一个", 2)
    assert chain.tts.sessions[1].sent == ["从前有座山。", "山里有座庙。"]
    assert chain.replies()[-1] == (2, False, True)


async def test_the_stfr_responder_works_in_front_of_it_too():
    async def responder(messages, info: AgentInfo):
        yield "好的，我们聊聊。"
        yield "你想从哪说起？"

    comp = STFRComponent(responder=Responder(model=FunctionModel(stream_function=responder)),
                         thinker=Thinker(model=streaming("x")))
    chain = Chain(comp)
    await chain.say("聊聊天", 1)
    assert chain.tts.sessions[0].sent == ["好的，我们聊聊。", "你想从哪说起？"]
    assert chain.replies()[-1] == (1, False, True)

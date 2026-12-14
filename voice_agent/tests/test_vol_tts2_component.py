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

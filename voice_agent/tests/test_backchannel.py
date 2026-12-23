"""The bot's backchannels: a "嗯" in the user's pause, that nothing else in the system takes for a reply."""
import asyncio

import numpy as np
import pytest
import soundfile as sf

from app.frame import (
    AudioFrame,
    BackchannelFrame,
    BotSpokeFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ConversationFrame,
    TextFrame,
    TurnHeldFrame,
)
from app.plugins.turn import BackchannelComponent, BargeInAggregator
from app.plugins.turn.backchannel import LOUDNESS, prepare
from app.transport.webrtc import WebRTCOutput

from .conftest import Downstream, settle, utterance


class FakeTTS:
    model_id, speaker, sample_rate = "fake/tts", "vivian", 24000

    def __init__(self):
        self.said = []

    async def synthesize_stream(self, text):
        self.said.append(text)
        if text.startswith("坏"):
            raise RuntimeError("cannot say that")
        silence, tone = np.zeros(4800, np.float32), 0.5 * np.sin(np.arange(7200) / 10, dtype=np.float32)
        yield np.concatenate([silence, tone])
        yield silence


async def ready(controller, tmp_path, **kwargs) -> BackchannelComponent:
    kwargs = {"words": {"嗯": 1, "嗯嗯": 1}, "chance": 1.0, "cooldown_secs": 0.0} | kwargs
    comp = BackchannelComponent(FakeTTS(), clips_dir=tmp_path, controller=controller, **kwargs)
    comp.downstream = Downstream()
    await comp.load_clips()
    return comp


def held(text="我昨天去了一趟天津。", p=0.05, secs=3.0) -> TurnHeldFrame:
    return TurnHeldFrame(utterance_id=1, text=text, probability=p, speech_secs=secs)


def said(broadcasts):
    return [f.text for f in broadcasts if isinstance(f, BackchannelFrame)]


# ---------------------------------------------------------------- the clips

async def test_clips_are_made_once_per_voice_and_then_read_from_disk(controller, tmp_path):
    first = await ready(controller, tmp_path)
    assert first.tts.said == ["嗯。", "嗯嗯。"] and set(first.clips) == {"嗯", "嗯嗯"}
    assert sorted(p.name for p in (tmp_path / "fake_tts_vivian").iterdir()) == ["嗯.wav", "嗯嗯.wav"]
    again = await ready(controller, tmp_path)
    assert again.tts.said == [] and again.clips == first.clips


async def test_a_word_that_cannot_be_made_is_left_out(controller, tmp_path):
    comp = await ready(controller, tmp_path, words={"坏": 1, "嗯": 1})
    assert set(comp.clips) == {"嗯"}


def test_a_clip_is_trimmed_and_softened():
    tone = 0.5 * np.sin(np.arange(7200) / 10, dtype=np.float32)
    pcm = np.frombuffer(prepare(np.concatenate([np.zeros(4800, np.float32), tone, np.zeros(4800, np.float32)]), 24000), np.int16)
    assert 0.29 < len(pcm) / 24000 < 0.36                                 # 0.3 s of the 0.7
    assert np.sqrt(((pcm / 32767) ** 2).mean()) == pytest.approx(LOUDNESS, rel=0.05)
    assert prepare(np.zeros(2400, np.float32), 24000) == b""


# ---------------------------------------------------------------- when

async def test_it_speaks_in_a_pause_and_does_not_repeat_itself(controller, broadcasts, tmp_path):
    comp = await ready(controller, tmp_path)
    for _ in range(4):
        await comp.on_control(held())
    await settle()
    words = said(broadcasts)
    assert len(words) == 4 and all(a != b for a, b in zip(words, words[1:]))


@pytest.mark.parametrize("turn, options", [
    (held(secs=0.6), {}),                                  # barely said anything
    (held(p=0.35), {}),                                    # may well be done: the reply is coming
    (held(), {"chance": 0.0}),
    (held(), {"words": {}}),                               # no clips (yet)
])
async def test_it_stays_quiet(controller, broadcasts, tmp_path, turn, options):
    comp = await ready(controller, tmp_path, **options)
    await comp.on_control(turn)
    await settle()
    assert said(broadcasts) == []


@pytest.mark.parametrize("turn", [held(text="我那个。", secs=1.8), held(text="狗不理也吃了，但是我觉得。", secs=8.0)])
async def test_stuck_for_words_it_only_hums(controller, broadcasts, tmp_path, turn):
    """Most held turns are the user stuck for words: "理解" there would be absurd."""
    comp = await ready(controller, tmp_path, words={"嗯": 1, "嗯嗯": 1, "理解": 100, "明白": 100})
    for _ in range(6):
        await comp.on_control(turn)
    await settle()
    assert set(said(broadcasts)) == {"嗯", "嗯嗯"}


async def test_not_again_right_away(controller, broadcasts, tmp_path):
    comp = await ready(controller, tmp_path, cooldown_secs=60.0)
    await comp.on_control(held())
    await comp.on_control(held())
    await settle()
    assert len(said(broadcasts)) == 1


# ---------------------------------------------------------------- with the aggregator

async def test_the_aggregator_announces_a_held_turn_only(controller, detector, broadcasts):
    agg = BargeInAggregator(controller=controller, turn_wait_secs=5)
    agg.downstream = Downstream()
    detector.done = False
    await agg.handle(utterance(1, "我昨天去了一趟天津，"))
    await settle()
    turns = [f for f in broadcasts if isinstance(f, TurnHeldFrame)]
    assert [(t.utterance_id, t.text, t.probability) for t in turns] == [(1, "我昨天去了一趟天津，", 0.1)]
    assert turns[0].speech_secs == pytest.approx(0.1)
    detector.done = True
    await agg.handle(utterance(2, "挺好玩的。"))
    await settle()
    assert len([f for f in broadcasts if isinstance(f, TurnHeldFrame)]) == 1
    assert agg.downstream.texts == ["我昨天去了一趟天津，挺好玩的。"]      # one turn for the LLM, as before
    await agg.cleanup()


async def test_frames_pass_through_untouched(controller, tmp_path):
    comp = await ready(controller, tmp_path)
    frame = TextFrame(text="你好", utterance_id=1)
    await comp.handle(frame)
    assert comp.downstream.frames == [frame]


# ---------------------------------------------------------------- in the transport

CLIP = BackchannelFrame(text="嗯", audio_data=b"\x10\x10" * 2400, sample_rate=24000)   # 0.1 s


def play(out, secs):
    return b"".join(out.track._next_chunk() for _ in range(int(secs / 0.02)))


async def test_it_is_heard_but_is_no_reply(controller, broadcasts):
    out = WebRTCOutput(controller)
    await out.on_control(CLIP)
    assert np.frombuffer(play(out, 0.2), np.int16).any()
    await settle()
    assert not [f for f in broadcasts if isinstance(
        f, (BotStartedSpeakingFrame, BotStoppedSpeakingFrame, BotSpokeFrame, ConversationFrame))]


async def test_a_reply_right_after_it_is_accounted_for_as_ever(controller, broadcasts):
    out = WebRTCOutput(controller)
    await out.on_control(CLIP)
    await out.handle(AudioFrame(audio_data=b"\x01\x00" * 4800, sample_rate=24000, utterance_id=1, is_first=True, text="你好。"))
    await out.handle(AudioFrame(audio_data=b"", sample_rate=24000, utterance_id=1, is_end=True))
    play(out, 0.5)
    await settle()
    events = [(type(f).__name__, f.utterance_id) for f in broadcasts]
    assert events == [("BotStartedSpeakingFrame", 1), ("BotSpokeFrame", 1), ("BotStoppedSpeakingFrame", 1)]
    assert broadcasts[1].sentences == [("你好。", 1.0)]


async def test_it_never_talks_over_the_bot(controller):
    out = WebRTCOutput(controller)
    await out.handle(AudioFrame(audio_data=b"\x01\x00" * 4800, sample_rate=24000, utterance_id=1, is_first=True, text="你好。"))
    queued = out.track.queued_secs
    await out.on_control(CLIP)
    assert out.track.queued_secs == queued


def test_the_audio_is_not_sent_to_the_page():
    assert "audio_data" not in CLIP.model_dump() and CLIP.model_dump()["text"] == "嗯"


async def test_the_switch_is_the_component_being_there():
    from app.routers.webrtc import bailian_chat_components
    for on in (True, False):
        parts = bailian_chat_components(backchannel=on)
        assert any(isinstance(c, BackchannelComponent) for c in parts) is on
        await parts[-1].cleanup()

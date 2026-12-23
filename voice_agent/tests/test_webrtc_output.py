"""An interrupted reply fades out, and nothing else in the system notices."""
import numpy as np

from app.frame import AudioFrame, BotSpokeFrame, BotStartedSpeakingFrame, BotStoppedSpeakingFrame, InterruptFrame
from app.transport.webrtc import FADE_SECS, WEBRTC_RATE, WebRTCOutput

from .conftest import settle


def reply(uid, secs=1.0):
    pcm = np.full(int(WEBRTC_RATE * secs), 10000, np.int16).tobytes()
    return AudioFrame(audio_data=pcm, sample_rate=WEBRTC_RATE, utterance_id=uid, is_first=True, is_end=True, text="你好。")


def play(out, secs):
    return np.frombuffer(b"".join(out.track._next_chunk() for _ in range(round(secs / 0.02))), np.int16)


async def test_an_interrupted_reply_fades_out(controller, broadcasts):
    out = WebRTCOutput(controller)
    await out.handle(reply(1))
    play(out, 0.2)
    await out.on_control(InterruptFrame(utterance_id=1))
    heard, n = play(out, 0.2), int(FADE_SECS * WEBRTC_RATE)
    assert heard[0] == 10000 and (np.diff(heard[:n].astype(int)) <= 0).all() and heard[n - 1] == 0
    assert not heard[n:].any()
    await settle()
    spoken = [f for f in broadcasts if isinstance(f, BotSpokeFrame)]
    assert len(spoken) == 1 and spoken[0].sentences == [("你好。", 0.2)]  # the fade does not count as heard
    assert not [f for f in broadcasts if isinstance(f, BotStoppedSpeakingFrame)]


async def test_a_reply_not_heard_yet_is_dropped_whole(controller):
    out = WebRTCOutput(controller)
    await out.handle(reply(1))
    await out.on_control(InterruptFrame(utterance_id=1))
    assert not play(out, 0.2).any()


async def test_the_next_reply_plays_in_full_after_the_fade(controller, broadcasts):
    out = WebRTCOutput(controller)
    await out.handle(reply(1))
    play(out, 0.2)
    await out.on_control(InterruptFrame(utterance_id=1))
    await out.handle(reply(2, 0.4))
    assert (play(out, 0.6) == 10000).sum() >= 0.4 * WEBRTC_RATE
    await settle()
    assert [f.utterance_id for f in broadcasts if isinstance(f, BotStartedSpeakingFrame)] == [1, 2]
    assert [f.utterance_id for f in broadcasts if isinstance(f, BotStoppedSpeakingFrame)] == [2]

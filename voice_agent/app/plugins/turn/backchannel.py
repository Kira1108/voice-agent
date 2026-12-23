"""The bot's own backchannels: a short "嗯" while the user pauses in the middle of a turn.

    aggregator ──TurnHeldFrame──▶ BackchannelComponent ──BackchannelFrame──▶ transport plays it at once
               (paused, not finished)   (now? which one?)

To switch it on, put the component in the pipeline (anywhere: it hands every frame on untouched); leave it out
to switch it off. The aggregator only announces that a turn is held, and neither LLM nor TTS is involved.

The clips are synthesized once with the bot's own voice and kept in output/backchannel/<model>_<voice>/, so a
"嗯" is ready the moment it is wanted, and changing the voice makes its own set. Until a clip is there it is
simply not used. A clip can be replaced by hand (any mono wav). A cloned voice trained again keeps its name:
delete its folder then.

Nothing of this goes into the conversation: it carries no information, and would split the user's turn in two.
"""
import asyncio
import os
import random
import re
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import soundfile as sf

from app.config import PROJECT_PATH
from app.frame import BackchannelFrame, StopFrame, TurnHeldFrame
from app.pipeline.component import PipelineComponent

from .rules import normalize

CLIPS_DIR = PROJECT_PATH.parent / "output" / "backchannel"
WORDS = {"嗯": 4, "嗯嗯": 4, "理解": 1, "明白": 1}  # word -> weight
HUMS = ("嗯", "嗯嗯")  # say no more than "go on"; the others claim to have understood something
# the user is stuck for words, which is what most held turns are: only a hum fits
SEARCHING = ("那个", "这个", "就是", "然后", "因为", "但是", "所以", "比如", "如果", "还有", "嗯", "呃", "额",
             "觉得", "想", "想问", "关于")
LOUDNESS = 0.11  # RMS; a reply measures 0.08 - 0.12 where it is played, this comes out at about 0.08


def prepare(audio: np.ndarray, sample_rate: int) -> bytes:
    """Int16 PCM of a clip, without the silence around it and at the same soft level as the others."""
    window = sample_rate // 100
    frames = audio[:len(audio) // window * window].reshape(-1, window)
    voiced = np.flatnonzero(np.sqrt((frames ** 2).mean(axis=1)) > 0.01)
    if not len(voiced):
        return b""
    audio = audio[max(0, voiced[0] - 2) * window:(voiced[-1] + 3) * window]
    gain = min(LOUDNESS / np.sqrt((audio ** 2).mean()), 0.9 / np.abs(audio).max())
    return (audio * gain * 32767).astype(np.int16).tobytes()


class BackchannelComponent(PipelineComponent):
    """tts: the one the replies are spoken with; only used to make clips that are not there yet."""

    control_frames = (StopFrame, TurnHeldFrame)

    def __init__(self,
            tts,
            words: dict[str, float] = WORDS,
            *,
            chance: float = 0.7,             # of saying something when everything else allows it
            min_speech_secs: float = 1.0,    # the user has said this much of the turn
            max_done_probability: float = 0.2,  # smart turn is this sure they go on (it calls 0.4 done)
            cooldown_secs: float = 4.0,      # between two backchannels
            min_content_secs: float = 3.0,   # said this much: enough to have understood something
            searching: Sequence[str] = SEARCHING,
            clips_dir: Path = CLIPS_DIR,
            controller=None,
            downstream=None,
        ):
        super().__init__(controller, downstream)
        self.tts = tts
        self.words = words
        self.chance = chance
        self.min_speech_secs = min_speech_secs
        self.max_done_probability = max_done_probability
        self.cooldown_secs = cooldown_secs
        self.min_content_secs = min_content_secs
        self.searching = tuple(searching)
        self.folder = clips_dir / re.sub(r"[^\w.-]", "_", f"{tts.model_id}_{tts.speaker}")
        self.clips: dict[str, tuple[bytes, int]] = {}  # word -> (int16 PCM, sample rate)
        self._last_word: str | None = None
        self._last_time = float("-inf")
        self._loading: asyncio.Task | None = None

    async def run(self):
        self._loading = asyncio.create_task(self.load_clips())
        await super().run()

    async def cleanup(self):
        if self._loading is not None:
            self._loading.cancel()

    async def handle(self, frame):
        self.push(frame)

    # ---- the clips

    async def load_clips(self):
        for word in self.words:
            path = self.folder / f"{word}.wav"
            try:
                if not path.exists():
                    await self._synthesize(word, path)
                audio, sample_rate = sf.read(path, dtype="float32")
                pcm = prepare(audio, sample_rate)
            except Exception as e:
                self.logger.warning(f"no backchannel clip for {word!r}: {e}")
                continue
            if pcm:
                self.clips[word] = (pcm, sample_rate)
        self.logger.info(f"backchannel clips ready: {'、'.join(self.clips) or 'none'} ({self.folder.name})")

    async def _synthesize(self, word: str, path: Path):
        audio = np.concatenate([chunk async for chunk in self.tts.synthesize_stream(f"{word}。")])
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{path.stem}.{os.getpid()}.{id(self)}.wav")
        sf.write(partial, audio, self.tts.sample_rate, subtype="PCM_16")
        partial.replace(path)  # another session never reads half a file

    # ---- when, and which

    async def on_control(self, frame):
        if isinstance(frame, TurnHeldFrame):
            reason = self._why_not(frame)
            if reason:
                self.logger.debug(f"[#{frame.utterance_id}] no backchannel: {reason}")
            else:
                self._say(frame)
        else:
            await super().on_control(frame)

    def _why_not(self, turn: TurnHeldFrame) -> str | None:
        if not self.clips:
            return "no clips yet"
        if turn.speech_secs < self.min_speech_secs:
            return f"only {turn.speech_secs:.1f}s of speech"
        if turn.probability > self.max_done_probability:
            return f"may be done (p={turn.probability:.2f})"
        if time.monotonic() - self._last_time < self.cooldown_secs:
            return "said one just now"
        if random.random() >= self.chance:
            return "chance"
        return None

    def _say(self, turn: TurnHeldFrame):
        words = list(self.clips)
        if turn.speech_secs < self.min_content_secs or normalize(turn.text).endswith(self.searching):
            words = [w for w in words if w in HUMS] or words
        words = [w for w in words if w != self._last_word] or words
        word = random.choices(words, [self.words[w] for w in words])[0]
        self._last_word, self._last_time = word, time.monotonic()
        pcm, sample_rate = self.clips[word]
        self.logger.info(f"[#{turn.utterance_id}] backchannel {word!r} after {turn.text!r}")
        if self.controller:
            self.controller.receive(BackchannelFrame(text=word, audio_data=pcm, sample_rate=sample_rate))

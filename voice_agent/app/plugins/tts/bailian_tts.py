"""Bailian (DashScope) speech synthesis over its duplex WebSocket: qwen-audio-3.1-tts-flash, cosyvoice-v3.

Same interface as VolTTS (`synthesize_stream(text)` -> float32 chunks, `sample_rate`, `aclose()`), so it plugs
into VolTTSComponent. One task per sentence: each sentence's audio stays apart, so the transport's
sentence-by-sentence record of what was heard works as with VolTTS.

    run-task -> task-started -> continue-task(text) + finish-task -> binary audio ... -> task-finished

Measured (Dec 2026): starting a task ~0.4 s, text to first audio ~0.9-1.4 s; Volcengine is ~0.3 s in all.

How the service behaves, and what is done about it:
  - one connection, reused: connecting takes ~1 s. An idle connection lasts (70 s at least); a closed one is
    reopened and the sentence tried again, as long as none of its audio has gone out.
  - no task is started ahead: a started task left idle for 23 s makes the server close the whole connection.
  - a sentence given up midway (interrupt): cancelling does not stop the server, the rest of its audio keeps
    coming for seconds, and audio frames do not say which task they belong to. So the connection is dropped,
    and a new one opened right away, ready for the next reply.
"""
import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable

import numpy as np
from loguru import logger as _logger

from app.config import get_config

logger = _logger.bind(component="BailianTTS")

WS_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/inference"


class BailianTTS:
    def __init__(
        self,
        model: str = "qwen-audio-3.1-tts-flash",
        voice: str = "longanhuan_v3.1",  # qwen-audio-3.1 takes *_v3.1 voices, cosyvoice-v3 *_v3 ones
        sample_rate: int = 24000,
        *,
        api_key: str | None = None,
        url: str = WS_URL,
        min_chunk_secs: float = 0.1,
        connect: Callable[[], Awaitable] | None = None,  # replaces opening the websocket (a fake in tests)
    ):
        self.model = model
        self.voice = voice
        self._sample_rate = sample_rate
        self.api_key = api_key or get_config().dashscope_api_key
        self.url = url
        self.min_chunk_secs = min_chunk_secs
        self._connect = connect or self._open
        self._ws = None
        self._opening: asyncio.Task | None = None  # a connection being opened in the background
        self._lock = asyncio.Lock()                # one sentence at a time on the connection
        self._closed = False
        try:
            self._opening = asyncio.get_running_loop().create_task(self._connect())  # ready for the first reply
        except RuntimeError:
            pass  # no running loop (e.g. built at import time): connect on first use

    @property
    def model_id(self) -> str:
        return f"bailian-{self.model}"

    @property
    def speaker(self) -> str:
        return self.voice

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    # ---- the connection

    async def _open(self):
        import websockets

        if not self.api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is not set")
        # proxy=None: reached directly, whatever HTTP(S)_PROXY says
        return await websockets.connect(
            self.url, additional_headers={"Authorization": f"Bearer {self.api_key}"}, proxy=None, max_size=None,
        )

    async def _connection(self):
        if self._ws is None:
            opening, self._opening = self._opening, None
            try:
                self._ws = await opening if opening is not None else await self._connect()
            except Exception:
                if opening is None:
                    raise
                self._ws = await self._connect()  # the background attempt failed: try once more now
        return self._ws

    def _drop(self, reopen: bool = False):
        """Forget the connection (closed in the background); `reopen` opens a new one right away."""
        ws, self._ws = self._ws, None
        if ws is not None:
            asyncio.get_running_loop().create_task(self._close(ws))
        if reopen and not self._closed and self._opening is None:
            self._opening = asyncio.get_running_loop().create_task(self._connect())

    @staticmethod
    async def _close(ws):
        try:
            await ws.close()
        except Exception:
            pass

    async def _send(self, action: str, task_id: str, payload: dict):
        await self._ws.send(json.dumps({"header": {"action": action, "task_id": task_id, "streaming": "duplex"},
                                        "payload": payload}))

    async def _event(self) -> dict:
        """The next event of the task, skipping audio (none should come before the task has started)."""
        while True:
            message = await self._ws.recv()
            if isinstance(message, str):
                return json.loads(message)["header"]

    async def _start(self) -> str:
        task_id = uuid.uuid4().hex
        await self._send("run-task", task_id, {
            "task_group": "audio", "task": "tts", "function": "SpeechSynthesizer", "model": self.model,
            "parameters": {"text_type": "PlainText", "voice": self.voice, "format": "pcm",
                           "sample_rate": self._sample_rate},
            "input": {},
        })
        header = await self._event()
        if header.get("event") != "task-started":
            raise RuntimeError(f"百炼 TTS 任务没能开始：{header.get('error_message') or header}")
        return task_id

    # ---- synthesis

    async def _stream_pcm(self, text: str) -> AsyncIterator[bytes]:
        async with self._lock:
            for attempt in (1, 2):
                try:
                    await self._connection()
                    task_id = await self._start()
                    break
                except Exception as e:
                    self._drop()
                    if attempt == 2:
                        raise
                    logger.warning(f"connection lost ({e}), reconnecting")
            await self._send("continue-task", task_id, {"input": {"text": text}})
            await self._send("finish-task", task_id, {"input": {}})
            finished = False
            try:
                while True:
                    message = await self._ws.recv()
                    if isinstance(message, bytes):
                        yield message
                        continue
                    header = json.loads(message)["header"]
                    if header.get("event") == "task-finished":
                        finished = True
                        return
                    if header.get("event") == "task-failed":
                        raise RuntimeError(f"百炼 TTS 合成失败：{header.get('error_message') or header}")
            finally:
                if not finished:
                    # given up midway, or failed: its audio may still come, so this connection is done
                    self._drop(reopen=True)

    async def synthesize_stream(self, text: str) -> AsyncIterator[np.ndarray]:
        """Float32 chunks as they come. Bytes are held back until a whole 16-bit sample is there, and small
        pieces are gathered up to `min_chunk_secs` (the first one goes out at once)."""
        if self._closed:
            raise RuntimeError("TTS 实例已关闭")
        if not text.strip():
            raise ValueError("text 不能为空")
        min_bytes = int(self.min_chunk_secs * self._sample_rate) * 2
        pending, first = b"", True
        async for data in self._stream_pcm(text):
            pending += data
            if len(pending) < (2 if first else min_bytes):
                continue
            cut = len(pending) // 2 * 2
            pcm, pending = pending[:cut], pending[cut:]
            first = False
            yield np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        cut = len(pending) // 2 * 2
        if cut:
            yield np.frombuffer(pending[:cut], dtype="<i2").astype(np.float32) / 32768.0

    async def aclose(self):
        if self._closed:
            return
        self._closed = True
        opening, self._opening = self._opening, None
        if opening is not None:
            opening.cancel()
            try:
                ws = await opening
            except BaseException:
                ws = None
            if ws is not None:
                await self._close(ws)
        ws, self._ws = self._ws, None
        if ws is not None:
            await self._close(ws)

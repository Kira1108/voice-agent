"""WebRTC endpoints: a test page plus SDP offer/answer signalling, one pipeline per peer connection.

    GET  /webrtc                   the page (mic in, bot audio out, live two-track timeline)
    POST /webrtc/{agent}/offer     {"sdp", "type"} -> answer; agent is a key of AGENTS ("chatbot",
                                   "simple_chat", "translator", "stfr", "realtime", "bailian_chat"); the session runs until either side hangs up

The pipelines are the same as the websocket routes'; only the transport differs.
"""
import asyncio
import logging
from pathlib import Path

from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from loguru import logger as _logger
from pydantic import BaseModel

from app.audio.recorder import DualChannelRecorder
from app.audio.vad_accumulator import VADAccumulator
from app.pipeline.pipeline import Pipeline
from app.plugins.llm.naive_agent import NaiveAgentComponent
from app.plugins.llm.openrouter import create_pydantic_ai_model as open_router_model
from app.plugins.llm.local_llm import create_pydantic_ai_model as local_llm_model
from app.plugins.llm.mlx_llm import create_pydantic_ai_model as mlx_llm_model
from app.plugins.llm.qwen_realtime import QwenRealtimeComponent
from app.plugins.llm.stfr import STFRComponent
from app.plugins.llm.translator import SimulTranslatorComponent
from app.plugins.stt.component import Qwen3STTComponent, TencentSTTComponent
from app.plugins.tts.bailian_tts import BailianTTS
from app.plugins.tts.component import VolTTS2Component, VolTTSComponent
from app.plugins.tts.vol_tts import VolTTS
from app.plugins.turn import BackchannelComponent, BargeInAggregator
from app.transport.webrtc import WebRTCTransport
from app.plugins.tts.vol_tts2 import VolTTS2

logger = _logger.bind(component="WebRTC")
logging.getLogger("aioice").setLevel(logging.WARNING)  # logs every ICE candidate pair at INFO

# No STUN by default: enough on localhost / a LAN. Without this aiortc falls back to Google's STUN server,
# which is unreachable from mainland China and stalls every answer for ~5 s. Add servers to go over the internet,
# e.g. RTCIceServer("stun:stun.qq.com:3478"); the page's RTCPeerConnection needs the same.
ICE_SERVERS: list[RTCIceServer] = []

PAGE = Path(__file__).resolve().parent.parent / "static" / "webrtc.html"

router = APIRouter(prefix="/webrtc", tags=["webrtc"])


def chatbot_components():
    return [
        TencentSTTComponent(),
        BargeInAggregator(),
        NaiveAgentComponent(model=local_llm_model()),
        # VolTTSComponent(VolTTS(speaker="S_1oFofbRk2")),  # cloned voice (seed-icl-2.0)
        VolTTS2Component(VolTTS2(speaker = "zh_female_vv_uranus_bigtts")),
    ]


def bailian_chat_components(backchannel: bool = True):
    """chatbot, with the Bailian TTS (app/plugins/tts/bailian_tts.py): sentence by sentence, like VolTTS.

    backchannel: say "嗯" now and then while the user pauses mid-turn (app/plugins/turn/backchannel.py)."""
    tts = BailianTTS(model="qwen-audio-3.1-tts-flash", voice="qiaoxiaojiao_v3.1")
    return [
        TencentSTTComponent(),
        BargeInAggregator(),
        *([BackchannelComponent(tts)] if backchannel else []),
        NaiveAgentComponent(model=local_llm_model()),
        VolTTSComponent(tts),
    ]


def translator_components():
    """Chinese speech in, English speech out: same pipeline as /websocket/translator."""
    return [
        VADAccumulator(),
        Qwen3STTComponent(),
        SimulTranslatorComponent(model=local_llm_model(), max_waits = 4, pause_secs = 2),  # waits on fragments too short to translate
        VolTTSComponent(VolTTS(speaker="S_1oFofbRk2")),
    ]
    
def simple_chat_components():
    """Chat on the local MLX LLM: start it first with bash_scripts/start_mlx_llm.sh."""
    return [
        TencentSTTComponent(),
        BargeInAggregator(),
        NaiveAgentComponent(model=mlx_llm_model()),
        VolTTSComponent(VolTTS()),
    ]


def stfr_components():
    """Chat with a fast responder that hands slow work to background thinkers (app/plugins/llm/stfr.py)."""
    return [
        TencentSTTComponent(),
        BargeInAggregator(),
        STFRComponent(model=local_llm_model(), thinker_model=local_llm_model()),
        VolTTS2Component(VolTTS2(speaker="zh_female_vv_uranus_bigtts")),  # cloned voice: VolTTS2 picks seed-icl-2.0
    ]


def realtime_components():
    """One speech-to-speech model does it all: VAD, recognition, the reply and its voice (Qwen realtime)."""
    return [QwenRealtimeComponent(voice="longanqian")]


AGENTS = {
    "chatbot": chatbot_components,
    "translator": translator_components,
    "simple_chat": simple_chat_components,
    "stfr": stfr_components,
    "realtime": realtime_components,
    "bailian_chat": bailian_chat_components,
}

# live sessions, so they are not garbage collected mid-call and can be closed on shutdown
_sessions: dict[RTCPeerConnection, asyncio.Task] = {}


class Offer(BaseModel):
    sdp: str
    type: str


@router.get("", response_class=HTMLResponse)
async def page():
    return PAGE.read_text(encoding="utf-8")  # read per request, so edits show up on reload


@router.post("/{agent}/offer")
async def offer(agent: str, body: Offer):
    build = AGENTS.get(agent)
    if build is None:
        raise HTTPException(404, f"unknown agent {agent!r}, available: {', '.join(AGENTS)}")

    pc = RTCPeerConnection(RTCConfiguration(iceServers=ICE_SERVERS))
    transport = WebRTCTransport(recorder=DualChannelRecorder.for_session(f"{agent}_webrtc"))
    transport.attach(pc)
    try:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=body.sdp, type=body.type))
        pc.addTrack(transport.output.track)
        await pc.setLocalDescription(await pc.createAnswer())  # waits for ICE gathering: no trickle needed
        pipeline = Pipeline(transport, build())
    except Exception:
        await pc.close()
        raise

    async def run_session():
        try:
            await pipeline.run()
        finally:
            await pc.close()
            _sessions.pop(pc, None)
            logger.info(f"{agent} peer connection closed ({len(_sessions)} left)")

    _sessions[pc] = asyncio.create_task(run_session())
    logger.info(f"{agent} peer connection opened ({len(_sessions)} live)")
    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}


async def _close_all():
    for pc in list(_sessions):
        await pc.close()
    await asyncio.gather(*_sessions.values(), return_exceptions=True)


router.add_event_handler("shutdown", _close_all)

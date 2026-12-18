"""The conversation context: what the user heard of each reply goes into the history, nothing more."""
import asyncio

import numpy as np
import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.context import ConversationContext, strip_markers
from app.frame import AudioFrame, BotSpokeFrame, ConversationFrame, InterruptFrame, TextFrame
from app.plugins.llm.naive_agent import NaiveAgentComponent
from app.plugins.tts.component import Qwen3TTSComponent
from app.transport.spoken import SpokenLedger
from app.transport.webrtc import WebRTCOutput

MARKER = ConversationContext().interrupted_marker  # appended to a cut-off reply


def spoken(uid, sentences, interrupted=False):
    return BotSpokeFrame(utterance_id=uid, sentences=sentences, interrupted=interrupted)


def roles(history):
    """[("user", text), ("bot", text), ...] for easy comparison."""
    out = []
    for m in history:
        for p in m.parts:
            out.append(("user" if isinstance(m, ModelRequest) else "bot", p.content))
    return out


# ---- ConversationContext ----

def test_a_reply_played_to_the_end_goes_into_history_as_heard():
    ctx = ConversationContext()
    ctx.add_user(1, "你好")
    ctx.set_generated(1, "你好呀。今天天气不错。")
    ctx.set_spoken(spoken(1, [("你好呀。", 1.0), ("今天天气不错。", 1.0)]))
    ctx.add_user(2, "是啊")
    prompt, history = ctx.prompt_and_history(2)
    assert prompt == "是啊"
    assert roles(history) == [("user", "你好"), ("bot", "你好呀。今天天气不错。")]


def test_an_interrupted_reply_keeps_only_whole_sentences_heard_and_a_marker():
    ctx = ConversationContext()
    ctx.add_user(1, "讲个故事")
    ctx.set_generated(1, "从前有座山。山里有座庙。庙里有个老和尚。")
    ctx.set_spoken(spoken(1, [("从前有座山。", 1.0), ("山里有座庙。", 0.5), ("庙里有个老和尚。", 0.0)], True))
    ctx.add_user(2, "停")
    prompt, history = ctx.prompt_and_history(2)
    assert roles(history) == [("user", "讲个故事"), ("bot", "从前有座山。" + MARKER)]
    assert prompt == "停"


def test_partial_cut_keeps_the_start_of_the_sentence_that_was_cut():
    ctx = ConversationContext(partial="cut", interrupted_marker="")
    ctx.add_user(1, "q")
    ctx.set_spoken(spoken(1, [("One.", 1.0), ("Two three four five.", 0.5)], True))
    ctx.add_user(2, "next")
    assert roles(ctx.prompt_and_history(2)[1])[1] == ("bot", "One. Two three…")


def test_a_partly_heard_chunk_of_several_sentences_keeps_the_ones_that_fit():
    ctx = ConversationContext(interrupted_marker="")
    ctx.add_user(1, "q")
    # one TTS chunk with three 6-character sentences, 60% played: 10.8 characters
    ctx.set_spoken(spoken(1, [("从前有座山。山里有座庙。庙里有个和尚", 0.6)], True))
    ctx.add_user(2, "x")
    assert roles(ctx.prompt_and_history(2)[1])[1] == ("bot", "从前有座山。")


def test_split_sentences_gives_the_text_back():
    from app.context.conversation import split_sentences
    text = "他说：“好的。”然后走了！真的吗?Yes. 最后一句没有句号"
    pieces = split_sentences(text)
    assert "".join(pieces) == text
    assert pieces[:2] == ["他说：“好的。”", "然后走了！"] and pieces[-1] == " 最后一句没有句号"


def test_nothing_heard_leaves_no_bot_message_and_merges_the_user_turns():
    ctx = ConversationContext()
    ctx.add_user(1, "帮我订机票")
    ctx.set_generated(1, "好的，请问去哪里？")       # generated, but cut before any audio played
    ctx.set_spoken(spoken(1, [], True))
    ctx.add_user(2, "算了，订火车票")
    prompt, history = ctx.prompt_and_history(2)
    assert history == []
    assert prompt == "帮我订机票\n算了，订火车票"     # user / assistant still alternate


def test_without_a_report_the_generated_reply_is_used():
    ctx = ConversationContext()
    ctx.add_user(1, "hi")
    ctx.set_generated(1, "hello there")              # e.g. a transport that does not report
    ctx.add_user(2, "how are you")
    assert roles(ctx.prompt_and_history(2)[1]) == [("user", "hi"), ("bot", "hello there")]


def test_unknown_text_keeps_the_generated_reply_and_marks_the_interrupt():
    ctx = ConversationContext()
    ctx.add_user(1, "hi")
    ctx.set_generated(1, "hello there")
    ctx.set_spoken(spoken(1, None, True))            # TTS without sentence marks
    ctx.add_user(2, "x")
    assert roles(ctx.prompt_and_history(2)[1])[1] == ("bot", "hello there" + MARKER)


def test_report_order_does_not_matter_and_a_late_interrupt_does_not_undo_a_complete_reply():
    ctx = ConversationContext()
    ctx.add_user(1, "hi")
    ctx.set_spoken(spoken(1, [("Hello.", 1.0)]))
    ctx.set_generated(1, "Hello. And more.")         # late: the report wins
    ctx.set_spoken(spoken(1, [], True))              # late interrupt of a finished reply
    ctx.add_user(2, "x")
    assert roles(ctx.prompt_and_history(2)[1])[1] == ("bot", "Hello.")


def test_a_reopened_turn_replaces_the_unanswered_one():
    ctx = ConversationContext()
    ctx.add_user(1, "我想问一下")
    ctx.set_spoken(spoken(1, [], True))              # cut while thinking, turn re-opened
    ctx.add_user(2, "我想问一下明天天气")             # the merged turn
    prompt, history = ctx.prompt_and_history(2)
    assert prompt == "我想问一下明天天气" and history == []
    assert [t.utterance_id for t in ctx.turns] == [2]


def test_at_most_max_turns_are_kept():
    ctx = ConversationContext(max_turns=2)
    for uid in (1, 2, 3):
        ctx.add_user(uid, f"q{uid}")
        ctx.set_spoken(spoken(uid, [(f"a{uid}", 1.0)]))
    assert [t.utterance_id for t in ctx.turns] == [2, 3]
    with pytest.raises(KeyError):
        ctx.prompt_and_history(1)


# ---- SpokenLedger (transport side) ----

def test_ledger_reports_heard_fractions_per_sentence():
    ledger = SpokenLedger()
    s1 = ledger.add(1, 100, text="A.")
    ledger.add(1, 100)                               # more audio of the same sentence
    s2 = ledger.add(1, 100, text="B.")
    s1.heard, s2.heard = 200, 25
    frame = ledger.finish(1, interrupted=True)
    assert frame.sentences == [("A.", 1.0), ("B.", 0.25)] and frame.interrupted
    assert ledger.finish(1, interrupted=True) is None  # reported once


def test_ledger_interrupt_reports_a_reply_cut_before_any_audio():
    ledger = SpokenLedger()
    assert [(f.utterance_id, f.sentences) for f in ledger.interrupt(5)] == [(5, [])]


def test_ledger_without_sentence_marks_reports_unknown_text():
    ledger = SpokenLedger()
    ledger.add(1, 100)
    assert ledger.finish(1, interrupted=False).sentences is None


def test_ledger_reply_played_to_the_end_is_fully_heard_without_counting():
    ledger = SpokenLedger()                          # the websocket transport never counts `heard`
    ledger.add(1, 1.0, text="A.", start=10.0, end=11.0)
    ledger.add(1, 1.0, text="B.", start=11.0, end=12.0)
    assert ledger.finish(1, interrupted=False).sentences == [("A.", 1.0), ("B.", 1.0)]


def test_ledger_estimates_heard_from_the_playback_clock():
    ledger = SpokenLedger()
    ledger.add(1, 1.0, text="A.", start=10.0, end=11.0)
    ledger.add(1, 1.0, text="B.", start=11.0, end=12.0)
    ledger.hear_until(11.5)
    assert ledger.finish(1, interrupted=True).sentences == [("A.", 1.0), ("B.", 0.5)]


# ---- TTS marks sentence starts ----

class FakeTTS:
    sample_rate = 24000

    async def synthesize_stream(self, text):
        for _ in range(3):
            yield np.zeros(240, dtype=np.float32)

    async def aclose(self):
        pass


class Collect:
    def __init__(self):
        self.frames = []

    def put(self, frame):
        self.frames.append(frame)


async def test_tts_marks_the_first_chunk_of_each_sentence_with_its_text():
    tts, out = Qwen3TTSComponent(FakeTTS()), Collect()
    tts.downstream = out
    await tts.handle(TextFrame(text="你好。", utterance_id=1))
    assert [f.text for f in out.frames if f.audio_data] == ["你好。", None, None]


# ---- end to end: LLM component + WebRTC transport + controller ----

REPLY = ["从前有座山。", "山里有座庙。", "庙里有个老和尚。"]


@pytest.fixture
def llm_calls():
    return []


@pytest.fixture
def model(llm_calls):
    async def stream(messages, info: AgentInfo):
        llm_calls.append((messages, info.instructions))
        for sentence in REPLY:
            yield sentence
    return FunctionModel(stream_function=stream)


async def play_reply(llm, out, uid, text):
    """LLM reply → fake TTS (one marked audio frame per pushed chunk, 50 ms per character) → transport queue."""
    chunks = Collect()
    llm.downstream = chunks
    await llm.handle(TextFrame(text=text, utterance_id=uid))
    for frame in chunks.frames:
        if frame.text:
            audio = bytes(int(len(frame.text) * 0.05 * 24000) * 2)
            await out.handle(AudioFrame(audio_data=audio, sample_rate=24000, utterance_id=uid, text=frame.text))
    await out.handle(AudioFrame(audio_data=b"", sample_rate=24000, utterance_id=uid, is_end=True))


async def test_the_next_turn_only_sees_what_was_heard(controller, model, llm_calls):
    llm = NaiveAgentComponent(model=model, system_prompt="SYS")
    llm.bind(controller)
    out = WebRTCOutput(controller)

    # turn 1: played to the end
    await play_reply(llm, out, 1, "讲个故事")
    for _ in range(200):
        out.track._next_chunk()
    await asyncio.sleep(0.05)

    # turn 2: 18 characters = 0.9 s of audio; cut after 0.4 s (20 chunks of 20 ms), in the second sentence
    await play_reply(llm, out, 2, "再讲一个")
    for _ in range(20):
        out.track._next_chunk()
    controller.receive(InterruptFrame(utterance_id=2))
    await asyncio.sleep(0.05)

    await llm.handle(TextFrame(text="你刚才说到哪了", utterance_id=3))
    messages, instructions = llm_calls[-1]
    assert instructions == "SYS"                     # applied even with an external history
    assert roles(messages) == [
        ("user", "讲个故事"), ("bot", "".join(REPLY)),
        ("user", "再讲一个"), ("bot", "从前有座山。" + MARKER),
        ("user", "你刚才说到哪了"),
    ]


async def test_context_false_keeps_the_old_behaviour(controller, model, llm_calls):
    llm = NaiveAgentComponent(model=model, context=False)
    llm.bind(controller)
    llm.downstream = Collect()
    await llm.handle(TextFrame(text="讲个故事", utterance_id=1))
    controller.receive(spoken(1, [], True))          # ignored: no context
    await asyncio.sleep(0.05)
    await llm.handle(TextFrame(text="然后呢", utterance_id=2))
    assert roles(llm_calls[-1][0]) == [("user", "讲个故事"), ("bot", "".join(REPLY)), ("user", "然后呢")]


# ---- shown on the page ----

async def test_every_change_is_published_with_what_was_generated_and_heard(controller):
    ctx = ConversationContext()
    ctx.bind(controller)
    seen = []
    controller.subscribe(seen.append, ConversationFrame)
    ctx.add_user(1, "讲个故事")
    ctx.set_generated(1, "从前有座山。山里有座庙。")
    controller.receive(spoken(1, [("从前有座山。山里有座庙。", 0.6)], True))
    await asyncio.sleep(0.05)
    assert len(seen) == 3                            # user turn, generated, heard
    turn = seen[-1].turns[-1]
    assert turn["said"] == "从前有座山。" + MARKER     # exactly what the LLM gets next turn
    assert turn["heard"] == "从前有座山。" and turn["generated"] == "从前有座山。山里有座庙。"
    assert turn["reported"] and turn["interrupted"]


async def test_webrtc_output_forwards_the_history_to_the_page(controller):
    out = WebRTCOutput(controller)
    sent = []
    out.events.send = sent.append
    controller.receive(ConversationFrame(turns=[{"user": "hi"}]))
    await asyncio.sleep(0.05)
    assert [f.turns for f in sent if isinstance(f, ConversationFrame)] == [[{"user": "hi"}]]


# ---- markers the model copies from the history ----

def test_strip_markers_removes_the_configured_marker_and_bracketed_look_alikes():
    text = "好的（被打断）。我说到哪了(被打断了)，嗯... ...（用户没说话）(Interrupted) 北京时间（UTC+8）。"
    assert strip_markers(text, "... ...") == "好的。我说到哪了，嗯 北京时间（UTC+8）。"
    assert ConversationContext(interrupted_marker="... ...").strip_markers("查到了... ...（被打断）") == "查到了"


async def test_the_chatbot_never_says_nor_remembers_a_marker():
    async def imitating(messages, info: AgentInfo):
        for piece in ("刚才说到庙里（被打断）", "。老和尚在讲故事... ...", "。"):
            yield piece

    llm = NaiveAgentComponent(model=FunctionModel(stream_function=imitating),
                              context=ConversationContext(interrupted_marker="... ..."))
    out = Collect()
    llm.downstream = out
    await llm.handle(TextFrame(text="继续讲", utterance_id=1))
    spoken = "".join(f.text for f in out.frames)
    assert "被打断" not in spoken and "... ..." not in spoken and "老和尚在讲故事" in spoken
    assert llm.context.snapshot()[-1]["generated"] == "刚才说到庙里。老和尚在讲故事。"


# ---- what the bot did: tool calls and their results in the history

def kinds(history):
    out = []
    for m in history:
        for p in m.parts:
            out.append(f"{'bot' if isinstance(m, ModelResponse) else 'req'}:{type(p).__name__}"
                       + (f":{getattr(p, 'tool_name', '')}" if hasattr(p, "tool_name") else ""))
    return out


def test_actions_and_notes_go_into_the_history_where_they_happened():
    ctx = ConversationContext()
    ctx.add_user(1, "黄仁勋最近在干嘛")
    ctx.set_generated(1, "我帮你查一下。")
    ctx.add_action(1, "delegate", {"instruction": "查黄仁勋的近况"}, "已交给后台，任务 #1")
    ctx.add_note(-1, "【后台查到的资料，用户没听到】查黄仁勋的近况：他在台北发布了新芯片")

    prompt, history = ctx.prompt_and_history(-1)       # speaking right after it: the note is the prompt
    assert prompt.startswith("【后台查到的资料，用户没听到】")
    assert kinds(history) == [
        "req:UserPromptPart", "bot:TextPart", "bot:ToolCallPart:delegate", "req:ToolReturnPart:delegate",
    ]

    ctx.set_generated(-1, "查到了，他在台北发布了新芯片。")
    ctx.add_user(2, "什么芯片")
    prompt, history = ctx.prompt_and_history(2)
    assert prompt == "什么芯片"
    assert kinds(history)[-3:] == ["req:ToolReturnPart:delegate", "req:UserPromptPart", "bot:TextPart"]
    assert history[-2].parts[-1].content.startswith("【后台查到的资料")   # the note, on the user's side
    assert [t["user"] for t in ctx.snapshot()] == ["黄仁勋最近在干嘛", None, "什么芯片"]


def test_a_note_nobody_was_told_goes_with_the_next_words_in_one_user_message():
    ctx = ConversationContext()
    ctx.add_user(1, "会下雪吗")
    ctx.set_generated(1, "我去看看。")
    ctx.add_note(-1, "【后台查到的资料，用户没听到】二月降雪概率高")   # not spoken
    ctx.add_user(2, "还没看到吧")
    prompt, history = ctx.prompt_and_history(2)
    assert prompt == "【后台查到的资料，用户没听到】二月降雪概率高\n还没看到吧"   # user and assistant still alternate
    assert kinds(history) == ["req:UserPromptPart", "bot:TextPart"]


async def test_an_llm_error_midway_keeps_what_was_said_before_the_apology():
    async def breaks(messages, info: AgentInfo):
        yield "从前有座山。"
        await asyncio.sleep(0.15)   # apart in time, as a real model streams (stream_text merges within 0.1 s)
        yield "山里"
        await asyncio.sleep(0.15)
        raise RuntimeError("down")

    llm = NaiveAgentComponent(model=FunctionModel(stream_function=breaks))
    out = Collect()
    llm.downstream = out
    await llm.handle(TextFrame(text="讲故事", utterance_id=1))
    assert [f.text for f in out.frames] == ["从前有座山。", "不好意思，系统出了点毛病,再见。"]
    assert llm.context.snapshot()[-1]["generated"] == "从前有座山。不好意思，系统出了点毛病,再见。"


# ---- a '.' inside a number or a name is not the end of a sentence

def test_split_sentences_keeps_decimals_and_names_whole():
    from app.plugins.llm.naive_agent import split_sentences as split_stream
    from app.context.conversation import split_sentences
    assert split_stream("圆周率是3.") == ("", "圆周率是3.")               # may be 3.14: wait for more
    assert split_stream("圆周率是3.14159，还有") == ("", "圆周率是3.14159，还有")
    assert split_stream("see example.com for") == ("", "see example.com for")
    assert split_stream("Revenue was 3.5 billion. Next") == ("Revenue was 3.5 billion.", " Next")
    assert split_sentences("圆周率是3.14。官网是example.com。") == ["圆周率是3.14。", "官网是example.com。"]


async def test_a_number_streamed_across_the_point_is_sent_whole():
    async def stream(messages, info: AgentInfo):
        for piece in ("圆周率大约是3.", "14159，", "很长的数字。"):
            yield piece
            await asyncio.sleep(0.15)   # apart in time, as a real model streams

    llm = NaiveAgentComponent(model=FunctionModel(stream_function=stream))
    out = Collect()
    llm.downstream = out
    await llm.handle(TextFrame(text="圆周率是多少", utterance_id=1))
    assert [f.text for f in out.frames if f.text] == ["圆周率大约是3.14159，很长的数字。"]



# ---- VolTTS2: the audio does not say which text it is; what was heard comes from the seconds played

def test_ledger_reports_seconds_played_for_audio_without_its_text():
    ledger = SpokenLedger(units_per_sec=96000)          # WebRTC: bytes of 48 kHz 16-bit mono
    seg = ledger.add(1, 96000 * 4)                      # 4 s of VolTTS2 audio, no sentence marks
    seg.heard = 96000 * 1.5                             # 1.5 s of it played
    frame = ledger.interrupt(1)[0]
    assert frame.sentences is None and frame.played_secs == 1.5


def test_a_voltts2_reply_cut_off_keeps_what_fits_in_the_seconds_played():
    ctx = ConversationContext()
    ctx.add_user(1, "讲个故事")
    ctx.set_generated(1, "从前有座山。山里有座庙。庙里有个老和尚。")     # 6 + 6 + 8 characters
    ctx.set_spoken(BotSpokeFrame(utterance_id=1, sentences=None, interrupted=True, played_secs=3.0))
    assert ctx.snapshot()[0]["heard"] == "从前有座山。山里有座庙。"          # 3 s x 4.5 = 13.5 characters


def test_a_voltts2_reply_cut_in_a_long_sentence_keeps_the_clauses_heard():
    """The screenshot: one long sentence, cut in the middle. Whole sentences would keep nothing."""
    reply = ("看到了，刚才在跟你聊，这个模型能让你像玩游戏一样用WASD键控制移动，还能用鼠标看不同视角，"
             "而且支持拖拽来控制物体的运动轨迹。不过它目前还是预览版。")
    ctx = ConversationContext()
    ctx.add_user(1, "看到了吗")
    ctx.set_generated(1, reply)
    ctx.set_spoken(BotSpokeFrame(utterance_id=1, sentences=None, interrupted=True, played_secs=8.0))
    assert ctx.snapshot()[0]["heard"] == "看到了，刚才在跟你聊，这个模型能让你像玩游戏一样用WASD键控制移动，"


def test_a_voltts2_reply_cut_before_its_first_clause_leaves_nothing_heard():
    ctx = ConversationContext()
    ctx.add_user(1, "最近有什么消息")
    ctx.set_generated(1, "Anthropic计划融资一百七十亿美元买芯片。")
    ctx.set_spoken(BotSpokeFrame(utterance_id=1, sentences=None, interrupted=True, played_secs=1.0))
    assert ctx.snapshot()[0]["said"] is None                                # no bot message to imitate


def test_a_voltts2_reply_played_to_the_end_keeps_the_whole_text():
    ctx = ConversationContext()
    ctx.add_user(1, "你好")
    ctx.set_generated(1, "你好呀。")
    ctx.set_spoken(BotSpokeFrame(utterance_id=1, sentences=None, played_secs=0.5))
    assert ctx.snapshot()[0]["said"] == "你好呀。"

"""STFR: the fast responder answers right away and hands slow work to background thinker tasks."""
import asyncio

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from app.frame import (
    BotSpokeFrame,
    BotStoppedSpeakingFrame,
    TasksFrame,
    InterruptFrame,
    TextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from app.plugins.llm.stfr import NOTE_TAG, Orchestrator, Responder, STFRComponent, TaskLimitError, Thinker


class Sink:
    def __init__(self):
        self.frames = []

    def put(self, frame):
        self.frames.append(frame)


def said_by_user(part) -> bool:
    return isinstance(part, UserPromptPart)


def last_prompt(messages) -> str:
    request = next(m for m in reversed(messages) if isinstance(m, ModelRequest) and
                   any(said_by_user(p) for p in m.parts))
    return next(p.content for p in reversed(request.parts) if said_by_user(p))


def tool_returns(messages) -> list[ToolReturnPart]:
    return [p for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart)]


NEWS = "__news__"      # replies key: speaking unprompted, right after the note of a result
SILENT = "__silent__"  # reply: call stay_silent instead of speaking


class FakeResponder:
    """Calls a tool when the user's words are in `tools` (then says `after`), otherwise says `replies[words]`.
    Right after a result's note, nobody having spoken, it says `replies[NEWS]`."""

    def __init__(self, tools=None, replies=None, after="我帮你查一下。"):
        self.tools = tools or {}       # user words -> (tool name, args)
        self.replies = replies or {}   # user words -> what to say
        self.after = after
        self.prompts = []              # every prompt the responder got, task board included
        self.news = []                 # the notes it spoke up after, unprompted
        self.histories = []            # the messages of each run, as the model got them

    async def stream(self, messages, info: AgentInfo):
        last = messages[-1]
        returns = [p for p in last.parts if isinstance(p, ToolReturnPart)]
        asked = any(said_by_user(p) for p in last.parts)
        words = last_prompt(messages).rsplit("【用户】\n", 1)[-1] if asked else ""
        user_words = set(self.tools) | set(self.replies)
        if words.startswith(NOTE_TAG) and words.rsplit("\n", 1)[-1] not in user_words:   # only a note
            self.histories.append(messages)
            self.news.append(words)
            reply = self.replies.get(NEWS, "查到了。")
            if reply == SILENT:
                yield {0: DeltaToolCall(name="stay_silent", json_args="{}", tool_call_id="c-silent")}
                return
            yield reply
            return
        if returns and not asked:                  # after a tool call of this run
            if returns[-1].tool_name == "stay_silent":
                yield ""
                return
            yield self.after
            return
        self.histories.append(messages)
        prompt = last_prompt(messages)
        words = prompt.rsplit("【用户】\n", 1)[-1]
        self.prompts.append(prompt)
        if words in self.tools:
            name, args = self.tools[words]
            yield {0: DeltaToolCall(name=name, json_args=args, tool_call_id=f"c{len(self.prompts)}")}
            return
        yield self.replies.get(words, f"好的，{words}")


def notes_seen(messages) -> list[str]:
    """The notes (results) in what the model got, current prompt included."""
    return [p.content for m in messages if isinstance(m, ModelRequest) for p in m.parts
            if isinstance(p, UserPromptPart) and NOTE_TAG in p.content]


class FakeThinker:
    """Asks for the time with its own tool, then answers once `release` is set."""

    def __init__(self):
        self.release = asyncio.Event()
        self.prompts = []

    async def respond(self, messages, info: AgentInfo):
        returns = tool_returns(messages)
        if not returns:
            self.prompts.append(last_prompt(messages))
            return ModelResponse(parts=[ToolCallPart("get_current_time", {}, "t1")])
        await self.release.wait()
        return ModelResponse(parts=[TextPart(f"现在是 {returns[-1].content}")])


def component(responder: FakeResponder, thinker: FakeThinker, **kwargs) -> STFRComponent:
    comp = STFRComponent(
        responder=Responder(model=FunctionModel(stream_function=responder.stream)),
        thinker=Thinker(model=FunctionModel(function=thinker.respond)),
        **kwargs,
    )
    comp.downstream = Sink()
    return comp


def said(comp, uid=None):
    return [f.text for f in comp.downstream.frames if uid is None or f.utterance_id == uid]


DELEGATE_TIME = ("delegate", '{"instruction": "查一下现在几点"}')


async def wait_for(condition, secs=1.0):
    for _ in range(int(secs / 0.01)):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met in time")


async def test_delegate_answers_at_once_and_the_thinker_runs_in_the_background_with_its_own_tools():
    responder, thinker = FakeResponder(tools={"几点了": DELEGATE_TIME}), FakeThinker()
    comp = component(responder, thinker)
    await comp.handle(TextFrame(text="几点了", utterance_id=1))
    assert said(comp, 1) == ["我帮你查一下。", ""]                  # spoken without waiting for the thinker
    task = comp.orchestrator.tasks[1]
    assert task.status == "running" and task.instruction == "查一下现在几点"
    thinker.release.set()
    await wait_for(lambda: task.status == "done")
    assert task.result.startswith("现在是 20")                     # the thinker called get_current_time
    assert "用户：几点了" in thinker.prompts[0] and "查一下现在几点" in thinker.prompts[0]


async def test_a_result_is_told_proactively_once_nobody_is_speaking(controller):
    responder, thinker = FakeResponder(tools={"几点了": DELEGATE_TIME}, replies={NEWS: "查到了，现在是下午。"}), FakeThinker()
    comp = component(responder, thinker)
    comp.bind(controller)
    run = asyncio.create_task(comp.run())
    comp.put(TextFrame(text="几点了", utterance_id=1))
    await wait_for(lambda: comp._playing == 1)
    thinker.release.set()                                           # done while the bridge is still playing
    await wait_for(lambda: comp.orchestrator.tasks[1].status == "done")
    await asyncio.sleep(0.05)
    assert said(comp, -1) == []                                     # not over the bot's own voice
    controller.receive(BotStoppedSpeakingFrame(utterance_id=1))
    await wait_for(lambda: said(comp, -1))
    assert said(comp, -1) == ["查到了，现在是下午。", ""]
    # it spoke right after the result's note, after its own "我帮你查一下。"
    assert responder.news[-1].startswith(NOTE_TAG + "查一下现在几点") and "现在是 20" in responder.news[-1]
    assert not comp.orchestrator.tasks[1].reported                # generated, not heard yet
    controller.receive(BotSpokeFrame(utterance_id=-1, sentences=[("查到了，现在是下午。", 1.0)]))
    await wait_for(lambda: comp.orchestrator.tasks[1].reported)    # played to the end: told
    turn = comp.context.snapshot()[-1]
    assert turn["user"] is None and turn["note"].startswith(NOTE_TAG)
    run.cancel()
    await comp.orchestrator.shutdown()


async def test_a_result_that_lands_while_the_user_speaks_goes_out_with_the_next_reply(controller):
    responder, thinker = FakeResponder(tools={"几点了": DELEGATE_TIME}), FakeThinker()
    comp = component(responder, thinker)
    comp.bind(controller)
    run = asyncio.create_task(comp.run())
    await comp.handle(TextFrame(text="几点了", utterance_id=1))
    controller.receive(BotStoppedSpeakingFrame(utterance_id=1))
    controller.receive(UserStartedSpeakingFrame(utterance_id=2))
    await asyncio.sleep(0.02)
    thinker.release.set()
    await wait_for(lambda: comp.orchestrator.tasks[1].status == "done")
    await asyncio.sleep(0.05)
    assert said(comp, -1) == []                                     # the user has the floor
    controller.receive(UserStoppedSpeakingFrame(utterance_id=2))
    comp.put(TextFrame(text="谢谢", utterance_id=2))
    await wait_for(lambda: said(comp, 2))
    assert any("现在是 20" in m for m in notes_seen(responder.histories[-1]))   # before the user's words
    controller.receive(BotSpokeFrame(utterance_id=2, sentences=[("好的，谢谢", 1.0)]))
    await wait_for(lambda: comp.orchestrator.tasks[1].reported)
    controller.receive(BotStoppedSpeakingFrame(utterance_id=2))
    await asyncio.sleep(0.05)
    assert said(comp, -1) == []                                     # told already: no notice afterwards
    run.cancel()
    await comp.orchestrator.shutdown()


async def test_an_interrupt_cancels_the_reply_never_the_task(controller):
    responder, thinker = FakeResponder(tools={"几点了": DELEGATE_TIME}), FakeThinker()
    comp = component(responder, thinker)
    comp.bind(controller)
    await comp.handle(TextFrame(text="几点了", utterance_id=1))
    controller.receive(InterruptFrame(utterance_id=1))
    await asyncio.sleep(0.02)
    assert comp._playing is None and comp.orchestrator.tasks[1].status == "running"
    await comp.orchestrator.shutdown()


async def test_cancel_task_stops_the_thinker_and_nothing_is_reported():
    responder = FakeResponder(tools={"几点了": DELEGATE_TIME, "算了": ("cancel_task", '{"task_id": 1}')},
                              after="好的，不查了。")
    thinker = FakeThinker()
    comp = component(responder, thinker)
    await comp.handle(TextFrame(text="几点了", utterance_id=1))
    job = comp.orchestrator.tasks[1].job
    await comp.handle(TextFrame(text="算了", utterance_id=2))
    await asyncio.sleep(0)
    assert comp.orchestrator.tasks[1].status == "cancelled" and job.done()
    assert comp.orchestrator.unreported() == [] and comp.orchestrator.board() == ""


async def test_delegate_beyond_max_tasks_is_refused():
    thinker = FakeThinker()
    orchestrator = Orchestrator(Thinker(model=FunctionModel(function=thinker.respond)), max_tasks=2)
    orchestrator.delegate("a", "")
    orchestrator.delegate("b", "")
    try:
        orchestrator.delegate("c", "")
        raise AssertionError("expected a refusal")
    except TaskLimitError as e:
        assert "2 个任务" in str(e)
    assert len(orchestrator.running()) == 2
    await orchestrator.shutdown()
    assert {t.status for t in orchestrator.tasks.values()} == {"cancelled"}


async def test_the_user_speaking_over_a_notice_cuts_it_and_still_gets_an_answer(controller, broadcasts):
    responder, thinker = FakeResponder(replies={"嗯": "你说。"}), FakeThinker()
    comp = component(responder, thinker)
    comp.bind(controller)
    run = asyncio.create_task(comp.run())
    comp._playing = -1                                              # a notice turn is playing
    comp.put(TextFrame(text="嗯", utterance_id=3))
    await wait_for(lambda: said(comp, 3))
    assert any(isinstance(f, InterruptFrame) and f.utterance_id == -1 for f in broadcasts)
    assert said(comp, 3) == ["你说。", ""]                           # our own interrupt did not cancel the turn
    run.cancel()


async def test_one_utterance_per_turn_nothing_more_after_a_tool_call():
    async def second_take(messages, info):
        if not tool_returns(messages[-1:]):
            yield "还没查到，我再确认一下。"
            yield {0: DeltaToolCall(name="delegate", json_args='{"instruction": "查黄仁勋"}', tool_call_id="x")}
        else:
            yield "还没查出来，稍微等我一下。"                    # the model's second take: never spoken
    comp = STFRComponent(responder=Responder(model=FunctionModel(stream_function=second_take)),
                         thinker=Thinker(model=FunctionModel(function=FakeThinker().respond)))
    comp.downstream = Sink()
    await comp.handle(TextFrame(text="查到了吗", utterance_id=1))
    assert said(comp) == ["还没查到，我再确认一下。", ""]
    assert comp.orchestrator.tasks[1].instruction == "查黄仁勋"            # the tool still ran
    assert comp.context.snapshot()[0]["actions"][0]["tool"] == "delegate"
    await comp.orchestrator.shutdown()


def test_the_responder_has_no_tools_to_look_up_progress():
    tools = set(Responder(model=FunctionModel(function=FakeThinker().respond)).agent._function_toolset.tools)
    assert tools == {"delegate", "cancel_task", "stay_silent"}           # progress is on the board


async def test_a_result_stays_in_the_history_for_follow_up_questions():
    responder, thinker = FakeResponder(tools={"几点了": DELEGATE_TIME}), FakeThinker()
    comp = component(responder, thinker)
    await comp.handle(TextFrame(text="几点了", utterance_id=1))
    thinker.release.set()
    await wait_for(lambda: comp.orchestrator.tasks[1].status == "done")
    await comp.handle(TextFrame(text="好", utterance_id=2))
    await comp.handle(TextFrame(text="具体几分", utterance_id=3))
    assert any("现在是 20" in m for m in notes_seen(responder.histories[-1]))
    assert "【正在查】" not in responder.prompts[-1]                    # nothing running any more


async def test_every_change_of_a_task_is_broadcast_for_the_page(controller, broadcasts):
    responder, thinker = FakeResponder(tools={"几点了": DELEGATE_TIME}), FakeThinker()
    comp = component(responder, thinker)
    comp.bind(controller)
    await comp.handle(TextFrame(text="几点了", utterance_id=1))
    frames = lambda: [f for f in broadcasts if isinstance(f, TasksFrame)]
    await wait_for(lambda: any(f.tasks[0]["steps"] and f.tasks[0]["steps"][0]["done"] for f in frames()))
    steps = [f.tasks[0]["steps"][0] for f in frames() if f.tasks[0]["steps"]]
    assert steps[0]["tool"] == "get_current_time" and not steps[0]["done"]   # shown while it runs, then done
    thinker.release.set()
    await wait_for(lambda: frames()[-1].tasks[0]["status"] == "done")
    task = frames()[-1].tasks[0]
    assert task["steps"][0]["done"] and task["result"].startswith("现在是") and task["finished"] >= task["started"]
    await comp.handle(TextFrame(text="好", utterance_id=2))
    controller.receive(BotSpokeFrame(utterance_id=2, sentences=[("好的，好", 1.0)]))
    await wait_for(lambda: frames()[-1].tasks[0]["reported"])


async def test_history_markers_the_model_imitates_are_never_spoken_nor_remembered():
    responder = FakeResponder(replies={"天津有什么好玩的": "我去帮你看看。（用户没说话）", "然后呢": "查到了（被打断）。"})
    comp = component(responder, FakeThinker())
    await comp.handle(TextFrame(text="天津有什么好玩的", utterance_id=1))
    await comp.handle(TextFrame(text="然后呢", utterance_id=2))
    assert said(comp) == ["我去帮你看看。", "", "查到了。", ""]
    assert [t["said"] for t in comp.context.snapshot()] == ["我去帮你看看。", "查到了。"]


async def test_saying_look_without_a_tool_call_starts_no_task():
    """No guessing from keywords: "去五大道看看" once started a task nobody asked for."""
    responder = FakeResponder(replies={"好了吗": "天津这边查到了，你可以去五大道看看。"})
    comp = component(responder, FakeThinker())
    await comp.handle(TextFrame(text="好了吗", utterance_id=1))
    assert comp.orchestrator.tasks == {}


async def test_running_tasks_are_on_the_board_with_their_number_to_cancel_them():
    responder, thinker = FakeResponder(tools={"几点了": DELEGATE_TIME}), FakeThinker()
    comp = component(responder, thinker)
    await comp.handle(TextFrame(text="几点了", utterance_id=1))
    await comp.handle(TextFrame(text="算了不用了", utterance_id=2))
    assert "【正在查】" in responder.prompts[-1] and "- #1 查一下现在几点" in responder.prompts[-1]
    await comp.orchestrator.shutdown()


async def test_what_the_responder_handed_off_is_in_its_history_as_a_tool_call():
    responder, thinker = FakeResponder(tools={"几点了": DELEGATE_TIME}), FakeThinker()
    comp = component(responder, thinker)
    await comp.handle(TextFrame(text="几点了", utterance_id=1))
    await comp.handle(TextFrame(text="好的", utterance_id=2))
    history = responder.histories[-1]
    bot = next(m for m in history if isinstance(m, ModelResponse))
    text = [p.content for p in bot.parts if isinstance(p, TextPart)]
    calls = [(p.tool_name, p.args_as_dict()) for p in bot.parts if isinstance(p, ToolCallPart)]
    assert text == ["我帮你查一下。"]                                    # what it told the user
    assert calls == [("delegate", {"instruction": "查一下现在几点"})]   # and what it handed off
    assert tool_returns(history)[0].content == "已交给后台，任务 #1"
    assert comp.context.snapshot()[0]["actions"][0]["tool"] == "delegate"
    await comp.orchestrator.shutdown()


async def test_the_responder_may_hold_a_result_when_the_moment_is_wrong(controller):
    responder = FakeResponder(tools={"几点了": DELEGATE_TIME}, replies={NEWS: SILENT, "对了": "嗯。"})
    thinker = FakeThinker()
    comp = component(responder, thinker)
    comp.bind(controller)
    run = asyncio.create_task(comp.run())
    comp.put(TextFrame(text="几点了", utterance_id=1))
    await wait_for(lambda: comp._playing == 1)
    controller.receive(BotStoppedSpeakingFrame(utterance_id=1))
    thinker.release.set()
    await wait_for(lambda: responder.news)
    await asyncio.sleep(0.05)
    task = comp.orchestrator.tasks[1]
    assert said(comp, -1) == [] and task.held and not task.reported           # nothing said, kept
    assert comp.context.snapshot()[-1]["said"] is None                         # the result is there, unsaid
    controller.receive(UserStoppedSpeakingFrame(utterance_id=None))             # would trigger a notice
    await asyncio.sleep(0.05)
    assert len(responder.news) == 1                                             # not asked again
    comp.put(TextFrame(text="对了", utterance_id=2))
    await wait_for(lambda: said(comp, 2))
    assert any("现在是 20" in m for m in notes_seen(responder.histories[-1]))
    controller.receive(BotSpokeFrame(utterance_id=2, sentences=[("嗯。", 1.0)]))
    await wait_for(lambda: task.reported)
    run.cancel()
    await comp.orchestrator.shutdown()


async def test_a_turn_it_opens_itself_cut_short_by_an_error_is_closed_and_the_result_kept(controller):
    responder, thinker = FakeResponder(tools={"几点了": DELEGATE_TIME}), FakeThinker()
    comp = component(responder, thinker)
    comp.bind(controller)
    await comp.handle(TextFrame(text="几点了", utterance_id=1))
    thinker.release.set()
    await wait_for(lambda: comp.orchestrator.tasks[1].status == "done")

    async def breaks_midway(messages, info):
        yield "查到了。"
        yield "现在是"
        raise RuntimeError("model gone")
    comp.responder.agent._model = FunctionModel(stream_function=breaks_midway)
    comp.responder.agent.model = comp.responder.agent._model
    task = comp.orchestrator.tasks[1]
    await comp._turn(task.note_id, None, news=comp.orchestrator.unreported())
    assert said(comp, task.note_id) == ["查到了。", ""]        # what was said, then the end of the reply
    assert comp._playing == task.note_id
    assert not comp.orchestrator.tasks[1].reported            # not told in full: kept for the next turn
    assert comp.context.snapshot()[-1]["generated"] == "查到了。"



async def test_a_result_cut_off_while_told_stays_not_told(controller):
    """The screenshot: the result comes in, the user cuts the bot off while it tells it. The task must not
    count as told, or the next turn says "刚才跟你说了呀" about something the user never heard."""
    responder = FakeResponder(tools={"几点了": DELEGATE_TIME}, replies={NEWS: "查到了。现在是下午三点。"})
    thinker = FakeThinker()
    comp = component(responder, thinker)
    comp.bind(controller)
    await comp.handle(TextFrame(text="几点了", utterance_id=1))
    thinker.release.set()
    await wait_for(lambda: comp.orchestrator.tasks[1].status == "done")
    task = comp.orchestrator.tasks[1]
    await comp._turn(task.note_id, None, news=comp.orchestrator.unreported())
    controller.receive(BotSpokeFrame(utterance_id=task.note_id, sentences=[("查到了。", 1.0), ("现在是下午三点。", 0.2)],
                                     interrupted=True))
    await asyncio.sleep(0.05)
    assert not task.reported
    assert comp.context.snapshot()[-1]["said"].startswith("查到了。")          # only what was heard
    await comp.handle(TextFrame(text="还没好吗", utterance_id=2))
    history = responder.histories[-1]
    said_after = [p.content for m in history if isinstance(m, ModelResponse) for p in m.parts if isinstance(p, TextPart)]
    assert any("现在是 20" in m for m in notes_seen(history)) and said_after[-1].startswith("查到了。")
    await comp.orchestrator.shutdown()


async def test_silence_written_out_as_text_is_never_spoken_and_the_result_is_kept(controller):
    """A small model writes "\\no-reply" instead of calling stay_silent."""
    responder = FakeResponder(tools={"几点了": DELEGATE_TIME}, replies={NEWS: "\\no-reply"})
    thinker = FakeThinker()
    comp = component(responder, thinker)
    comp.bind(controller)
    await comp.handle(TextFrame(text="几点了", utterance_id=1))
    thinker.release.set()
    await wait_for(lambda: comp.orchestrator.tasks[1].status == "done")
    task = comp.orchestrator.tasks[1]
    await comp._turn(task.note_id, None, news=comp.orchestrator.unreported())
    assert said(comp, task.note_id) == [] and task.held and not task.reported   # held, as with stay_silent
    await comp.orchestrator.shutdown()


async def test_while_only_running_the_board_says_there_is_nothing_to_tell_yet():
    responder, thinker = FakeResponder(tools={"查一下后出师表": ("delegate", '{"instruction": "查后出师表原文"}')}), FakeThinker()
    comp = component(responder, thinker)
    await comp.handle(TextFrame(text="查一下后出师表", utterance_id=1))
    await comp.handle(TextFrame(text="出来了吗", utterance_id=2))
    assert "【正在查】（用户看不到，还没有结果）" in responder.prompts[-1]
    await comp.orchestrator.shutdown()


async def test_after_its_system_message_it_speaks_up_once_not_again_once_cut_off(controller):
    responder = FakeResponder(tools={"几点了": DELEGATE_TIME}, replies={NEWS: "查到了，现在是下午。"})
    thinker = FakeThinker()
    comp = component(responder, thinker)
    comp.bind(controller)
    run = asyncio.create_task(comp.run())
    await comp.handle(TextFrame(text="几点了", utterance_id=1))
    controller.receive(BotStoppedSpeakingFrame(utterance_id=1))
    thinker.release.set()
    await wait_for(lambda: responder.news)
    note = comp.orchestrator.tasks[1].note_id
    controller.receive(BotSpokeFrame(utterance_id=note, sentences=[("查到了，现在是下午。", 0.1)], interrupted=True))
    controller.receive(BotStoppedSpeakingFrame(utterance_id=note))
    await asyncio.sleep(0.1)
    assert len(responder.news) == 1                       # not said again on its own in that turn
    assert not comp.orchestrator.tasks[1].reported        # it goes with the user's next turn
    run.cancel()
    await comp.orchestrator.shutdown()

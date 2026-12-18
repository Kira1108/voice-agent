"""STFR: slow thinker, fast responder.

    user ⇄ Responder ── delegate / cancel_task ──► Orchestrator ──► Thinker × N
              ▲                                                               │
              └──────────────────── task finished (into the component queue) ─┘

Responder  the front agent: talks to the user right away, never does slow work itself. It hands slow work to
           the orchestrator with a self-contained text instruction and gets a task id back immediately.
Orchestrator  not an LLM: the table of Tasks, starts / cancels thinker jobs, calls back when one finishes.
Thinker    the back agent: one instruction + the conversation so far in, one result out. Has its own tools
           (THINKER_TOOLS: the time, web search and fetch).
Task       one delegated job: instruction, status, result, and whether the user has been told about it.

Every word the user hears comes from the responder; the thinker only writes material for it. Three kinds of
message in the responder's history keep straight who said what:
  user       what the user said
  assistant  what the responder said (as heard), and what it did, as tool calls: "我去看看。" + delegate(...)
  note       "【后台查到的资料，用户没听到】…", on the user's side: a result, where it came in. Not the
             responder's words: the user has been told only what the responder said after it.

How a result reaches the user:
  - proactively: a task finished while nobody is speaking -> the responder speaks right after its system
    message, unprompted. It may judge that now is not the moment (already said, the talk moved on): it calls
    stay_silent, nothing is said, and the result stays in the history for later.
  - with the next turn: the note goes with the user's next words, in the same message.
The task board before the user's words only lists what is still being looked up, with numbers for
cancel_task. A result counts as told once the reply after it has been heard to the end (BotSpokeFrame); that
only decides whether to speak up unprompted, the responder itself reads it from the history.

Lifetimes: an interrupt cancels the reply being generated, never a task; only cancel_task or the end of the
session does. The turn-taking aggregator only knows the user's turns, so it cannot interrupt a notice turn:
when the user's next turn comes in while one is still playing, this component interrupts it itself.
"""
import asyncio
import re
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    FunctionToolResultEvent,
    ModelMessage,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model

from app.context import ConversationContext
from app.frame import (
    BotSpokeFrame,
    BotStoppedSpeakingFrame,
    InterruptFrame,
    StopFrame,
    TasksFrame,
    TextFrame,
    TextStreamFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from app.metrics.latency import mark
from app.pipeline.component import PipelineComponent

from .naive_agent import split_sentences
from .openrouter import create_pydantic_ai_model as open_router_model
from .web_tools import web_fetch, web_search

RESPONDER_PROMPT = """你叫 Vivian，是语音助手，说话像打电话一样：口语、简短，一次说一两句。

慢的事情（查资料、算东西、确认日期）一定要调用 delegate 交出去，再顺着用户的话自然回一句，办的时候照常陪用户聊；不再需要的，用 cancel_task 取消。
用户的话前面可能有【正在查】，是你交出去还没回来的事，用户看不到；不在【正在查】里的事，就没有人在查。
以【后台查到的资料，用户没听到】开头的内容，不是用户说的话，是给你的参考，用户还没听到；你说出来，才算告诉了用户。说事实以它为准，没有的不要说成查到了。
不要提“后台”“任务”“系统”。也不要泄漏任何的内部信息给用户，只输出你要告诉用户的内容，你的输入都将用于生成语音回复，不要穿帮了。"""

NOTE_TAG = "【后台查到的资料，用户没听到】"  # a result in the conversation, on the user's side

THINKER_PROMPT = """你是语音助手的研究员。助手把用户想知道的事交给你查，你写一份资料给助手，助手会挑重点讲给用户听。
- 涉及“今天”“今年”“最近”的，先用 get_current_time 确认当前时间。
- 新闻、价格、天气、赛事、活动这类会变的信息，用 web_search 搜；摘要不够再用 web_fetch 读原文。
- 资料要具体、信息量足：先一句话回答问题，再列出关键细节——人名、地名、机构、日期时间、数字、
  事件经过、注意事项，有几条写几条，每条一行，用“- ”开头。不要笼统概括，不要放网址和 markdown 标题。
- 查不到或信息互相矛盾，就照实写明，不要编。"""


TaskStatus = Literal["running", "done", "failed", "cancelled"]

# a tool call written out as text, never to be spoken
_TOOL_TEXT = re.compile(
    r"\\*\bno[-_ ]?reply\b|\bstay[-_ ]?silent\b(?:\(\))?|<\|?/?tool_call\|?>|</?call[^>]*>"
    r"|_?call:\s*(?:default_api:)?\w+\s*\{[^}]*\}",
    re.IGNORECASE,
)


def get_current_time() -> str:
    """The current local date, weekday and time."""
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S ") + "星期" + "一二三四五六日"[now.weekday()]


THINKER_TOOLS = (get_current_time, web_search, web_fetch)


# ---------------------------------------------------------------- task + orchestrator

class TaskLimitError(RuntimeError):
    """Too many tasks running: the responder is told, and can wait or cancel one."""


@dataclass
class Task:
    id: int
    instruction: str
    status: TaskStatus = "running"
    result: str | None = None
    error: str | None = None
    reported: bool = False  # the user has been told how it ended (or it was cancelled on purpose)
    started: float = field(default_factory=time.time)
    finished: float | None = None
    steps: list[dict] = field(default_factory=list)  # the thinker's tool calls, for display
    turn_id: int | None = None  # the turn it was handed off in: what the responder told the user then
    held: bool = False          # the responder chose not to bring it up on its own: wait for the next turn
    note_id: int | None = None  # the note turn holding its result in the conversation
    job: asyncio.Task | None = field(default=None, repr=False)

    def snapshot(self) -> dict:
        return {
            "id": self.id, "instruction": self.instruction, "status": self.status,
            "result": self.result, "error": self.error, "reported": self.reported,
            "started": self.started, "finished": self.finished, "steps": [dict(s) for s in self.steps],
        }

    def describe(self) -> str:
        line = f"#{self.id}「{self.instruction}」"
        if self.status == "running":
            return f"{line} 正在查，已 {time.time() - self.started:.0f} 秒"
        if self.status == "done":
            return f"{line} 查到：{self.result}"
        if self.status == "failed":
            return f"{line} 失败：{self.error}"
        return f"{line} 已取消"


class Orchestrator:
    """The tasks of one session. Starts a thinker job per task; `on_finished` is called when one is done or
    failed (not when cancelled: whoever cancelled it knows); `on_change` on any change, steps included."""

    def __init__(self, thinker: "Thinker", max_tasks: int = 5,
                 on_finished: Callable[[Task], None] | None = None,
                 on_change: Callable[[], None] | None = None):
        self.thinker = thinker
        self.max_tasks = max_tasks
        self.on_finished = on_finished
        self.on_change = on_change
        self.tasks: dict[int, Task] = {}
        self._next_id = 1

    def changed(self):
        if self.on_change:
            self.on_change()

    def snapshot(self) -> list[dict]:
        return [t.snapshot() for t in self.tasks.values()]

    def running(self) -> list[Task]:
        return [t for t in self.tasks.values() if t.status == "running"]

    def unreported(self) -> list[Task]:
        return [t for t in self.tasks.values() if t.status in ("done", "failed") and not t.reported]

    def delegate(self, instruction: str, transcript: str, turn_id: int | None = None) -> Task:
        if len(self.running()) >= self.max_tasks:
            raise TaskLimitError(f"已有 {self.max_tasks} 个任务在进行，先等一等或取消一个")
        task = Task(id=self._next_id, instruction=instruction, turn_id=turn_id)
        self._next_id += 1
        self.tasks[task.id] = task
        task.job = asyncio.create_task(self._run(task, transcript))
        self.changed()
        return task

    async def _run(self, task: Task, transcript: str):
        def on_step(call_id: str, tool: str, args: dict | None):
            if args is not None:
                task.steps.append({"id": call_id, "tool": tool, "args": args, "done": False, "ts": time.time()})
            else:
                for step in task.steps:
                    if step["id"] == call_id:
                        step["done"] = True
            self.changed()

        try:
            task.result = await self.thinker.run(task.instruction, transcript, on_step=on_step)
            task.status = "done"
        except asyncio.CancelledError:
            return  # cancel() already set the status
        except Exception as e:
            task.status, task.error = "failed", str(e) or type(e).__name__
        task.finished = time.time()
        self.changed()
        if self.on_finished:
            self.on_finished(task)

    def cancel(self, task_id: int) -> Task | None:
        task = self.tasks.get(task_id)
        if task is None or task.status != "running":
            return task
        task.status, task.reported, task.finished = "cancelled", True, time.time()
        if task.job:
            task.job.cancel()
        self.changed()
        return task

    async def shutdown(self):
        jobs = [t.job for t in self.running() if t.job]
        for task in self.running():
            self.cancel(task.id)
        await asyncio.gather(*jobs, return_exceptions=True)

    def board(self) -> str:
        """Before the user's words: what is still being looked up, with numbers for cancel_task. Results are not
        here: they are notes in the history, where they came in."""
        running = self.running()
        if not running:
            return ""
        lines = ["【正在查】（用户看不到，还没有结果）"] + [f"- #{t.id} {t.instruction}" for t in running]
        return "\n".join(lines) + "\n【用户】\n"


# ---------------------------------------------------------------- the two agents

class Thinker:
    """The back agent. `tools`: plain functions it may call (default: THINKER_TOOLS)."""

    def __init__(self, model: Model | None = None, system_prompt: str = THINKER_PROMPT,
                 tools: Sequence[Callable] = THINKER_TOOLS):
        self.agent = Agent(model=model or open_router_model(), instructions=system_prompt, tools=list(tools))

    async def run(self, instruction: str, transcript: str,
                  on_step: Callable[[str, str, dict | None], None] | None = None) -> str:
        """on_step(call_id, tool, args) when a tool is called, on_step(call_id, tool, None) when it returns."""
        prompt = f"对话记录：\n{transcript or '（还没有对话）'}\n\n要做的事：{instruction}"
        async with self.agent.iter(prompt) as run:
            async for node in run:
                if not on_step:
                    continue
                if Agent.is_call_tools_node(node):
                    for part in node.model_response.parts:
                        if isinstance(part, ToolCallPart):
                            on_step(part.tool_call_id, part.tool_name, part.args_as_dict())
                elif Agent.is_model_request_node(node):
                    for part in node.request.parts:
                        if isinstance(part, ToolReturnPart):
                            on_step(part.tool_call_id, part.tool_name, None)
        return run.result.output.strip()


@dataclass
class TurnDeps:
    """One responder run: the transcript (for the thinker of a task handed off), the turn, and what the
    responder did in it, which the component writes into the conversation history afterwards."""
    transcript: str
    turn_id: int | None = None
    actions: list[tuple[str, dict, str]] = field(default_factory=list)  # (tool, args, result)
    silent: bool = False  # stay_silent was called


class Responder:
    """The front agent: streams what to say; its tools act on the orchestrator."""

    def __init__(self, model: Model | None = None, system_prompt: str = RESPONDER_PROMPT):
        self.orchestrator: Orchestrator | None = None  # set by the component
        self.agent = Agent(model=model or open_router_model(), instructions=system_prompt, deps_type=TurnDeps)

        # async tools: pydantic-ai runs sync ones in a worker thread, where no task can be started
        @self.agent.tool
        async def delegate(ctx: RunContext[TurnDeps], instruction: str) -> str:
            """Hand slow work to the background: `instruction` must be understandable on its own."""
            try:
                task = self.orchestrator.delegate(instruction, ctx.deps.transcript, ctx.deps.turn_id)
                result = f"已交给后台，任务 #{task.id}"
            except TaskLimitError as e:
                result = str(e)
            ctx.deps.actions.append(("delegate", {"instruction": instruction}, result))
            return result

        @self.agent.tool
        async def cancel_task(ctx: RunContext[TurnDeps], task_id: int) -> str:
            """Cancel a background task."""
            task = self.orchestrator.cancel(task_id)
            result = task.describe() if task else f"没有任务 #{task_id}"
            ctx.deps.actions.append(("cancel_task", {"task_id": task_id}, result))
            return result

        @self.agent.tool
        async def stay_silent(ctx: RunContext[TurnDeps]) -> str:
            """Only right after 后台查到的资料, when the user has not said anything: call it if now is not
            the moment to bring it up (you said it already, or the talk has moved on). Nothing is said."""
            ctx.deps.silent = True
            return "好的，先不说，结果留着"

    async def stream(self, prompt: str, history: list[ModelMessage], deps: TurnDeps) -> AsyncIterator[str]:
        """Text deltas of the reply. One utterance per turn: once something has been said, a tool call ends the
        turn when the tool has run, so the model does not go on with a second take ("我查一下。" + delegate +
        "我已经在查了。"). A tool called before saying anything may still be followed by what it has to say."""
        said = False
        async with self.agent.run_stream_events(prompt, message_history=history or None, deps=deps) as events:
            async for event in events:
                if deps.silent:
                    return  # stay_silent: the turn ends here, whatever the model would add after it
                if isinstance(event, FunctionToolResultEvent) and said:
                    return  # the tool ran; what follows would only say it again
                if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                    delta = event.part.content
                elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                    delta = event.delta.content_delta
                else:
                    continue
                if delta.strip():
                    said = True
                yield delta


# ---------------------------------------------------------------- the component

@dataclass
class _Report:
    """Queued for the component itself: see whether a result can be told now."""


class STFRComponent(PipelineComponent):
    """TextFrame in, TextStreamFrame out, like NaiveAgentComponent; the slow work happens in thinker tasks."""

    control_frames = (StopFrame, InterruptFrame, UserStartedSpeakingFrame, UserStoppedSpeakingFrame,
                      BotStoppedSpeakingFrame, BotSpokeFrame)

    def __init__(self,
            model: Model | None = None,
            thinker_model: Model | None = None,
            *,
            max_tasks: int = 5,
            thinker_tools: Sequence[Callable] = THINKER_TOOLS,
            responder: Responder | None = None,
            thinker: Thinker | None = None,
            context: ConversationContext | None = None,
            controller=None,
            downstream=None,
        ):
        self.context = context or ConversationContext()  # before super().__init__, which may bind
        super().__init__(controller, downstream)
        self.responder = responder or Responder(model=model)
        self.orchestrator = Orchestrator(
            thinker or Thinker(model=thinker_model, tools=thinker_tools),
            max_tasks=max_tasks,
            on_finished=self._on_task_finished,
            on_change=self._publish_tasks,
        )
        self.responder.orchestrator = self.orchestrator
        self._user_speaking = False
        self._playing: int | None = None  # utterance id of a reply of ours not played to the end yet
        self._turn_id: int | None = None  # utterance id of the turn being handled
        self._notice_id = 0  # notice turns count down: -1, -2, ...
        self._notice_cut = asyncio.Event()
        self._telling: dict[int | None, list[Task]] = {}  # reply -> results it tells, once it has been heard

    def bind(self, controller):
        super().bind(controller)
        self.context.bind(controller)

    # ---- events

    def _publish_tasks(self):
        if self.controller is not None:
            self.controller.receive(TasksFrame(tasks=self.orchestrator.snapshot()))

    def _on_task_finished(self, task: Task):
        self.logger.info(f"task {task.describe()}")
        # into the conversation now, where it came in, on the user's side and tagged: not what the bot said
        self._notice_id -= 1
        task.note_id = self._notice_id
        found = task.result if task.status == "done" else f"没查到（{task.error}）"
        self.context.add_note(task.note_id, f"{NOTE_TAG}{task.instruction}：\n{found}")
        self.put(_Report())

    async def on_control(self, frame):
        if isinstance(frame, UserStartedSpeakingFrame):
            self._user_speaking = True
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_speaking = False
            if frame.utterance_id is None:
                self.put(_Report())  # a false start: nobody will speak after all
        elif isinstance(frame, BotSpokeFrame):
            # a result is told once the reply telling it has been heard to the end; cut off, it stays on the
            # board as not told yet (what was heard of it is in the history, and the responder goes on from it)
            told = self._telling.pop(frame.utterance_id, [])
            if told and not frame.interrupted:
                for task in told:
                    task.reported = True
                self.orchestrator.changed()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            if frame.utterance_id == self._playing:
                self._playing = None
                self.put(_Report())
        else:
            await super().on_control(frame)

    def interrupt(self, frame: InterruptFrame):
        uid = frame.utterance_id
        if uid is not None and uid < 0 and uid != self._turn_id:
            # we cut our own notice turn for the user's next one: only its playback goes, not this turn
            if self._playing == uid:
                self._playing = None
            self._notice_cut.set()
            return
        self._playing = None
        super().interrupt(frame)

    async def cleanup(self):
        await self.orchestrator.shutdown()

    # ---- turns

    async def handle(self, frame):
        if isinstance(frame, _Report):
            news = [t for t in self.orchestrator.unreported() if not t.held]
            last = self.context.turns[-1] if self.context.turns else None
            # only right after its note, and once: once the user has spoken, or it has spoken there
            # already (cut off), the result goes with the user's next turn
            if (news and not self._user_speaking and self._playing is None and last is not None
                    and last.user is None and last.generated is None
                    and last.utterance_id in {t.note_id for t in news}):
                await self._turn(last.utterance_id, None, news=news)
            return
        if not isinstance(frame, TextFrame) or not frame.text.strip():
            return
        if self._playing is not None and self._playing < 0:
            await self._cut_notice(self._playing)
        await self._turn(frame.utterance_id, frame.text, frame)

    async def _cut_notice(self, uid: int):
        self.logger.info(f"[#{uid}] user spoke over the notice: interrupting it")
        self._notice_cut.clear()
        self.controller.receive(InterruptFrame(utterance_id=uid))
        try:
            await asyncio.wait_for(self._notice_cut.wait(), timeout=0.5)  # flushed before the new reply
        except asyncio.TimeoutError:
            pass

    def _transcript(self) -> str:
        lines = []
        for turn in self.context.snapshot():
            if turn["user"] is not None:
                lines.append(f"用户：{turn['user']}")
            if turn["note"] is not None:
                lines.append(turn["note"])
            if turn["said"]:
                lines.append(f"助手：{turn['said']}")
        return "\n".join(lines)

    async def _turn(self, uid: int, text: str | None, frame: TextFrame | None = None, news: list[Task] | None = None):
        """One responder turn: the user's (`text`), or one it speaks in unprompted, right after the system
        note of a result (`news`, the note turn `uid`)."""
        tag = f"[#{uid}]"
        self._turn_id = uid
        started = time.perf_counter()
        if news:
            seen = news  # its prompt is the note of the result: it goes on from there
        else:
            self.context.add_user(uid, text)
            seen = self.orchestrator.unreported()  # told with this reply, if it gets to the end
        prompt, history = self.context.prompt_and_history(uid)
        prompt = self.orchestrator.board() + prompt
        deps = TurnDeps(transcript=self._transcript(), turn_id=uid)
        buffer, generated, spoken, is_first = "", "", "", True
        failed = False
        try:
            async for delta in self.responder.stream(prompt, history, deps):
                buffer += delta
                generated += delta
                sentence, buffer = split_sentences(buffer)
                sentence = self._unmark(sentence)
                if sentence.strip():
                    self._push(sentence, uid, frame, started, is_first=is_first)
                    spoken += sentence
                    is_first = False
            buffer = self._unmark(buffer)
            if buffer.strip():
                self._push(buffer.strip(), uid, frame, started, is_first=is_first)
                is_first = False
        except Exception as e:
            self.logger.error(f"{tag} responder error: {e}")
            failed = True
            if frame is None:
                if is_first:
                    return  # nobody asked, nothing said: the result stays in the history, not told
                generated = spoken  # cut short: close what was said, the result is not told yet
            else:
                apology = "不好意思，我这边出了点问题。"
                self._push(apology, uid, frame, started, is_first=is_first)
                generated = spoken + apology
                is_first = False
        finally:
            self._turn_id = None
            # what it did happened, even if the reply was cut off: the next turn must know
            for tool, args, result in deps.actions:
                self.context.add_action(uid, tool, args, result)
        # nothing said: it chose silence, or wrote it out instead of calling stay_silent ("\\no-reply")
        if news and is_first:
            for task in news:
                task.held = True
            self.logger.info(f"{tag} responder holds {len(news)} result(s) for later")
            return
        if not is_first:
            self._push("", uid, frame, started, is_end=True)
            self._playing = uid
            if seen and not failed:
                self._telling[uid] = seen  # before any await: the transport reports once it has played
        generated = self._unmark(generated)
        self.context.set_generated(uid, generated.strip())
        said = text if text is not None else "（主动开口）"
        self.logger.info(f"{tag} responder {time.perf_counter() - started:.2f}s: {said!r} -> {generated.strip()!r}")

    def _unmark(self, text: str) -> str:
        """Remove what is not to be said: history markers models copy into replies, and tool calls a small
        model writes out as text instead of calling them ("\\no-reply", "stay_silent", <|tool_call>...)."""
        return _TOOL_TEXT.sub("", self.context.strip_markers(text))

    def _push(self, text: str, uid: int, frame: TextFrame | None, started: float,
              is_first: bool = False, is_end: bool = False):
        if is_first and frame is not None:
            mark(self.controller, uid, "llm_first")
        if is_first:
            self.logger.info(f"[#{uid}] responder +{time.perf_counter() - started:.2f}s: {text!r}")
        self.push(TextStreamFrame(
            text=text,
            utterance_id=uid,
            origin_ts=frame.origin_ts if frame else time.time(),
            is_first=is_first,
            is_end=is_end,
        ))

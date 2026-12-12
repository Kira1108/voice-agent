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

Every word the user hears comes from the responder; the thinker only writes material for it. The
responder's own story stays whole in the conversation history: what it did there goes in as tool calls,
not text. A turn where it handed something off reads "我帮你查一下……" + delegate(instruction) -> task #n.

How a result reaches the user:
  - proactively: a task finished while nobody is speaking -> a turn the responder opens itself. There is no
    user message: the history ends with a show_task call of its own and the result, as if it had just
    checked, and it carries on from what it told the user when it handed the task off. It may also judge
    that now is not the moment (the conversation moved on): it calls stay_silent, nothing is said, and the
    result waits on the board for the next turn.
  - with the next turn: every responder prompt starts with the task board (what is being looked up, results
    not told yet, the last results told for follow-up questions), each with what the responder said when it
    handed it off, so a result that came in while someone was speaking goes out with the next reply.
The responder must sound like it looked things up itself: the board is labelled 【资料】, and the prompt
forbids talking about tasks or a background.
A result counts as reported once a reply that saw it has been generated to the end (an interrupted one
leaves it on the board).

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

RESPONDER_PROMPT = """你叫 Vivian，是一个语音助手。你说的每个字都会被直接念给用户听。
- 用口语短句说话，不要列表、markdown、表情符号，用和用户相同的语言。平时一两句就够。
- 你自己不查资料、不做计算。需要事实、日期时间、查询、计算或多步推理时，调用 delegate 交出去，
  指令要写清楚、能单独看懂，照用户的原意写，不要自己补日期、数字这类事实；
  然后用一句话告诉用户你去查了，不要编答案。
- 每个新的需求都要单独调用一次 delegate，正在查的事不会顺带处理新需求。
  没有调用 delegate，就不能说“我帮你查”“我去算”。
- 用户问进度时，看【资料】里“正在查”“刚查到”的内容回答；用户说不要了，用 cancel_task 取消。
- 每一轮只开口一次：要调用工具，就先调用，再说一句话；不要在工具前后各说一遍。
- 用户的话前面可能有【资料】，是系统给你的，用户看不到：
  - “刚查到”的，合适的时候告诉用户，就像你自己查到的一样，接着你当时跟用户说的那句话往下说。
    挑用户最关心的具体信息说：人名、地名、时间、数字、事件，不要只给笼统的结论，三四句说完主要的。
  - “已经告诉过用户”的，用户追问细节时用它回答；资料里没有的，再 delegate。
  - 永远不要提“后台”“任务”“资料”“系统”，也不要说“有结果了”这种话。
- 只有【资料】里写着的才能当作查到的结果说出来，绝对不要凭自己的记忆说“查到了”。
  用户问“查到了吗”，而【资料】里既没有结果、也没有“正在查”的事，就说还没查，然后马上 delegate。
- 有时用户没有再说话，而你刚用 show_task 看到之前交出去的事有了结果：这是你自己要开口的一轮。
  先看对话现在聊到哪了、你交出去时是怎么跟用户说的，然后接着那句话自然地往下说，
  三四句口语把主要信息讲完，细节等用户问，不要从头复述资料，也不要说“有结果了”。
  如果用户已经在聊别的、现在插话不合适，就调用 stay_silent，什么都别说，这个结果会留到合适的时候。"""

THINKER_PROMPT = """你是语音助手的研究员。助手把用户想知道的事交给你查，你写一份资料给助手，助手会挑重点讲给用户听。
- 涉及“今天”“今年”“最近”的，先用 get_current_time 确认当前时间。
- 新闻、价格、天气、赛事、活动这类会变的信息，用 web_search 搜；摘要不够再用 web_fetch 读原文。
- 资料要具体、信息量足：先一句话回答问题，再列出关键细节——人名、地名、机构、日期时间、数字、
  事件经过、注意事项，有几条写几条，每条一行，用“- ”开头。不要笼统概括，不要放网址和 markdown 标题。
- 查不到或信息互相矛盾，就照实写明，不要编。"""

# the responder promised to look something up: if it did not delegate, the component does it for it
PROMISE = re.compile(r"(帮你|给你|我来|我去|我再|这就|马上)\S{0,2}(查|看|搜|找|算|问)|(查|搜|看|找)(一下|一查|查|看)|稍等|等我")
AUTO_INSTRUCTION = "用户刚才说：“{text}”。结合对话记录弄清楚用户想知道什么，然后去查。"
KEEP_REPORTED = 3  # results already told, kept on the board for follow-up questions

TaskStatus = Literal["running", "done", "failed", "cancelled"]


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

    def board(self, promised: Callable[[int | None], str] = lambda turn_id: "") -> str:
        """What the responder is shown before the user's words (never by these names, see the prompt): what is
        being looked up, results not told yet, and the last results told, for follow-up questions.
        `promised(turn_id)`: what the responder told the user when it handed a task off."""
        running, unreported = self.running(), self.unreported()
        told = [t for t in self.tasks.values() if t.status == "done" and t.reported][-KEEP_REPORTED:]
        if not running and not unreported and not told:
            return ""

        def said(t: Task) -> str:
            text = promised(t.turn_id)
            return f"（你当时跟用户说：“{text}”）" if text else ""

        lines = ["【资料】（用户看不到）"]
        if running:
            lines += ["正在查："] + [f"- {t.instruction}{said(t)}" for t in running]
        if unreported:
            lines.append("刚查到、还没告诉用户：")
            for t in unreported:
                found = t.result if t.status == "done" else f"没查到（{t.error}）"
                lines.append(f"◆ 用户想知道：{t.instruction}{said(t)}\n{found}")
        if told:
            lines.append("已经告诉过用户（追问时用）：")
            lines += [f"◆ {t.instruction}\n{t.result}" for t in told]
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
            """Only in a turn you opened yourself to bring up a result: do not speak now (the conversation
            has moved on); the result is kept for a better moment."""
            ctx.deps.silent = True
            return "好的，先不说，结果留着"

    async def stream(self, prompt: str | None, history: list[ModelMessage], deps: TurnDeps) -> AsyncIterator[str]:
        """Text deltas of the reply. One utterance per turn: once something has been said, a tool call ends the
        turn when the tool has run, so the model does not go on with a second take ("我查一下。" + delegate +
        "我已经在查了。"). A tool called before saying anything may still be followed by what it has to say."""
        said = False
        # prompt None: a turn the responder opens itself, the history ends with what it just looked up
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
                      BotStoppedSpeakingFrame)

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

    def bind(self, controller):
        super().bind(controller)
        self.context.bind(controller)

    # ---- events

    def _publish_tasks(self):
        if self.controller is not None:
            self.controller.receive(TasksFrame(tasks=self.orchestrator.snapshot()))

    def _on_task_finished(self, task: Task):
        self.logger.info(f"task {task.describe()}")
        self.put(_Report())

    async def on_control(self, frame):
        if isinstance(frame, UserStartedSpeakingFrame):
            self._user_speaking = True
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_speaking = False
            if frame.utterance_id is None:
                self.put(_Report())  # a false start: nobody will speak after all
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
            if news and not self._user_speaking and self._playing is None:
                self._notice_id -= 1
                await self._turn(self._notice_id, None, news=news)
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
            if turn["said"]:
                lines.append(f"助手：{turn['said']}")
        return "\n".join(lines)

    def _promised(self, turn_id: int | None) -> str:
        """What the responder told the user in the turn it handed a task off in, as heard."""
        for turn in self.context.snapshot():
            if turn["utterance_id"] == turn_id:
                return turn["said"] or ""
        return ""

    def _news(self, task: Task) -> str:
        """The result of a task, as the responder's own show_task returns it in a turn it opens itself."""
        said = self._promised(task.turn_id)
        head = f"#{task.id}「{task.instruction}」" + (f"（你交出去时跟用户说的是：“{said}”）" if said else "")
        if task.status == "done":
            return f"{head} 查到：\n{task.result}"
        return f"{head} 没查到：{task.error}"

    async def _turn(self, uid: int, text: str | None, frame: TextFrame | None = None, news: list[Task] | None = None):
        """One responder turn: the user's (`text`), or one it opens itself to bring up `news`."""
        tag = f"[#{uid}]"
        self._turn_id = uid
        started = time.perf_counter()
        if news:
            # it checks the results itself, then speaks: no user message, nothing for a model to copy
            self.context.add_notice(uid, [("show_task", {"task_id": t.id}, self._news(t)) for t in news])
            seen = news
        else:
            self.context.add_user(uid, text)
            seen = self.orchestrator.unreported()  # told with this reply, if it gets to the end
        prompt, history = self.context.prompt_and_history(uid)
        if prompt is not None:
            prompt = self.orchestrator.board(self._promised) + prompt
        tasks_before = len(self.orchestrator.tasks)
        deps = TurnDeps(transcript=self._transcript(), turn_id=uid)
        buffer, generated, is_first = "", "", True
        try:
            async for delta in self.responder.stream(prompt, history, deps):
                buffer += delta
                generated += delta
                sentence, buffer = split_sentences(buffer)
                sentence = self._unmark(sentence)
                if sentence.strip():
                    self._push(sentence, uid, frame, started, is_first=is_first)
                    is_first = False
            buffer = self._unmark(buffer)
            if buffer.strip():
                self._push(buffer.strip(), uid, frame, started, is_first=is_first)
                is_first = False
        except Exception as e:
            self.logger.error(f"{tag} responder error: {e}")
            if frame is None:
                self.context.drop(uid)
                return  # a turn nobody asked for: say nothing, the result stays on the board
            generated = "不好意思，我这边出了点问题。"
            self._push(generated, uid, frame, started, is_first=is_first)
            is_first = False
        finally:
            self._turn_id = None
            # what it did happened, even if the reply was cut off: the next turn must know
            for tool, args, result in deps.actions:
                self.context.add_action(uid, tool, args, result)
        if news and deps.silent and is_first:
            self.context.drop(uid)
            for task in news:
                task.held = True
            self.logger.info(f"{tag} responder holds {len(news)} result(s) for later")
            return
        if not is_first:
            self._push("", uid, frame, started, is_end=True)
            self._playing = uid
        self._keep_promise(tag, uid, text, generated, frame, delegated=len(self.orchestrator.tasks) > tasks_before)
        for task in seen:
            task.reported = True
        if seen:
            self.orchestrator.changed()
        generated = self._unmark(generated)
        self.context.set_generated(uid, generated.strip())
        said = text if text is not None else "（主动开口）"
        self.logger.info(f"{tag} responder {time.perf_counter() - started:.2f}s: {said!r} -> {generated.strip()!r}")

    def _keep_promise(self, tag: str, uid: int, text: str | None, generated: str, frame: TextFrame | None,
                      delegated: bool):
        """The responder said it would look something up but called no tool, and nothing is being looked up:
        delegate the user's words, so what it promised does happen (models skip the tool call now and then).
        Written into the history as if it had called delegate itself, so it knows what it handed off."""
        if frame is None or delegated or self.orchestrator.running() or not PROMISE.search(generated):
            return
        instruction = AUTO_INSTRUCTION.format(text=text)
        try:
            task = self.orchestrator.delegate(instruction, self._transcript(), uid)
        except TaskLimitError:
            return
        self.context.add_action(uid, "delegate", {"instruction": instruction}, f"已交给后台，任务 #{task.id}")
        self.logger.warning(f"{tag} responder promised without delegating: task #{task.id} started for it")

    def _unmark(self, text: str) -> str:
        """Remove history markers models copy into replies (the interrupted marker and look-alikes)."""
        return self.context.strip_markers(text)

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

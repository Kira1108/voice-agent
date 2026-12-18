"""The conversation as the user experienced it: what they said, and what of each bot reply they actually heard.

An LLM agent left to itself remembers every reply it generated, including the parts that were never played
because the user cut the bot off. Here the history is kept apart from the LLM and filled from two sides:

    user turn     added when the turn reaches the LLM (NaiveAgentComponent), in pipeline order
    bot reply     the generated text is kept as provisional; the transport then reports what was played
                  (BotSpokeFrame, through the controller) and that replaces it. Without such a report the
                  provisional text is used, i.e. the old behaviour.

The LLM only reads it, as pydantic-ai messages (`prompt_and_history`).

Rules:
  - an interrupted reply keeps only the sentences heard to the end (`partial="cut"` also keeps the start of
    the sentence that was cut, by the fraction played), followed by `interrupted_marker`; a TTS chunk holding
    several sentences is split, assuming audio proportional to characters
  - a reply nothing of which was heard leaves no assistant message; the user turns around it are merged into
    one user message (chat templates such as Gemma's expect user and assistant to alternate)
  - a user turn that starts with the previous, unanswered user turn replaces it: turn-taking re-opened that
    turn and merged the new speech onto it (BargeInAggregator, cut off while thinking)
  - at most `max_turns` turns are kept

Besides what was said, a turn can carry what the bot did (STFRComponent): `actions` it took after speaking
(handing a task to the background, cancelling one), as tool calls and their results, the model's own format
for things done rather than said. And something can come in that nobody said: a `note` turn (the result of a
background task, tagged as such), kept where it arrived, on the user's side of the conversation like what the
user says (every chat template knows that role). It is not the bot's: what the user has been told of it is
only what the bot said after it. The bot may speak in that turn, unprompted.
"""
from dataclasses import dataclass, field
import re

from loguru import logger as _logger
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from app.frame import BotSpokeFrame, ConversationFrame
from app.frame.base import _join_text

logger = _logger.bind(component="Context")

FULLY_HEARD = 0.999  # float slack: a sentence played to its last chunk
# reading speed, for a reply whose audio does not say which text it is (VolTTS2): what was heard of it is
# estimated from the seconds played; an estimate, off by a few characters, then cut to whole sentences
CHARS_PER_SEC = 4.5
# the estimate keeps whole clauses, not whole sentences: a long sentence would otherwise drop everything
_CLAUSE = re.compile(r"[^，,、；;：:。！？!?\n]*[，,、；;：:。！？!?\n]+[”’」』）)】\]》\"']*|[^，,、；;：:。！？!?\n]+$")


def heard_by_time(text: str, played_secs: float, chars_per_sec: float = CHARS_PER_SEC) -> str:
    """What of `text` fits in `played_secs` of speech: the whole clauses read within that time."""
    budget, heard = played_secs * chars_per_sec, ""
    for clause in _CLAUSE.findall(text):
        if len(heard) + len(clause) > budget:
            break
        heard += clause
    return heard.strip()

# history markers in brackets, as models copy them into replies: whatever the marker is configured to now,
# they also come up with the old wording or their own (（被打断）, (被打断了), （用户没说话）, (interrupted))
_MARKER_LIKE = re.compile(r"\s*[（(]\s*(?:被打断了?|打断了?|用户没说话|interrupted)\s*[）)]", re.IGNORECASE)


def strip_markers(text: str, *markers: str) -> str:
    """Remove history markers a model copied into its reply: the given ones, and bracketed look-alikes.
    Never spoken nor remembered: a reply that repeats them teaches the next turn to repeat them too."""
    for marker in markers:
        if marker:
            text = text.replace(marker, "")
    return _MARKER_LIKE.sub("", text)
# a sentence: up to an end mark, with the closing quotes / brackets that follow it
# a '.' between letters or digits ("3.14", "example.com") does not end a sentence
_SENTENCE = re.compile(
    r"(?:[^。！？!?.\n]|\.(?=[A-Za-z0-9]))*"
    r"(?:[。！？!?\n]|\.(?![A-Za-z0-9]))+[”’」』）)】\]》\"']*"
    r"|(?:[^。！？!?.\n]|\.(?=[A-Za-z0-9]))+$"
)


def split_sentences(text: str) -> list[str]:
    """'从前有座山。山里有座庙' -> ['从前有座山。', '山里有座庙']; joining the pieces gives the text back."""
    return [s for s in _SENTENCE.findall(text) if s] or [text]


@dataclass
class Action:
    """Something the bot did in a turn, through one of its tools: kept as a tool call and its result."""
    tool: str
    args: dict
    result: str
    call_id: str

    def call(self) -> ToolCallPart:
        return ToolCallPart(self.tool, self.args, self.call_id)

    def returned(self) -> ToolReturnPart:
        return ToolReturnPart(self.tool, self.result, self.call_id)


@dataclass
class ContextTurn:
    """
    一个对话轮次 (turn)：
    1. user：用户说的话。LLM 组件收到 TextFrame 时调用 add_user 写入（何时成为一轮由 aggregator 决定）；
       思考中被打断、重新打开的一轮会替换上一轮。None 表示这是 note 轮。
    2. generated：LLM 生成完的全文（仅展示用），生成完时写入，同时 assistant 先临时等于它；
       生成途中被打断则不写。
    3. assistant / reported：transport 报告播放结果后，assistant 改为用户实际听到的部分，reported 置 True。
       VolTTS2 不知道播的是哪段文字：播完保留全文，被打断按播放秒数估算。
    4. interrupted：这一轮回复是否被打断。
    5. actions：这一轮说完话之后，bot 通过工具做的事（委派、取消任务），历史里排在回复文字之后。
    6. note：后台任务的结果（带标签），没人说的话；历史里当作用户一侧的消息，与前后未回应的用户话合并。

    answered：assistant 非空，即下一轮的历史里有这条 bot 消息（临时的生成内容或实际听到的部分）。
    """

    
    utterance_id: int | None
    user: str | None              # None: a note turn, nobody said anything (the bot may speak after it)
    assistant: str | None = None  # what the bot said: provisional (generated) until the transport reports
    reported: bool = False        # assistant is what the transport says was heard
    interrupted: bool = False
    generated: str | None = None  # the whole reply the LLM generated, heard or not (for display)
    actions: list[Action] = field(default_factory=list)  # done after speaking
    note: str | None = None       # a note turn: what came in (e.g. a background result), tagged as such

    @property
    def answered(self) -> bool:
        return bool(self.assistant and self.assistant.strip())


class ConversationContext:
    """One per session (each NaiveAgentComponent creates its own). Subscribes to BotSpokeFrame and, once bound
    to a controller, broadcasts a ConversationFrame with the whole history whenever it changes (for the page)."""

    control_frames = (BotSpokeFrame,)

    def __init__(self, 
            max_turns: int = 50, 
            partial: str = "drop", 
            interrupted_marker: str = "... ..."
        ):
        if partial not in ("drop", "cut"):
            raise ValueError(f"partial must be 'drop' or 'cut', got {partial!r}")
        self.max_turns = max_turns
        self.partial = partial
        self.interrupted_marker = interrupted_marker
        self.turns: list[ContextTurn] = []
        self.controller = None

    def bind(self, controller):
        """Receive BotSpokeFrame from the controller, and publish changes through it."""
        self.controller = controller
        controller.attach(self)

    def _publish(self):
        if self.controller is not None:
            self.controller.receive(ConversationFrame(turns=self.snapshot()))

    def _find(self, utterance_id: int | None) -> ContextTurn | None:
        for turn in reversed(self.turns):
            if turn.utterance_id == utterance_id:
                return turn
        return None

    # ---- writing ----

    def add_user(self, utterance_id: int | None, text: str):
        
        last = self.turns[-1] if self.turns else None
        # aggregator有一个机制，bot在思考的时候被用户打断了，这时候，aggregator会合并上一轮被打断的消息和新的用户输入，形成一个新的turn
        # 此处做一个检查，如果上一轮的的消息没有被回答，且新的用户输入是上一轮消息的延续，则复用上一轮的turn，而不是新建一个turn
        # 此时，替换对话历史中的最后一轮。
        if last is not None and last.user is not None and not last.answered and text.startswith(last.user):
            logger.debug(f"[#{utterance_id}] re-opened turn #{last.utterance_id} replaced: {text!r}")
            self.turns[-1] = ContextTurn(utterance_id, text)
            
        # 如果不是思考时被打断，直接新建一个Turn
        else:
            self.turns.append(ContextTurn(utterance_id, text))
            
        # 删除超过最大轮次的对话历史
        del self.turns[:-self.max_turns]
        self._publish()

    def add_note(self, utterance_id: int | None, text: str):
        """Something came in that nobody said (a background result): a note where it arrived, on the user's
        side. The bot may then speak in this turn (set_generated with the same id), or not."""
        self.turns.append(ContextTurn(utterance_id, None, note=text))
        del self.turns[:-self.max_turns]
        self._publish()

    def add_action(self, utterance_id: int | None, tool: str, args: dict, result: str):
        """The bot did something in this turn, after what it said (e.g. handed a task to the background)."""
        turn = self._find(utterance_id)
        if turn is None:
            return
        turn.actions.append(Action(tool, args, result, f"ctx_{utterance_id}_a{len(turn.actions)}"))
        self._publish()

    def set_generated(self, utterance_id: int | None, text: str):
        """The LLM finished the reply: provisional until the transport reports what was heard."""
        turn = self._find(utterance_id)
        if turn is None:
            return
        turn.generated = text
        if not turn.reported:
            turn.assistant = text
        self._publish()

    def set_spoken(self, frame: BotSpokeFrame):
        turn = self._find(frame.utterance_id)
        if turn is None or (turn.reported and not turn.interrupted):
            return  # not a turn of this conversation, or already complete
        turn.reported = True
        turn.interrupted = frame.interrupted
        if frame.sentences is None:
            # the transport could not tell which text was played (VolTTS2): when cut off, estimate it from
            # the seconds played; otherwise (or without a generated reply yet) keep the generated text
            if frame.interrupted and frame.played_secs is not None and turn.generated:
                turn.assistant = heard_by_time(turn.generated, frame.played_secs)
        else:
            turn.assistant = self._heard_text(frame.sentences)
        if frame.interrupted:
            done = sum(1 for _, f in frame.sentences or [] if f >= FULLY_HEARD)
            total = len(frame.sentences) if frame.sentences is not None else f"? ({frame.played_secs}s played)"
            logger.info(f"[#{frame.utterance_id}] reply cut off, heard {done}/{total} sentence(s): {turn.assistant!r}")
        self._publish()

    def on_control(self, frame):
        if isinstance(frame, BotSpokeFrame):
            self.set_spoken(frame)

    def _heard_text(self, sentences: list[tuple[str, float]]) -> str:
        """Join what was heard. A TTS chunk may hold several sentences (the LLM streamed faster than one
        sentence at a time): a partly heard chunk keeps the sentences that fit in the fraction played,
        assuming audio proportional to characters."""
        text = ""
        for chunk, fraction in sentences:
            if fraction >= FULLY_HEARD:
                text = _join_text(text, chunk)
                continue
            budget = fraction * len(chunk)
            for sentence in split_sentences(chunk):
                if len(sentence) <= budget:
                    text = _join_text(text, sentence)
                    budget -= len(sentence)
                    continue
                if self.partial == "cut" and budget > 0:
                    cut = sentence[:int(budget)].rstrip()
                    if cut:
                        text = _join_text(text, cut + "…")
                break
            break  # nothing after a chunk cut off was heard
        return text

    def strip_markers(self, text: str, *extra: str) -> str:
        """`strip_markers` with this context's interrupted marker, plus `extra` markers of the caller."""
        return strip_markers(text, self.interrupted_marker, *extra)

    def clear(self):
        self.turns.clear()
        self._publish()

    def snapshot(self) -> list[dict]:
        """The turns as plain dicts: `said` is exactly what the LLM gets as the bot's message next turn."""
        return [
            {
                "utterance_id": t.utterance_id,
                "user": t.user,
                "said": self._said(t),
                "heard": t.assistant if t.reported else None,
                "generated": t.generated,
                "reported": t.reported,
                "interrupted": t.interrupted,
                "actions": [{"tool": a.tool, "args": a.args, "result": a.result} for a in t.actions],
                "note": t.note,
            }
            for t in self.turns
        ]

    # ---- reading ----

    def _said(self, turn: ContextTurn) -> str | None:
        if not turn.answered:
            return None
        text = turn.assistant.strip()
        if turn.interrupted and self.interrupted_marker:
            text += self.interrupted_marker
        return text

    def prompt_and_history(self, utterance_id: int | None) -> tuple[str, list[ModelMessage]]:
        """For the turn `utterance_id`: the user prompt and the pydantic-ai history before it.

        User turns left unanswered just before it are part of the prompt, so user and assistant alternate.
        Notes count as user turns: what came in, on the user's side, merged with what the user said around it.
        Actions are tool calls at the end of the bot's message, their results at the start of what follows.
        """
        index = next((i for i in range(len(self.turns) - 1, -1, -1)
                      if self.turns[i].utterance_id == utterance_id), None)
        if index is None:
            raise KeyError(f"turn #{utterance_id} is not in the context: add_user() first")
        history: list[ModelMessage] = []
        parts: list = []         # the request being built: tool results, then the user's side
        pending: list[str] = []  # user turns and notes since the last thing the user heard from the bot

        for i, turn in enumerate(self.turns[:index + 1]):
            pending.append(turn.user if turn.user is not None else turn.note or "")
            if i == index:
                break
            said = self._said(turn)
            calls = [a.call() for a in turn.actions]
            if not said and not calls:
                continue
            parts.append(UserPromptPart("\n".join(pending)))
            pending = []
            history.append(ModelRequest(parts=parts))
            history.append(ModelResponse(parts=([TextPart(said)] if said else []) + calls))
            parts = [a.returned() for a in turn.actions]
        if parts:
            history.append(ModelRequest(parts=parts))
        return "\n".join(pending), history

    def transcript(self) -> str:
        """Readable dump, for logs and debugging."""
        lines = []
        for turn in self.turns:
            tag = f"[#{turn.utterance_id}]"
            if turn.user is not None:
                lines.append(f"{tag} user: {turn.user}")
            if turn.note is not None:
                lines.append(f"{tag} note: {turn.note}")
            said = self._said(turn)
            if said:
                state = "heard" if turn.reported else "generated"
                lines.append(f"{tag} bot ({state}): {said}")
            lines += [f"{tag} bot did: {a.tool}({a.args}) -> {a.result}" for a in turn.actions]
        return "\n".join(lines)

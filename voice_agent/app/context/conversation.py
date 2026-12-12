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
(handing a task to the background, cancelling one), and, for a turn the bot opened on its own, the `lookups`
it made before speaking (checking a task's result). They go into the history as tool calls and tool results,
the model's own format for things done rather than said: the next turn knows what it promised and handed
off, and there is no text marker to copy into a reply.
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
_SENTENCE = re.compile(r"[^。！？!?.\n]*[。！？!?.\n]+[”’」』）)】\]》\"']*|[^。！？!?.\n]+$")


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
    utterance_id: int | None
    user: str | None              # None: the bot spoke on its own (after `lookups`), nobody said anything
    assistant: str | None = None  # what the bot said: provisional (generated) until the transport reports
    reported: bool = False        # assistant is what the transport says was heard
    interrupted: bool = False
    generated: str | None = None  # the whole reply the LLM generated, heard or not (for display)
    actions: list[Action] = field(default_factory=list)  # done after speaking
    lookups: list[Action] = field(default_factory=list)  # done before speaking, in a turn the bot opened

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

    def add_notice(self, utterance_id: int | None, lookups: list[tuple[str, dict, str]]):
        """A turn the bot opens on its own: it looked things up (tool, args, result), then speaks."""
        turn = ContextTurn(utterance_id, None)
        turn.lookups = [Action(tool, args, result, f"ctx_{utterance_id}_l{i}") for i, (tool, args, result) in enumerate(lookups)]
        self.turns.append(turn)
        del self.turns[:-self.max_turns]
        self._publish()

    def add_action(self, utterance_id: int | None, tool: str, args: dict, result: str):
        """The bot did something in this turn, after what it said (e.g. handed a task to the background)."""
        turn = self._find(utterance_id)
        if turn is None:
            return
        turn.actions.append(Action(tool, args, result, f"ctx_{utterance_id}_a{len(turn.actions)}"))
        self._publish()

    def drop(self, utterance_id: int | None):
        """Forget a turn, e.g. one the bot opened and then decided to stay silent in."""
        turn = self._find(utterance_id)
        if turn is not None:
            self.turns.remove(turn)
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
            pass  # the transport could not tell which text was played: keep the generated one
        else:
            turn.assistant = self._heard_text(frame.sentences)
        if frame.interrupted:
            done = sum(1 for _, f in frame.sentences or [] if f >= FULLY_HEARD)
            total = len(frame.sentences) if frame.sentences is not None else "?"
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
                "lookups": [{"tool": a.tool, "args": a.args, "result": a.result} for a in t.lookups],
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

    def prompt_and_history(self, utterance_id: int | None) -> tuple[str | None, list[ModelMessage]]:
        """For the turn `utterance_id`: the user prompt and the pydantic-ai history before it.

        User turns left unanswered just before it are part of the prompt, so user and assistant alternate.
        Actions are tool calls at the end of the bot's message, their results at the start of what follows.
        For a turn the bot opened on its own the prompt is None: the history ends with the results of its
        lookups, and the model carries on from there.
        """
        index = next((i for i in range(len(self.turns) - 1, -1, -1)
                      if self.turns[i].utterance_id == utterance_id), None)
        if index is None:
            raise KeyError(f"turn #{utterance_id} is not in the context: add_user() first")
        history: list[ModelMessage] = []
        pending: list[str] = []            # user turns since the last thing the user heard from the bot
        returns: list[ToolReturnPart] = []  # results of the last tool calls, opening the next request

        def request(*parts):
            nonlocal returns
            history.append(ModelRequest(parts=[*returns, *parts]))
            returns = []

        for i, turn in enumerate(self.turns[:index + 1]):
            current = i == index
            if turn.user is not None:
                pending.append(turn.user)
                if current:
                    break
            else:
                # the bot looked something up, unprompted: a tool call of its own, after its last message
                calls = [a.call() for a in turn.lookups]
                if pending:
                    request(UserPromptPart("\n".join(pending)))
                    pending = []
                    history.append(ModelResponse(parts=calls))
                elif not returns and history and isinstance(history[-1], ModelResponse):
                    history[-1] = ModelResponse(parts=[*history[-1].parts, *calls])
                else:
                    if returns:
                        request()
                    history.append(ModelResponse(parts=calls))
                returns = [a.returned() for a in turn.lookups]
                if current:
                    request()
                    return None, history
            said = self._said(turn)
            calls = [a.call() for a in turn.actions]
            if not said and not calls:
                continue
            if turn.user is not None:
                request(UserPromptPart("\n".join(pending)))
                pending = []
            else:
                request()  # the results of its lookups, then what it said
            history.append(ModelResponse(parts=([TextPart(said)] if said else []) + calls))
            returns = [a.returned() for a in turn.actions]
        if returns:
            request()
        return "\n".join(pending), history

    def transcript(self) -> str:
        """Readable dump, for logs and debugging."""
        lines = []
        for turn in self.turns:
            tag = f"[#{turn.utterance_id}]"
            if turn.user is not None:
                lines.append(f"{tag} user: {turn.user}")
            lines += [f"{tag} bot looked up: {a.tool}({a.args})" for a in turn.lookups]
            said = self._said(turn)
            if said:
                state = "heard" if turn.reported else "generated"
                lines.append(f"{tag} bot ({state}): {said}")
            lines += [f"{tag} bot did: {a.tool}({a.args}) -> {a.result}" for a in turn.actions]
        return "\n".join(lines)

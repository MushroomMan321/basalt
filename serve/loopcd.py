"""Zero-LoRA runtime LoopCD detector for Qwen4 Basalt serving (short cycles, long passage cycles, 6-gram/line loops)."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass

DEFAULT_REFLECT_TEXT = (
    "\nWait — I am repeating myself. Let me step back, drop that circular line of thought, "
    "and verify a single direct plan to reach the final answer.\n"
)
VALID_MODES = ("off", "detect", "wrap", "reflect", "stop")
_DELIMITER_CHARS = frozenset("-|=+*:;{}[]()#/`~_.,<>\\\"' ")


@dataclass
class LoopCDConfig:
    """Configuration for Basalt inference-time LoopCD reasoning guard and intervention."""

    mode: str = "off"
    short_max_period: int = 8
    short_min_run: int = 128
    short_warm_in: int = 64
    long_gram: int = 32
    long_min_period: int = 9
    long_min_repeat: int = 384
    ngram_size: int = 6
    ngram_min_repeats: int = 4
    ngram_window_words: int = 256
    ngram_max_unique_ratio: float = 0.45
    line_min_count: int = 12
    line_min_rep_ratio: float = 0.50
    line_min_chars: int = 24
    ngram_warm_in_tokens: int = 512
    enable_entropy_stall: bool = False
    entropy_window: int = 64
    entropy_max_margin: float = 0.08
    max_reflects: int = 1
    reflect_budget_tokens: int = 2048
    reflect_text: str = DEFAULT_REFLECT_TEXT
    wrap_text: str = ""
    answer_repeat_penalty: float = 1.0
    telemetry: bool = False

    def validate(self) -> "LoopCDConfig":
        if self.mode not in VALID_MODES:
            raise ValueError(f"loopcd mode must be one of {VALID_MODES}, got {self.mode!r}")
        if self.short_max_period < 1 or self.short_min_run < 1 or self.short_warm_in < 0:
            raise ValueError("short-cycle bounds must be positive (warm_in >= 0)")
        if self.long_gram < 4 or self.long_min_period <= self.short_max_period or self.long_min_repeat < self.long_gram:
            raise ValueError("long-cycle bounds must satisfy long_gram >= 4, long_min_period > short_max_period, long_min_repeat >= long_gram")
        if self.ngram_size < 2 or self.ngram_min_repeats < 2 or self.ngram_window_words < self.ngram_size:
            raise ValueError("ngram bounds invalid")
        if not 0.0 < self.ngram_max_unique_ratio <= 1.0 or not 0.0 < self.line_min_rep_ratio <= 1.0:
            raise ValueError("ratios must be in (0, 1]")
        if self.max_reflects < 0 or self.reflect_budget_tokens < 0:
            raise ValueError("reflect limits must be >= 0")
        if self.answer_repeat_penalty <= 0.0:
            raise ValueError("answer_repeat_penalty must be > 0")
        return self


@dataclass
class LoopCDEvent:
    """Structured telemetry event produced when a reasoning loop detector fires."""

    triggered: bool
    detector: str
    period: int
    at_reasoning_token: int
    action: str
    detail: str
    reflect_count: int = 0
    tokens_saved_vs_budget: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _is_substantive_line(norm_line: str, min_chars: int) -> bool:
    if len(norm_line) < min_chars:
        return False
    return any(ch not in _DELIMITER_CHARS for ch in norm_line)


class LoopCDDetector:
    """Stateful per-request reasoning loop detector invariant to DFlash2 verify window chunking."""

    def __init__(self, cfg: LoopCDConfig | None = None):
        self.cfg = (cfg or LoopCDConfig()).validate()
        self.total_reasoning_tokens = 0
        self.reflect_count = 0
        self.tokens_since_reflect = 0
        self.events: list[LoopCDEvent] = []
        self._halted = False
        self._reset_window_state()

    def _reset_window_state(self) -> None:
        self._tokens: list[int] = []
        self._last_gram: dict[tuple[int, ...], int] = {}
        self._prev_gram: list[int] = []
        self._partial_word = ""
        self._words: deque[str] = deque(maxlen=self.cfg.ngram_window_words)
        self._partial_line = ""
        self._lines: deque[str] = deque(maxlen=max(self.cfg.line_min_count * 4, 48))
        self._margins: deque[float] = deque(maxlen=self.cfg.entropy_window)
        self._word_added = False
        self._line_added = False
        self._detected_kinds: set[str] = set()

    def reset_after_reflect(self) -> None:
        """Reset active cycle/window buffers after injecting a mid-thinking self-reflection pivot."""
        self.reflect_count += 1
        self.tokens_since_reflect = 0
        self._halted = False
        self._reset_window_state()

    def decide_action(self) -> str:
        """Map current mode and reflection count to intervention action."""
        mode = self.cfg.mode
        if mode == "off":
            return "none"
        if mode == "detect":
            return "detect"
        if mode == "stop":
            return "stop"
        if mode == "reflect":
            if self.reflect_count < self.cfg.max_reflects:
                return "reflect"
            return "wrap"
        return "wrap"

    def push(
        self,
        token_id: int,
        piece: str = "",
        logprob_margin: float | None = None,
        remaining_thinking_budget: int | None = None,
    ) -> LoopCDEvent | None:
        """Consume one committed reasoning token and return a LoopCDEvent if a detector fires."""
        if self.cfg.mode == "off" or self._halted:
            return None

        self.total_reasoning_tokens += 1
        self.tokens_since_reflect += 1
        self._tokens.append(int(token_id))
        n = len(self._tokens)

        # Update rolling 32-token exact index matching long_loop.zig.
        self._prev_gram.append(0)
        if n >= self.cfg.long_gram:
            gkey = tuple(self._tokens[n - self.cfg.long_gram : n])
            prev_end = self._last_gram.get(gkey, 0)
            self._prev_gram[n - 1] = prev_end
            self._last_gram[gkey] = n

        if piece:
            self._ingest_piece(piece)
        if logprob_margin is not None:
            self._margins.append(float(logprob_margin))

        # Check reflect sub-budget exhaustion if already inside a post-reflection attempt.
        if (
            self.reflect_count > 0
            and self.cfg.mode == "reflect"
            and self.cfg.reflect_budget_tokens > 0
            and self.tokens_since_reflect >= self.cfg.reflect_budget_tokens
        ):
            return self._record("reflect_budget", 0, "reflection budget exhausted; wrapping to answer", remaining_thinking_budget)

        # D1: Exact short-period token cycle (p in 1..short_max_period), window-invariant.
        short_p = self._check_short_cycle()
        if short_p is not None:
            return self._record("short_cycle", short_p, f"exact period-{short_p} token cycle over {self.cfg.short_min_run} tokens", remaining_thinking_budget)

        # D2: Exact long-period passage cycle (p >= long_min_period), zero hash-collision false positives.
        long_p = self._check_long_cycle()
        if long_p is not None:
            repeat_len = max(long_p, self.cfg.long_min_repeat)
            return self._record("long_cycle", long_p, f"exact period-{long_p} passage cycle verified over {repeat_len} tokens", remaining_thinking_budget)

        # D3: Quasi-periodic word 6-gram & normalized line repetition after warm-in.
        if n >= self.cfg.ngram_warm_in_tokens:
            if self._word_added:
                self._word_added = False
                hit = self._check_ngram_loop()
                if hit is not None:
                    return self._record("ngram_loop", 0, hit, remaining_thinking_budget)
            if self._line_added:
                self._line_added = False
                hit = self._check_line_loop()
                if hit is not None:
                    return self._record("line_loop", 0, hit, remaining_thinking_budget)

            # D4: Optional low-margin collapsed entropy stall.
            if self.cfg.enable_entropy_stall and len(self._margins) >= self.cfg.entropy_window:
                mean_margin = sum(self._margins) / len(self._margins)
                if mean_margin <= self.cfg.entropy_max_margin:
                    uniq_ratio = self._word_ngram_unique_ratio()
                    if uniq_ratio is not None and uniq_ratio <= 0.65:
                        return self._record(
                            "entropy_stall",
                            0,
                            f"collapsed top-2 margin mean={mean_margin:.4f} with 6-gram unique_ratio={uniq_ratio:.2f}",
                            remaining_thinking_budget,
                        )
        return None

    def _record(self, detector: str, period: int, detail: str, remaining_budget: int | None) -> LoopCDEvent | None:
        action = self.decide_action()
        if action == "detect" and detector in self._detected_kinds:
            return None
        saved = max(0, int(remaining_budget)) if remaining_budget is not None else None
        ev = LoopCDEvent(
            triggered=True,
            detector=detector,
            period=period,
            at_reasoning_token=self.total_reasoning_tokens,
            action=action,
            detail=detail,
            reflect_count=self.reflect_count,
            tokens_saved_vs_budget=saved,
        )
        self.events.append(ev)
        if action == "detect":
            self._detected_kinds.add(detector)
        elif action in ("wrap", "stop"):
            self._halted = True
        return ev

    def _ingest_piece(self, piece: str) -> None:
        for ch in piece:
            if ch.isalnum() or ch == "_":
                self._partial_word += ch.lower()
            elif self._partial_word:
                self._words.append(self._partial_word)
                self._partial_word = ""
                self._word_added = True

            if ch == "\n":
                norm = " ".join(self._partial_line.split()).lower()
                self._partial_line = ""
                if _is_substantive_line(norm, self.cfg.line_min_chars):
                    self._lines.append(norm)
                    self._line_added = True
            else:
                self._partial_line += ch

    def _check_short_cycle(self) -> int | None:
        toks = self._tokens
        n = len(toks)
        run = self.cfg.short_min_run
        warm = self.cfg.short_warm_in
        if n < run + 1:
            return None
        for p in range(1, self.cfg.short_max_period + 1):
            if n < run + p:
                break
            if n - run - p < warm:
                break
            if toks[n - run : n] == toks[n - run - p : n - p]:
                return p
        return None

    def _check_long_cycle(self) -> int | None:
        toks = self._tokens
        n = len(toks)
        if n < self.cfg.long_gram + self.cfg.long_min_period:
            return None
        q = self._prev_gram[n - 1]
        while q > 0 and q + self.cfg.long_min_period > n:
            q = self._prev_gram[q - 1]
        if q == 0:
            return None
        p = n - q
        need = max(p, self.cfg.long_min_repeat)
        if n < need + p:
            return None
        if toks[n - need : n] == toks[n - need - p : n - p]:
            return p
        return None

    def _word_ngram_unique_ratio(self) -> float | None:
        k = self.cfg.ngram_size
        w = list(self._words)
        if len(w) < k * max(self.cfg.ngram_min_repeats, 2):
            return None
        grams = [tuple(w[i : i + k]) for i in range(len(w) - k + 1)]
        return len(set(grams)) / len(grams)

    def _check_ngram_loop(self) -> str | None:
        k = self.cfg.ngram_size
        w = list(self._words)
        if len(w) < k * self.cfg.ngram_min_repeats:
            return None
        grams = [tuple(w[i : i + k]) for i in range(len(w) - k + 1)]
        counts = Counter(grams)
        top_gram, max_rep = counts.most_common(1)[0]
        uniq_ratio = len(counts) / len(grams)
        if max_rep >= self.cfg.ngram_min_repeats and uniq_ratio <= self.cfg.ngram_max_unique_ratio:
            return f"{k}-gram repeated {max_rep}x (unique_ratio={uniq_ratio:.2f}): {' '.join(top_gram)}"
        return None

    def _check_line_loop(self) -> str | None:
        lines = list(self._lines)
        if len(lines) < self.cfg.line_min_count:
            return None
        rep_ratio = 1.0 - (len(set(lines)) / len(lines))
        if rep_ratio >= self.cfg.line_min_rep_ratio:
            top_line, top_cnt = Counter(lines).most_common(1)[0]
            if top_cnt >= 3:
                return f"line repetition_ratio={rep_ratio:.2f} over {len(lines)} lines (top {top_cnt}x: {top_line[:48]!r})"
        return None

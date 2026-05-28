from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SingleSessionMemory:
	max_turns: int = 6
	_turns: list[tuple[str, str]] = field(default_factory=list)

	def add_turn(self, *, user_text: str, assistant_text: str) -> None:
		self._turns.append((user_text.strip(), assistant_text.strip()))
		if self.max_turns > 0 and len(self._turns) > self.max_turns:
			self._turns = self._turns[-self.max_turns :]

	def format_history(self) -> str:
		if not self._turns:
			return ""
		lines = ["Conversation history (most recent last):"]
		for idx, (user_text, assistant_text) in enumerate(self._turns, start=1):
			lines.append(f"User {idx}: {user_text}")
			lines.append(f"Assistant {idx}: {assistant_text}")
		return "\n".join(lines)

	def reset(self) -> None:
		self._turns = []


_single_session: SingleSessionMemory | None = None


def get_single_session_memory(*, max_turns: int) -> SingleSessionMemory:
	global _single_session
	if _single_session is None or _single_session.max_turns != max_turns:
		_single_session = SingleSessionMemory(max_turns=max_turns)
	return _single_session

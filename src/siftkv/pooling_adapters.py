from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence


MATH_SHEPHERD_MODEL = "peiyi9979/math-shepherd-mistral-7b-prm"
SKYWORK_MODEL = "Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B"


class TokenizerLike(Protocol):
    bos_token: str | None
    truncation_side: str

    def encode(self, text: str, **kwargs) -> Sequence[int]: ...
    def decode(self, token_ids: Sequence[int]) -> str: ...


class PRMPoolingAdapter(Protocol):
    config_fingerprint: bytes

    def root(self) -> tuple[tuple[int, ...], tuple[int, ...]]: ...
    def encode(self, response: str) -> tuple[tuple[int, ...], tuple[int, ...]]: ...
    def encode_many(
        self, responses: Sequence[str]
    ) -> Sequence[tuple[tuple[int, ...], tuple[int, ...]]]: ...


@dataclass(slots=True)
class MathShepherdAdapter:
    tokenizer: TokenizerLike
    question: str
    system_prompt: str
    step_tag: str = "ки"
    step_tag_id: int = 12902
    max_length: int = 4096

    @property
    def config_fingerprint(self) -> bytes:
        return (
            f"math-shepherd|{self.step_tag_id}|{self.max_length}|"
            f"{getattr(self.tokenizer, 'name_or_path', '')}"
        ).encode("utf-8")

    @property
    def prompt(self) -> str:
        return self.system_prompt + "\n" + self.question + "\n"

    def root(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        ids = tuple(self.tokenizer.encode(self.prompt + " "))
        return ids, ()

    def encode(self, response: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
        special = response.replace("\n\n", f" {self.step_tag}\n\n")
        if not special.endswith("\n\n"):
            special += f" {self.step_tag}"
        ids = tuple(self.tokenizer.encode(
            f"{self.prompt} {special}",
            truncation=True,
            max_length=self.max_length,
        ))
        markers = tuple(
            index for index, token_id in enumerate(ids)
            if token_id == self.step_tag_id
        )
        return ids, markers


@dataclass(slots=True)
class SkyworkAdapter:
    tokenizer: TokenizerLike
    question: str
    step_token: str = "\n\n"
    max_response_tokens: int = 3072
    _root_ids: tuple[int, ...] | None = field(
        default=None, init=False, repr=False
    )
    _step_ids: dict[str, tuple[int, ...]] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def config_fingerprint(self) -> bytes:
        return (
            f"skywork|{self.step_token!r}|{self.max_response_tokens}|"
            f"{getattr(self.tokenizer, 'name_or_path', '')}"
        ).encode("utf-8")

    def root(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if self._root_ids is None:
            bos_token = self.tokenizer.bos_token or ""
            self._root_ids = tuple(
                self.tokenizer.encode(bos_token + self.question + "\n")
            )
        return self._root_ids, ()

    def encode(self, response: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
        prompt_ids, _ = self.root()
        previous_side = self.tokenizer.truncation_side
        try:
            self.tokenizer.truncation_side = "left"
            response_ids = tuple(self.tokenizer.encode(
                response,
                truncation=True,
                max_length=self.max_response_tokens - len(prompt_ids) - 1,
            ))
        finally:
            self.tokenizer.truncation_side = previous_side
        decoded_response = self.tokenizer.decode(response_ids)

        return self._assemble(prompt_ids, decoded_response)

    def encode_many(
        self, responses: Sequence[str]
    ) -> Sequence[tuple[tuple[int, ...], tuple[int, ...]]]:
        if not responses:
            return ()
        prompt_ids, _ = self.root()
        previous_side = self.tokenizer.truncation_side
        try:
            self.tokenizer.truncation_side = "left"
            batch = self.tokenizer(
                list(responses),
                truncation=True,
                max_length=self.max_response_tokens - len(prompt_ids) - 1,
                add_special_tokens=True,
                padding=False,
            )
        finally:
            self.tokenizer.truncation_side = previous_side
        response_ids = batch["input_ids"]
        batch_decode = getattr(self.tokenizer, "batch_decode", None)
        decoded = (
            batch_decode(response_ids)
            if batch_decode is not None
            else [self.tokenizer.decode(ids) for ids in response_ids]
        )
        return tuple(
            self._assemble(prompt_ids, decoded_response)
            for decoded_response in decoded
        )

    def _assemble(
        self, prompt_ids: tuple[int, ...], decoded_response: str
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:

        ids = list(prompt_ids)
        markers: list[int] = []
        parts = decoded_response.split(self.step_token)
        char_index = 0
        emitted_steps = 0
        for part in parts:
            if part == "" and emitted_steps == 0:
                continue
            step_text = part
            if char_index + len(part) < len(decoded_response):
                step_text += self.step_token
            step_ids = self._step_ids.get(step_text)
            if step_ids is None:
                step_ids = tuple(self.tokenizer.encode(step_text))
                self._step_ids[step_text] = step_ids
            ids.extend(step_ids)
            if step_ids:
                markers.append(len(ids) - 1)
            emitted_steps += 1
            char_index += len(part) + len(self.step_token)
        return tuple(ids), tuple(markers)


def make_pooling_adapter(
    model_path: str,
    tokenizer: TokenizerLike,
    question: str,
    system_prompt: str,
) -> PRMPoolingAdapter:
    normalized = model_path.rstrip("/")
    if normalized.endswith("math-shepherd-mistral-7b-prm"):
        return MathShepherdAdapter(tokenizer, question, system_prompt)
    if normalized.endswith("Skywork-o1-Open-PRM-Qwen-2.5-1.5B"):
        return SkyworkAdapter(tokenizer, question)
    raise NotImplementedError(f"no SiftKV pooling adapter for {model_path}")

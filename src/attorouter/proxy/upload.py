"""Multipart audio uploads: find the ``model`` field, then pass the file through unbuffered.

The router needs the model name before it can pick an upstream, and picking may involve
waiting in the queue, so the request body is read only as far as the ``model`` field. The
bytes read so far are kept (a few hundred bytes when, as with every common client, the form
fields come before the file); the rest of the body is streamed to the upstream as it
arrives. Nothing is written to disk.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator

from ..core.errors import ProxyError

#: How much of the body may be held while looking for ``model``. Only reached when a client
#: sends the file *before* the model field, which forces buffering the file up to there.
MAX_HEAD_BYTES = 32 * 1024 * 1024

_BOUNDARY = re.compile(r"boundary=(?:\"([^\"]+)\"|([^;\s]+))", re.IGNORECASE)
_NAME = re.compile(rb'name="([^"]*)"')


def boundary_of(content_type: str) -> bytes:
    if "multipart/form-data" not in content_type.lower():
        raise ProxyError(
            400, "This endpoint takes multipart/form-data.", code="invalid_content_type"
        )
    match = _BOUNDARY.search(content_type)
    if match is None:
        raise ProxyError(400, "The multipart boundary is missing.", code="invalid_multipart")
    return (match.group(1) or match.group(2)).encode()


def find_field(buffer: bytes | bytearray, boundary: bytes, name: str) -> tuple[int, int] | None:
    """Byte span of form field ``name``'s value in ``buffer``, if its part is complete."""
    delimiter = b"--" + boundary
    wanted = name.encode()
    position = buffer.find(delimiter)
    while position != -1:
        start = position + len(delimiter)
        following = buffer.find(delimiter, start)
        if following == -1:
            return None  # this part is not fully received yet
        part = buffer[start:following]
        header_end = part.find(b"\r\n\r\n")
        if header_end != -1:
            match = _NAME.search(bytes(part[:header_end]))
            if match and match.group(1) == wanted and b"filename=" not in part[:header_end]:
                value_start = start + header_end + 4
                value_end = (
                    following - 2 if buffer[following - 2 : following] == b"\r\n" else following
                )
                return value_start, value_end
        position = following
    return None


class Upload:
    """A client's multipart request, read up to its ``model`` field."""

    def __init__(
        self,
        stream: AsyncIterator[bytes],
        boundary: bytes,
        head: bytearray,
        span: tuple[int, int],
        complete: bool,
        declared_length: int | None = None,
    ) -> None:
        self._declared_length = declared_length
        self._stream = stream
        self.boundary = boundary
        self._head = head
        self._span = span
        self.complete = complete  # the whole body is in memory, so it can be sent again
        self.started = False
        self.model = bytes(head[span[0] : span[1]]).decode("utf-8", errors="replace").strip()

    def length_for(self, model: str) -> int | None:
        """Size of the body once ``model`` is rewritten, if the client said how big it was."""
        if self._declared_length is None:
            return None
        start, end = self._span
        return self._declared_length - (end - start) + len(model.encode())

    @property
    def replayable(self) -> bool:
        return self.complete or not self.started

    async def chunks(self, model: str) -> AsyncIterator[bytes]:
        """The body with ``model`` rewritten to ``model``: the held head, then the rest."""
        self.started = True
        start, end = self._span
        yield bytes(self._head[:start]) + model.encode() + bytes(self._head[end:])
        if not self.complete:
            async for chunk in self._stream:
                yield chunk


async def read_upload(
    stream: AsyncIterator[bytes], content_type: str, declared_length: int | None = None
) -> Upload:
    boundary = boundary_of(content_type)
    head = bytearray()
    iterator = aiter(stream)
    complete = False
    while True:
        span = find_field(head, boundary, "model")
        if span is not None:
            return Upload(iterator, boundary, head, span, complete, declared_length)
        if complete:
            raise ProxyError(400, "Missing required field 'model'.", code="missing_model")
        if len(head) > MAX_HEAD_BYTES:
            raise ProxyError(
                413,
                "The 'model' form field must come before the audio file in the upload.",
                code="request_too_large",
            )
        chunk = await anext(iterator, None)
        if chunk is None:
            complete = True
        else:
            head += chunk

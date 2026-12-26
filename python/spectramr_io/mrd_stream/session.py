"""An MRD server and client over TCP, from the standard library.

THE PROTOCOL HAS NO AUTHENTICATION AND NO ENCRYPTION. Whoever can reach the port can send data and
receive images, and all of it, patient information included, travels in clear. Both ends therefore
refuse any address that is not loopback unless ``allow_remote=True``. Use that only on an isolated
network or behind a tunnel that authenticates and encrypts.
"""

from __future__ import annotations

import ipaddress
import logging
import secrets
import socket
import threading
import time
from collections.abc import Callable, Iterable, Iterator

from spectramr_io.mrd_stream import messages as m
from spectramr_io.mrd_stream.decode import Decoder, Limits, ProtocolError

logger = logging.getLogger(__name__)

PORT = 9002
# A client waits while the server reconstructs, so it is more patient than a server.
CLIENT_LIMITS = Limits(idle_timeout_s=600.0, message_timeout_s=900.0)
# Marks the report of a failed session, after the ``ERROR`` prefix other servers use.
FAILED = "ERROR [spectramr_io session "
Handler = Callable[[m.Message, m.Header, Iterator[m.Message]], Iterable[m.Message]]


class RemoteError(RuntimeError):
    """The server reported that the session failed. ``session`` names it in the server's log."""

    def __init__(self, report: str) -> None:
        super().__init__(report)
        self.session = report[len(FAILED) :].partition("]")[0]


def _address(host: str, port: int, allow_remote: bool) -> tuple[int, tuple]:
    if not host:
        raise ValueError("MRD: the host is empty; name an address")
    family, _, _, _, addr = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0]
    if not allow_remote and not ipaddress.ip_address(addr[0].split("%")[0]).is_loopback:
        raise ValueError(
            f"MRD: {host!r} is not a loopback address, and the protocol has no authentication "
            "or encryption; pass allow_remote=True to use it anyway"
        )
    return family, addr


class Channel:
    """Messages over a connected socket, under the deadlines of ``limits``."""

    def __init__(self, sock: socket.socket, limits: Limits | None = None) -> None:
        self.sock, self.limits = sock, limits or Limits()
        self._end = time.monotonic() + self.limits.session_timeout_s
        self._deadline = self._end
        self._decoder = Decoder(self._recv, self.limits)

    def _recv(self, n: int) -> bytes:
        left = min(self._deadline, self._end) - time.monotonic()
        if left <= 0:
            raise TimeoutError("MRD: the peer exceeded the message or session time limit")
        self.sock.settimeout(min(left, self.limits.idle_timeout_s))
        return self.sock.recv(n)

    def receive(self) -> m.Message | None:
        now = time.monotonic()
        self._deadline = min(self._end, now + self.limits.message_timeout_s)
        return self._decoder.read()

    def send(self, msg: m.Message) -> None:
        parts = m.encode(msg)
        if sum(map(len, parts)) < 1 << 20:  # one packet run; a large image is not copied again
            parts = [b"".join(parts)]
        for part in parts:
            self.sock.settimeout(self.limits.message_timeout_s)
            self.sock.sendall(part)

    def data(self) -> Iterator[m.Message]:
        """The messages up to ``Close``; a stream that ends without one raises."""
        while True:
            msg = self.receive()
            if msg is None:
                raise ProtocolError("the stream ended without a close message")
            if isinstance(msg, m.Close):
                return
            yield msg


def serve_session(channel: Channel, handler: Handler) -> None:
    """One session: configuration, header, then ``handler(config, header, data)``, whose messages
    are sent as it yields them, then ``Close``."""
    config = channel.receive()
    if config is None:
        return
    if not isinstance(config, (m.ConfigFile, m.ConfigText)):
        raise ProtocolError(f"a session starts with a configuration, got {type(config).__name__}")
    header = channel.receive()
    if header is None or isinstance(header, m.Close):
        channel.send(m.Close())
        return
    if not isinstance(header, m.Header):
        raise ProtocolError(
            f"the header must follow the configuration, got {type(header).__name__}"
        )
    data = channel.data()
    for reply in handler(config, header, data):
        channel.send(reply)
    for _ in data:
        pass
    channel.send(m.Close())


class MrdServer:
    """Serves one session at a time. ``port=0`` picks a free port; ``address`` holds it."""

    def __init__(
        self,
        handler: Handler,
        host: str = "127.0.0.1",
        port: int = PORT,
        *,
        allow_remote: bool = False,
        limits: Limits | None = None,
    ) -> None:
        family, addr = _address(host, port, allow_remote)
        self.handler, self.limits = handler, limits or Limits()
        self._sock = socket.create_server(addr[:2], family=family)
        self.address = self._sock.getsockname()[:2]
        if allow_remote:
            logger.warning(
                "MRD server on %s: NO authentication, NO encryption; anyone who reaches it can "
                "send and read data",
                self.address,
            )

    def serve_one(self) -> bool:
        """Accept and serve one session. A failed session returns False: the log gets the detail,
        the peer only the exception type, a session id and the text of a ``ProtocolError``."""
        conn, peer = self._sock.accept()
        with conn:
            channel = Channel(conn, self.limits)
            try:
                serve_session(channel, self.handler)
                return True
            except Exception as exc:  # one bad session must not stop the server
                session = secrets.token_hex(4)
                logger.error("MRD session %s from %s failed", session, peer, exc_info=True)
                # Other messages may hold local paths.
                detail = f": {exc}" if isinstance(exc, ProtocolError) else ""
                try:
                    channel.send(m.Text(f"{FAILED}{session}] {type(exc).__name__}{detail}"))
                    channel.send(m.Close())
                    conn.shutdown(socket.SHUT_WR)
                    conn.settimeout(1.0)
                    while conn.recv(1 << 16) and time.monotonic() < channel._end:
                        pass  # unread bytes would reset the connection and lose the report
                except OSError:
                    logger.debug("the peer left before the error was sent", exc_info=True)
                return False

    def serve_forever(self) -> None:
        while True:
            self.serve_one()

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> MrdServer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def stream(
    messages: Iterable[m.Message],
    host: str = "127.0.0.1",
    port: int = PORT,
    *,
    config: str = "default",
    header: str,
    allow_remote: bool = False,
    limits: Limits | None = None,
) -> Iterator[m.Message]:
    """Send ``config`` (a configuration name), ``header`` and ``messages`` to a server and yield
    what it returns, up to its ``Close``. A session the server reports as failed raises
    ``RemoteError`` after the messages that came before. Sending runs on a second thread, so a server that answers
    while data arrives cannot deadlock the two."""
    family, addr = _address(host, port, allow_remote)
    failure: list[BaseException] = []
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        channel = Channel(sock, limits or CLIENT_LIMITS)
        sock.settimeout(channel.limits.idle_timeout_s)
        sock.connect(addr)
        out = Channel(sock.dup(), channel.limits)  # a timeout of its own for the sending thread

        def send() -> None:
            try:
                out.send(m.ConfigFile(config))
                out.send(m.Header(header))
                for msg in messages:
                    out.send(msg)
                out.send(m.Close())
            except BaseException as exc:  # re-raised on the reading thread
                failure.append(exc)
                if not isinstance(exc, OSError):
                    out.sock.shutdown(socket.SHUT_WR)
            finally:
                out.sock.close()

        sender = threading.Thread(target=send, daemon=True)
        sender.start()
        try:
            for reply in channel.data():
                if isinstance(reply, m.Text) and reply.text.startswith(FAILED):
                    raise RemoteError(reply.text)
                yield reply
        except (OSError, ProtocolError) as exc:
            sender.join(1.0)
            raise (failure[0] if failure else exc) from exc
        sender.join(channel.limits.message_timeout_s)
        if failure and not isinstance(failure[0], OSError):
            raise failure[0]

"""Run the frozen LatentDuet workflow as separate edge and cloud processes."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from queue import Empty, Queue
import socket
from struct import Struct
from threading import Lock, Thread, Timer
from time import monotonic, sleep

from .latentduet import decode_residual, encode_residual
from .run import parse_args, prompt_for_chunk, write_video
from .sampling import generate


_SIZES = Struct("!II")
_EMPTY_HISTORY = hashlib.sha256(b"").hexdigest()


def receive_exact(sock, count):
    data = bytearray()
    while len(data) < count:
        part = sock.recv(count - len(data))
        if not part:
            raise EOFError("Peer closed the stream")
        data.extend(part)
    return bytes(data)


class Channel:
    def __init__(self, sock):
        self.sock = sock
        self.send_lock = Lock()

    def send(self, message, payload=b""):
        header = json.dumps(message, separators=(",", ":")).encode()
        with self.send_lock:
            self.sock.sendall(_SIZES.pack(len(header), len(payload)) + header + payload)

    def receive(self):
        header_size, payload_size = _SIZES.unpack(receive_exact(self.sock, _SIZES.size))
        if not 0 < header_size <= 65_536 or payload_size > 8 * 1024**2:
            raise ValueError("Invalid frame length")
        header = json.loads(receive_exact(self.sock, header_size))
        return header, receive_exact(self.sock, payload_size)


def extend_history(prefix, chunk):
    import torch

    if not torch.isfinite(chunk).all():
        raise ValueError("Cannot commit a non-finite latent")
    return hashlib.sha256(bytes.fromhex(prefix) + chunk.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def generate_role(backend, role, index, history, prompt):
    return generate(backend.open(role, index, history, prompt))[0].detach().cpu()


def reconstruct(prediction, residual, quantization):
    decoded = decode_residual(residual, prediction.shape, quantization)
    return (prediction.to(decoded.dtype) + decoded).to(prediction.dtype)


def expect(channel, kind, index=None):
    message, payload = channel.receive()
    if payload or message.get("kind") != kind or (index is not None and message.get("chunk") != index):
        raise ValueError(f"Expected {kind} for chunk {index}, got {message}")
    return message


def serve_stream(channel, backend, config, log, *, delays, drops):
    import torch

    hello = expect(channel, "hello")
    if hello.get("config") != config:
        channel.send({"kind": "error", "reason": "Endpoint configurations differ"})
        raise ValueError("Endpoint configurations differ")
    channel.send({"kind": "ready"})
    history, prefix = [], _EMPTY_HISTORY
    delayed, send_errors = [], Queue()
    quantization = config["quantization"]
    dtype = torch.float64 if quantization == 0 else torch.float32

    def send_later(message, payload):
        try:
            channel.send(message, payload)
        except OSError as exc:
            send_errors.put(exc)

    try:
        for index in range(config["chunks"]):
            request = expect(channel, "request", index)
            if request["prefix"] != prefix:
                raise RuntimeError(f"Committed histories diverge before chunk {index}")
            prompt = prompt_for_chunk(config["prompt"], config.get("prompt_switch"), index)
            replica = generate_role(backend, "small", index, history, prompt)
            correction = None
            payload = b""
            if index not in drops:
                cloud = generate_role(backend, "large", index, history, prompt)
                payload = encode_residual(cloud.to(dtype) - replica.to(dtype), quantization)
                correction = reconstruct(replica, payload, quantization)
                header = {"kind": "correction", "chunk": index, "prefix": prefix}
                if delays.get(index, 0) > 0:
                    send = Timer(delays[index], send_later, args=(header, payload))
                    delayed.append(send)
                    send.start()
                else:
                    channel.send(header, payload)

            commit = expect(channel, "commit", index)
            if commit["route"] not in ("corrected", "fallback"):
                raise ValueError(f"Invalid commit route for chunk {index}")
            chosen = correction if commit["route"] == "corrected" else replica
            if chosen is None:
                raise ValueError(f"No correction was produced for chunk {index}")
            prefix = extend_history(prefix, chosen)
            if prefix != commit["history"]:
                raise RuntimeError(f"Predictor replay mismatch at committed chunk {index}")
            history.append(chosen)
            log({"chunk": index, "route": commit["route"], "history": prefix,
                 "verified": True, "payload_bytes": len(payload)})

        for send in delayed:
            send.join()
        if not send_errors.empty():
            raise send_errors.get_nowait()
        channel.send({"kind": "done", "history": prefix, "chunks": len(history)})
        return history
    finally:
        for send in delayed:
            send.cancel()


def play_stream(channel, backend, config, deadline_seconds, log):
    arrivals = Queue()
    connected = True

    def disconnect(index):
        nonlocal connected
        connected = False
        log({"event": "cloud_disconnected", "current_chunk": index})

    def receive():
        try:
            while True:
                message, payload = channel.receive()
                arrivals.put((monotonic(), message, payload))
                if message["kind"] in ("done", "error"):
                    return
        except (OSError, EOFError, ValueError) as exc:
            arrivals.put(exc)

    if channel is None:
        disconnect(0)
    else:
        timeout = channel.sock.gettimeout()
        handshake_timeout = deadline_seconds if timeout is None else min(timeout, deadline_seconds)
        channel.sock.settimeout(handshake_timeout)
        try:
            channel.send({"kind": "hello", "config": config})
            expect(channel, "ready")
        except (EOFError, OSError):
            disconnect(0)
        finally:
            channel.sock.settimeout(timeout)
        if connected:
            Thread(target=receive, daemon=True).start()

    def take(timeout):
        arrival = arrivals.get(timeout=timeout)
        if isinstance(arrival, Exception):
            raise arrival
        if arrival[1]["kind"] == "error":
            raise RuntimeError(arrival[1]["reason"])
        return arrival

    history, prefix = [], _EMPTY_HISTORY
    for index in range(config["chunks"]):
        started = monotonic()
        deadline = started + deadline_seconds
        if connected:
            try:
                channel.send({"kind": "request", "chunk": index, "prefix": prefix})
            except OSError:
                disconnect(index)
        prompt = prompt_for_chunk(config["prompt"], config.get("prompt_switch"), index)
        prediction = generate_role(backend, "small", index, history, prompt)
        edge_ready = monotonic()
        selected, route = prediction, "fallback"
        received = 0
        while connected:
            try:
                arrived, header, payload = take(timeout=max(0, deadline - monotonic()))
            except Empty:
                break
            except (EOFError, OSError):
                disconnect(index)
                break
            if header["kind"] != "correction" or header["chunk"] > index:
                raise ValueError(f"Unexpected packet for chunk {index}: {header}")
            if header["chunk"] != index or header["prefix"] != prefix or arrived > deadline:
                log({"event": "discarded", "chunk": header["chunk"], "current_chunk": index,
                     "payload_bytes": len(payload)})
                continue
            selected = reconstruct(prediction, payload, config["quantization"])
            route, received = "corrected", len(payload)
            break

        prefix = extend_history(prefix, selected)
        history.append(selected)
        if connected:
            try:
                channel.send({"kind": "commit", "chunk": index, "history": prefix, "route": route})
            except OSError:
                disconnect(index)
        log({"chunk": index, "route": route, "history": prefix, "received_bytes": received,
             "edge_seconds": edge_ready - started, "commit_seconds": monotonic() - started,
             "edge_ready_by_deadline": edge_ready <= deadline})

    while connected:
        try:
            _, message, payload = take(timeout=channel.sock.gettimeout())
        except (Empty, EOFError, OSError):
            disconnect(len(history))
            break
        if message["kind"] == "correction" and 0 <= message["chunk"] < len(history):
            log({"event": "discarded", "chunk": message["chunk"], "current_chunk": len(history),
                 "payload_bytes": len(payload)})
            continue
        if message != {"kind": "done", "history": prefix, "chunks": len(history)}:
            raise RuntimeError(f"Cloud did not verify the committed history: {message}")
        log({"event": "shared_history_verified", "history": prefix, "chunks": len(history)})
        break
    if not connected:
        log({"event": "local_history_complete", "history": prefix, "chunks": len(history)})
    return history


def wait_for_cloud(log_path, timeout):
    deadline = monotonic() + timeout
    while (remaining := deadline - monotonic()) > 0:
        if log_path.is_file():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("event") == "listening":
                    return event["port"]
        sleep(min(1, remaining))
    raise TimeoutError(f"Cloud did not publish a listening endpoint to {log_path}")


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--role", choices=("edge", "cloud"), required=True)
    parser.add_argument("--address", required=True)
    endpoint = parser.add_mutually_exclusive_group(required=True)
    endpoint.add_argument("--port", type=int)
    endpoint.add_argument("--wait-for-cloud", type=Path, metavar="STREAM_LOG")
    parser.add_argument("--deadline", type=float, default=12.0)
    parser.add_argument("--socket-timeout", type=float, default=900.0)
    parser.add_argument("--delay-chunk", action="append", default=[], metavar="CHUNK=SECONDS")
    options, remaining = parser.parse_known_args()
    if options.wait_for_cloud is not None and options.role != "edge":
        parser.error("--wait-for-cloud requires the edge role")
    args = parse_args(remaining, require_workflow=False)
    delays = {int(index): float(seconds) for index, seconds in (value.split("=", 1) for value in options.delay_chunk)}
    if not math.isfinite(args.duet_quantization) or args.duet_quantization < 0:
        parser.error("Quantization must be finite and nonnegative")
    if not all(math.isfinite(value) and value > 0 for value in (options.deadline, options.socket_timeout)):
        parser.error("Deadline and socket timeout must be finite positive seconds")
    if any(not 0 <= index < args.chunks for index in (*delays, *args.duet_drop_chunk)) or any(
        not math.isfinite(value) or not 0 <= value < options.socket_timeout for value in delays.values()
    ):
        parser.error("Invalid delay or dropped chunk")

    from .backend import Backend

    config = {"chunks": args.chunks, "prompt": args.prompt, "seed": args.seed,
              "context_frames": args.context_frames, "quantization": args.duet_quantization}
    if args.prompt_switch is not None:
        config["prompt_switch"] = args.prompt_switch
    paths = {"large": args.large, "small": args.small, "wan": args.wan}
    devices = {"large": args.large_device, "small": args.small_device, "aux": args.aux_device}
    backend = Backend(args.upstream, paths, devices, args.seed, context_frames=args.context_frames)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "stream.jsonl").open("w", encoding="utf-8", buffering=1) as output:
        def log(row):
            encoded = json.dumps(row)
            output.write(encoded + "\n")
            print(encoded, flush=True)

        roles = ("small", "large") if options.role == "cloud" else ("small",)
        for role in roles:
            generate_role(backend, role, 0, (), args.prompt)
        if args.prompt_switch is not None:
            backend.encode_prompt(args.prompt_switch["prompt"])
        if options.role == "cloud":
            with socket.create_server((options.address, options.port)) as listener:
                listener.settimeout(options.socket_timeout)
                log({"event": "listening", "address": options.address, "port": listener.getsockname()[1]})
                connection, _ = listener.accept()
                with connection:
                    connection.settimeout(options.socket_timeout)
                    serve_stream(Channel(connection), backend, config, log, delays=delays, drops=args.duet_drop_chunk)
        else:
            try:
                port = options.port
                if options.wait_for_cloud is not None:
                    log({"event": "waiting_for_cloud", "stream_log": str(options.wait_for_cloud)})
                    port = wait_for_cloud(options.wait_for_cloud, options.socket_timeout)
                connection = socket.create_connection((options.address, port),
                                                      timeout=min(options.deadline, options.socket_timeout))
            except OSError:
                history = play_stream(None, backend, config, options.deadline, log)
            else:
                with connection:
                    connection.settimeout(options.socket_timeout)
                    history = play_stream(Channel(connection), backend, config, options.deadline, log)
            if not args.skip_video:
                frames = write_video(args.output / "sample.mp4", backend.decode(history))
                log({"event": "video_written", "frames": frames})


if __name__ == "__main__":
    main()

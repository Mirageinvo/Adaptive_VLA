"""Publish operator consent only from a commissioned wired Linux input device."""

from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import select
import stat
import struct
from time import monotonic, sleep

from .interlock import DEFAULT_NODE, absolute_name


# Linux evdev ABI on the Ubuntu amd64 / arm64 hosts supported by this client.
BUS_USB = 0x03
KEY_BITS = 0x300
INPUT_EVENT = struct.Struct("@llHHi")
SAMPLE_PERIOD = 0.025
MAX_SAMPLE_GAP = 0.100
RELEASE_INTERVAL = 0.200


def input_ioctl(number, size):
    return (2 << 30) | (size << 16) | (ord("E") << 8) | number


def has_key(bitmap, code):
    return bool(bitmap[code // 8] & (1 << (code % 8)))


class WiredButton:
    """Check both the open event node and the commissioned by-id USB path."""

    def __init__(self, fd, path, vendor, product, code):
        self.fd, self.path, self.code = fd, path, code
        if type(code) is not int or not 0 <= code < KEY_BITS:
            raise ValueError("Expected a Linux EV_KEY code")
        self.identity = struct.unpack("=4H", fcntl.ioctl(fd, input_ioctl(2, 8), bytes(8)))
        if self.identity[:3] != (BUS_USB, vendor, product):
            raise ValueError("Operator device is not the commissioned USB vendor/product")
        self.file_identity = os.fstat(fd)
        if not stat.S_ISCHR(self.file_identity.st_mode):
            raise ValueError("Operator device must be an evdev character device")
        capabilities = self._bitmap(0x21)  # EVIOCGBIT(EV_KEY)
        if not has_key(capabilities, code):
            raise ValueError("Operator device does not expose the commissioned key")
        self.poll = select.poll()
        self.poll.register(fd, select.POLLERR | select.POLLHUP)

    def _bitmap(self, number):
        size = KEY_BITS // 8
        return fcntl.ioctl(self.fd, input_ioctl(number, size), bytes(size))

    def pressed(self):
        path_identity = self.path.stat()
        fields = ("st_dev", "st_ino", "st_rdev")
        if any(getattr(path_identity, k) != getattr(self.file_identity, k) for k in fields):
            raise OSError("Operator device disappeared or was replaced")
        if self.poll.poll(0):
            raise OSError("Operator device link lost")
        released = False
        # Preserve a brief release even if a subsequent press precedes this poll.
        for _ in range(4):
            try:
                events = os.read(self.fd, 64 * INPUT_EVENT.size)
            except BlockingIOError:
                break
            if not events or len(events) % INPUT_EVENT.size:
                raise OSError("Invalid operator device event stream")
            for _, _, event_type, code, value in INPUT_EVENT.iter_unpack(events):
                if (event_type, code) == (0, 3):  # EV_SYN / SYN_DROPPED
                    raise OSError("Operator input events were dropped")
                if (event_type, code, value) == (1, self.code, 0):  # EV_KEY release
                    released = True
        else:
            raise OSError("Operator device event queue exceeded its bound")
        return has_key(self._bitmap(0x18), self.code) and not released  # EVIOCGKEY


@contextmanager
def open_button(path, vendor, product, code):
    path = path.absolute()
    if path.parent != Path("/dev/input/by-id") or not path.is_symlink():
        raise ValueError("Use the approved /dev/input/by-id symlink for a dedicated wired evdev device")
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        yield WiredButton(fd, path, vendor, product, code)
    finally:
        os.close(fd)


class HeldPermit:
    """Require a release and a new press at startup. Latch any sampling fault."""

    def __init__(self, read, publish, *, clock=monotonic):
        self.read, self.publish, self.clock = read, publish, clock
        self.saw_release = self.faulted = False
        self.enabled = False
        self.inhibit_until = 0.
        self.previous = clock()

    def tick(self):
        try:
            before = self.clock()
            if self.faulted or not 0 <= before - self.previous <= MAX_SAMPLE_GAP:
                raise OSError("Operator sampling interrupted")
            pressed = self.read()
            now = self.clock()
            if not 0 <= now - self.previous <= MAX_SAMPLE_GAP:
                raise OSError("Operator device read exceeded its deadline")
            self.previous = now
            self.saw_release |= not pressed
            if self.enabled and not pressed:
                # Keep the permit withdrawn beyond the client's watchdog even
                # when the operator rapidly presses again or a packet is lost.
                self.inhibit_until = now + RELEASE_INTERVAL
            self.enabled = self.saw_release and pressed and now >= self.inhibit_until
            self.publish(self.enabled)
        except OSError:
            self.faulted = True
            self.publish(False)
            raise


def main():
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("config", type=Path, help="Commissioned USB evdev hold-to-run device")
    parser.add_argument("--check", action="store_true", help="Read the button for 15 seconds without using ROS")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if set(config) != {"device", "usb_vendor", "usb_product", "key_code", "topic"}:
        raise ValueError("Expected the commissioned operator-device configuration")
    if not absolute_name(config["topic"]):
        raise ValueError("Invalid interlock topic")
    vendor = int(config["usb_vendor"], 16)
    product = int(config["usb_product"], 16)

    if args.check:
        print("Release, hold, and release the approved button during the next 15 seconds.", flush=True)
        with open_button(Path(config["device"]), vendor, product, config["key_code"]) as button:
            sequence = []
            deadline = monotonic() + 15
            while monotonic() < deadline:
                value = button.pressed()
                if not sequence or sequence[-1] != value:
                    sequence.append(value)
                    print(json.dumps(dict(pressed=value)), flush=True)
                if sequence[-3:] == [False, True, False]:
                    return
                sleep(SAMPLE_PERIOD)
        raise SystemExit("Did not observe a complete release, hold and release")

    import rclpy
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool

    with open_button(Path(config["device"]), vendor, product, config["key_code"]) as button:
        rclpy.init()
        node = rclpy.create_node(DEFAULT_NODE.lstrip("/"), enable_rosout=False, start_parameter_services=False)
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        publisher = node.create_publisher(Bool, config["topic"], qos)

        def publish(value):
            publisher.publish(Bool(data=value))

        try:
            permit = HeldPermit(button.pressed, publish)
            node.create_timer(SAMPLE_PERIOD, permit.tick)
            print(json.dumps(dict(node=DEFAULT_NODE, topic=config["topic"], device=config["device"])), flush=True)
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            if rclpy.ok():
                publish(False)
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()

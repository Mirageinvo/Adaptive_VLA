"""Validate the station's continuously held ROS permit and its publisher identity."""

import re
from time import time_ns


BOOL = "std_msgs/msg/Bool"
DEFAULT_NODE = "/piper_operator_interlock"
DEFAULT_TOPIC = "/piper/operator_interlock"
_ABSOLUTE_NAME = re.compile(r"(?:/[A-Za-z_][A-Za-z0-9_]*)+")


def absolute_name(value):
    return isinstance(value, str) and _ABSOLUTE_NAME.fullmatch(value) is not None


def publisher_gid(value):
    if not isinstance(value, (bytes, bytearray, tuple, list)):
        raise ValueError("Missing ROS publisher identifier")
    gid = bytes(value)
    if not gid or not any(gid):
        raise ValueError("Missing ROS publisher identifier")
    return gid


class StationPermit:
    """Pin the one discovered endpoint for a session. Restart requires a new session."""

    def __init__(self, node, topic, expected_node, inputs, *, wall_clock=time_ns):
        if not absolute_name(topic) or not absolute_name(expected_node):
            raise ValueError("Provide an absolute ROS topic and publisher node for the interlock")
        self.node = node
        self.topic = topic
        self.expected_node = expected_node
        self.inputs = inputs
        self.wall_clock = wall_clock
        self.gid = None
        self.last_timestamp = 0

    def check(self):
        """Recheck the ROS graph before arming and at every dispatch."""
        endpoints = self.node.get_publishers_info_by_topic(self.topic)
        if len(endpoints) == 1:
            endpoint = endpoints[0]
            fqn = endpoint.node_namespace.rstrip("/") + "/" + endpoint.node_name
            try:
                gid = publisher_gid(endpoint.endpoint_gid)
            except (TypeError, ValueError):
                gid = None
            if fqn == self.expected_node and endpoint.topic_type == BOOL and gid:
                if self.gid is None:
                    self.gid = gid
                if self.gid == gid:
                    return
        reason = f"Interlock requires one unchanged {BOOL} publisher at {self.expected_node} on {self.topic}"
        if self.gid is not None:
            self.inputs.revoke_interlock()
            raise RuntimeError(reason)
        raise ValueError(reason)

    def receive(self, message, message_info):
        if self.gid is None:
            return  # Discovery must pin the graph before any permit is accepted.
        try:
            stamp = message_info["source_timestamp"]
            if type(stamp) is not int or stamp <= self.last_timestamp:
                raise ValueError("Repeated or invalid interlock publication timestamp")
            age_ns = self.wall_clock() - stamp
            if not 0 <= age_ns <= min(self.inputs.max_age_ns, 150_000_000):
                raise ValueError("Stale interlock publication")
            gid = message_info.get("publisher_gid")
            # Humble's Python binding supplies timestamps but not publisher_gid.
            if gid is not None and publisher_gid(gid) != self.gid:
                raise ValueError("Unexpected interlock publisher")
        except (TypeError, ValueError, KeyError, AttributeError):
            self.inputs.update_interlock(False)
            return
        self.last_timestamp = stamp
        self.inputs.update_interlock(message.data is True, age_ns=age_ns)

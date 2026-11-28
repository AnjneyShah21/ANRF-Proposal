"""Optional Paho MQTT bridge with validation, age checks, and bounded deduplication."""
from __future__ import annotations
from collections import deque
from datetime import datetime, timezone
import json, os
from adaptivegrid.edge.telemetry import validate_message

class TelemetryGateway:
    def __init__(self, on_message, *, max_age_seconds=300, duplicate_capacity=20000):
        self.on_message=on_message; self.max_age_seconds=max_age_seconds; self.seen=deque(maxlen=duplicate_capacity); self._seen=set()
    def callback(self, client, userdata, message):
        payload=json.loads(message.payload.decode("utf-8")); clean=validate_message(payload)
        stamp=datetime.fromisoformat(clean["timestamp"]); age=abs((datetime.now(timezone.utc)-stamp).total_seconds())
        if age>self.max_age_seconds: raise ValueError("stale telemetry")
        seq=clean.get("sequence"); key=(clean["site_id"],clean["device_id"],seq if seq is not None else clean["timestamp"])
        if key in self._seen: return
        if len(self.seen)==self.seen.maxlen: self._seen.discard(self.seen[0])
        self.seen.append(key); self._seen.add(key); self.on_message(message.topic,clean)

def run_gateway(on_message):
    try: import paho.mqtt.client as mqtt
    except ImportError as e: raise RuntimeError("Install with `pip install adaptivegrid-ai[mqtt]`") from e
    host=os.environ.get("ADAPTIVEGRID_MQTT_HOST"); username=os.environ.get("ADAPTIVEGRID_MQTT_USERNAME"); password=os.environ.get("ADAPTIVEGRID_MQTT_PASSWORD")
    if not host or not username or not password: raise RuntimeError("Set MQTT host, username and password environment variables")
    client=mqtt.Client(mqtt.CallbackAPIVersion.VERSION2); client.username_pw_set(username,password)
    ca=os.environ.get("ADAPTIVEGRID_MQTT_CA")
    if not ca: raise RuntimeError("Set ADAPTIVEGRID_MQTT_CA; TLS CA is required")
    client.tls_set(ca_certs=ca); gateway=TelemetryGateway(on_message)
    client.on_message=gateway.callback; client.connect(host,int(os.getenv("ADAPTIVEGRID_MQTT_PORT","8883")),60)
    client.subscribe(os.getenv("ADAPTIVEGRID_MQTT_TOPIC","adaptivegrid/sites/+/+"),qos=1); client.loop_forever()

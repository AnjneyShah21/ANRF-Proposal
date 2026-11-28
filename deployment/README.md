# Local API container

Build and start the research-only API:

```bash
docker build -t adaptivegrid-ai .
docker run --rm -p 127.0.0.1:8000:8000 adaptivegrid-ai
```

No MQTT broker or external data-feed is enabled by default. For a lab, run a locally managed Mosquitto instance with authentication and TLS and keep its port off the public internet. Configure secrets via a secret manager/environment at deployment; never commit them. No live-grid interface exists.

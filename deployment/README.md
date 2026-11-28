# Local API container

Build and start the research-only API:

```bash
docker build -t adaptivegrid-ai .
docker run --rm -p 127.0.0.1:8000:8000 adaptivegrid-ai
```

No MQTT broker or external data-feed is enabled by default. For a lab, run a locally managed Mosquitto instance with authentication and TLS and keep its port off the public internet. Configure secrets via a secret manager/environment at deployment; never commit them. No live-grid interface exists.

## Docker Compose

Compose binds the API to `127.0.0.1:8000`, has a health check, and mounts an optional read-only model run directory:

```bash
MODEL_ARTIFACTS_HOST_DIR=./artifacts/nasa-power-bengaluru-2024 docker compose up --build
```

The Compose file intentionally does not start a public MQTT broker. Use a separately managed TLS-enabled broker with authenticated client credentials and strict network rules. Docker/Compose is not installed in the development environment, so this configuration has not been runtime-tested.

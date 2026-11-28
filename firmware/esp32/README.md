# ESP32 low-voltage solar telemetry (example)

This firmware is a starting sample, not tested hardware. It publishes timestamped JSON to `adaptivegrid/sites/<SITE_ID>/generation`. Configure Wi-Fi and broker credentials out of band; use a TLS-enabled broker and validate certificates for deployment. Do not commit credentials.

## Lab setup

Use a small isolated PV panel and suitably rated low-voltage load. An INA219/INA226 measures electrical bus voltage/current; observe breakout-board current and voltage limits and wire per its datasheet. Connect common ground only as specified by the sensor manufacturer. Add calibrated ambient/panel temperature sensors. Use a calibrated pyranometer/reference irradiance sensor for W/m². A photoresistor is only a light proxy. Never connect this prototype to mains or public grid.

Calibrate voltage/current against a traceable meter at several operating points; record calibration version, timestamp, uncertainty and sensor serial. Measure panel output separately from processor consumption. Compute energy by integrating timestamped power samples.

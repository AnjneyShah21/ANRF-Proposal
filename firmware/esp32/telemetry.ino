// Illustrative ESP32 JSON/MQTT publisher. Hardware pins/sensor drivers are board-specific.
// Use a TLS broker and provision credentials outside source control before deployment.
#include <WiFi.h>
#include <PubSubClient.h>
#include <time.h>
const char* WIFI_SSID = "SET_VIA_PROVISIONING";
const char* WIFI_PASSWORD = "SET_VIA_PROVISIONING";
const char* MQTT_HOST = "192.168.1.10";
const char* SITE_ID = "lab-site";
const char* DEVICE_ID = "esp32-01";
WiFiClient network;
PubSubClient mqtt(network);
unsigned long seq = 0;
void connectMqtt() {
  while (!mqtt.connected()) {
    if (mqtt.connect(DEVICE_ID)) break;
    delay(1000);
  }
}
void setup() {
  Serial.begin(115200);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) delay(500);
  configTime(0, 0, "pool.ntp.org", "time.google.com");
  mqtt.setServer(MQTT_HOST, 1883); // Replace with TLS transport/auth for deployment.
}
void loop() {
  if (!mqtt.connected()) connectMqtt();
  mqtt.loop();
  // Replace placeholders with validated sensor reads. Never label proxy lux as W/m².
  float voltageV = 0.0, currentA = 0.0;
  char stamp[32]; time_t now = time(nullptr); struct tm t; gmtime_r(&now, &t);
  strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", &t);
  char payload[320];
  snprintf(payload, sizeof(payload),
    "{\"site_id\":\"%s\",\"device_id\":\"%s\",\"timestamp\":\"%s\",\"measurement\":\"pv_power\",\"value\":%.3f,\"unit\":\"W\",\"source\":\"physical_sensor\",\"quality\":\"unvalidated_example\",\"sequence\":%lu}",
    SITE_ID, DEVICE_ID, stamp, voltageV * currentA, ++seq);
  String topic = String("adaptivegrid/sites/") + SITE_ID + "/generation";
  mqtt.publish(topic.c_str(), payload);
  delay(15000);
}

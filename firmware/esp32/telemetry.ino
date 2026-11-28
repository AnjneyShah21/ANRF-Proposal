// Illustrative ESP32 TLS/MQTT publisher. Hardware pins and sensor drivers are board-specific.
// Copy secrets.h.example to ignored secrets.h and provision values out of band.
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <PubSubClient.h>
#include <time.h>
#include <cstring>
#include "secrets.h"
const char* SITE_ID = "lab-site";
const char* DEVICE_ID = "esp32-01";
WiFiClientSecure network;
PubSubClient mqtt(network);
unsigned long seq = 0;
void connectMqtt() {
  while (!mqtt.connected()) {
    if (mqtt.connect(DEVICE_ID, MQTT_USERNAME, MQTT_PASSWORD)) break;
    delay(1000);
  }
}
void setup() {
  Serial.begin(115200);
  if (strlen(WIFI_SSID)==0 || strlen(MQTT_HOST)==0 || strlen(MQTT_ROOT_CA)==0) {
    Serial.println("Provision Wi-Fi, broker and CA in secrets.h"); while (true) delay(1000);
  }
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) delay(500);
  configTime(0, 0, "pool.ntp.org", "time.google.com");
  network.setCACert(MQTT_ROOT_CA);
  mqtt.setServer(MQTT_HOST, 8883);
}
void loop() {
  if (!mqtt.connected()) connectMqtt();
  mqtt.loop();
  // Replace placeholders with validated sensor reads; never label proxy lux as W/m².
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

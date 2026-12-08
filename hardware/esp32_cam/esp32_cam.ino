#include "esp_camera.h"
#include <WiFi.h>
#include <WiFiUdp.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>
#include <WebServer.h>
#include "secrets.h"   // defines WIFI_SSID and WIFI_PASSWORD

// ===========================
// SERVER
// ===========================
const char* serverCandidates[] = {
    "http://192.168.226.70:5000/upload",
    "http://10.208.227.92:5000/upload"
};
String serverUrl = serverCandidates[0];

const uint16_t DISCOVERY_PORT       = 5001;
const uint16_t DISCOVERY_LOCAL_PORT = 5002;
const bool     USE_HTTPS            = false;

#define MAX_FRAMES          3
#define MAX_UPLOAD_ATTEMPTS 3

// ===========================
// CAMERA PINS (AI-THINKER)
// ===========================
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// ===========================
// FLASH LED
// ===========================
#define FLASH_LED_PIN 4
#define FLASH_ON_MS   150

bool cameraReady = false;

// ===========================
// DEBUG AP
// ===========================
#define DEBUG_AP_SSID     "ESP32CAM-DEBUG"
#define DEBUG_AP_PASSWORD "debug1234"

WebServer debugServer(80);
bool      apActive = false;
String    debugLog = "";

void appendLog(const char* msg) {
    debugLog += String(msg);
    if (debugLog.length() > 4000)
        debugLog = debugLog.substring(debugLog.length() - 4000);
}

// ===========================
// LOGGING
// ===========================
#define LOG(...) do { \
    char _lb[160]; \
    snprintf(_lb, sizeof(_lb), __VA_ARGS__); \
    Serial.print("# "); Serial.print(_lb); \
    appendLog(_lb); \
} while (0)

// ===========================
// FRAME STORAGE
// ===========================
struct Frame {
    uint8_t* buf;
    size_t   len;
};

Frame frames[MAX_FRAMES] = {{nullptr, 0}, {nullptr, 0}, {nullptr, 0}};
long  bufferedCycle = -1;

uint8_t* allocBuf(size_t n) {
    uint8_t* p = (uint8_t*)ps_malloc(n);
    if (!p) p = (uint8_t*)malloc(n);
    return p;
}

void clearFrames() {
    for (int i = 0; i < MAX_FRAMES; i++) {
        free(frames[i].buf);
        frames[i].buf = nullptr;
        frames[i].len = 0;
    }
}

int storedFrameCount() {
    int n = 0;
    for (int i = 0; i < MAX_FRAMES; i++) if (frames[i].buf) n++;
    return n;
}

// ===========================
// WIFI HELPERS
// ===========================
const char* wifiStatusName(wl_status_t s) {
    switch (s) {
        case WL_IDLE_STATUS:     return "IDLE";
        case WL_NO_SSID_AVAIL:   return "NO_SSID_AVAIL (can't see hotspot: name/band/channel)";
        case WL_SCAN_COMPLETED:  return "SCAN_COMPLETED";
        case WL_CONNECTED:       return "CONNECTED";
        case WL_CONNECT_FAILED:  return "CONNECT_FAILED (wrong password / WPA3 / security mismatch)";
        case WL_CONNECTION_LOST: return "CONNECTION_LOST";
        case WL_DISCONNECTED:    return "DISCONNECTED (rejected or dropped by hotspot)";
        default:                 return "UNKNOWN";
    }
}

bool scanForSSID() {
    LOG("Scanning for networks...\n");
    int n = WiFi.scanNetworks();
    bool found = false;
    for (int i = 0; i < n; i++) {
        bool match = (WiFi.SSID(i) == String(WIFI_SSID));
        LOG("  %s[%s] RSSI %d, ch %d\n",
            match ? ">> " : "   ",
            WiFi.SSID(i).c_str(), WiFi.RSSI(i), WiFi.channel(i));
        if (match) found = true;
    }
    WiFi.scanDelete();
    if (!found) LOG("Target SSID NOT found in scan!\n");
    return found;
}

bool connectWiFi(unsigned long timeout_ms = 12000, bool doScan = true) {
    LOG("Connecting to SSID: \"%s\"\n", WIFI_SSID);

    WiFi.persistent(false);
    if (apActive) {
        // Keep the debug AP alive: reset only the station side
        WiFi.disconnect(false);
        WiFi.mode(WIFI_AP_STA);
    } else {
        WiFi.mode(WIFI_OFF);
        delay(200);
        WiFi.mode(WIFI_STA);
    }
    WiFi.setSleep(false);
    WiFi.setAutoReconnect(true);
    delay(200);

    if (doScan) scanForSSID();

    WiFi.setTxPower(WIFI_POWER_15dBm);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    unsigned long t = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t < timeout_ms) {
        if (apActive) debugServer.handleClient();   // keep serving the log page
        delay(10);
    }

    if (WiFi.status() == WL_CONNECTED) {
        LOG("WiFi OK, IP: %s, RSSI: %d dBm\n",
            WiFi.localIP().toString().c_str(), WiFi.RSSI());
        return true;
    }

    LOG("WiFi FAIL, status=%d -> %s\n", WiFi.status(), wifiStatusName(WiFi.status()));
    return false;
}

// ===========================
// DEBUG AP + WEB LOG PAGE
// ===========================
void handleDebugRoot() {
    String html = R"rawhtml(<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="3">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESP32-CAM Debug</title>
<style>
  body { background:#0d1117; color:#c9d1d9; font-family:monospace; margin:0; padding:16px; }
  h2   { color:#58a6ff; margin:0 0 8px; font-size:1.1em; letter-spacing:.05em; }
  .box { background:#161b22; border:1px solid #30363d; border-radius:6px;
         padding:12px; margin-bottom:12px; }
  .label { color:#8b949e; font-size:.8em; margin-bottom:4px; }
  .ok  { color:#3fb950; } .err { color:#f85149; } .warn { color:#d29922; }
  pre  { margin:0; white-space:pre-wrap; word-break:break-all; font-size:.85em;
         max-height:60vh; overflow-y:auto; }
  .ts  { color:#8b949e; }
</style>
</head>
<body>
<h2>&#128247; ESP32-CAM Debug</h2>
)rawhtml";

    html += "<div class='box'><div class='label'>STATUS</div>";
    html += "<span class='";
    html += (WiFi.status() == WL_CONNECTED) ? "ok" : "err";
    html += "'>";
    html += (WiFi.status() == WL_CONNECTED)
            ? ("WiFi CONNECTED &mdash; " + WiFi.localIP().toString())
            : ("WiFi FAILED &mdash; " + String(wifiStatusName(WiFi.status())));
    html += "</span><br>";
    html += "<span class='";
    html += cameraReady ? "ok" : "err";
    html += "'>";
    html += cameraReady ? "Camera OK" : "Camera FAIL";
    html += "</span><br>";
    html += "<span class='label'>Target SSID: </span>";
    html += String(WIFI_SSID);
    html += "<br><span class='label'>Free heap: </span>";
    html += String(ESP.getFreeHeap() / 1024);
    html += " KB";
    html += "</div>";

    html += "<div class='box'><div class='label'>LOG (live, refreshes every 3 s)</div><pre>";
    String escaped = debugLog;
    escaped.replace("&", "&amp;");
    escaped.replace("<", "&lt;");
    html += escaped.length() > 0 ? escaped : "<span class='ts'>No log yet.</span>";
    html += "</pre></div></body></html>";

    debugServer.send(200, "text/html", html);
}

void startDebugAP() {
    if (apActive) return;

    WiFi.mode(WIFI_AP_STA);
    delay(100);

    bool started;
    if (strlen(DEBUG_AP_PASSWORD) >= 8)
        started = WiFi.softAP(DEBUG_AP_SSID, DEBUG_AP_PASSWORD);
    else
        started = WiFi.softAP(DEBUG_AP_SSID);

    if (!started) {
        LOG("Debug AP failed to start!\n");
        return;
    }

    IPAddress ip = WiFi.softAPIP();
    LOG("Debug AP up: SSID=%s  IP=%s\n", DEBUG_AP_SSID, ip.toString().c_str());

    debugServer.on("/", handleDebugRoot);
    debugServer.begin();
    apActive = true;
}

void stopDebugAP() {
    if (!apActive) return;
    debugServer.stop();
    WiFi.softAPdisconnect(true);
    WiFi.mode(WIFI_STA);
    apActive = false;
    LOG("Debug AP stopped (main WiFi connected)\n");
}

// ===========================
// SERVER DISCOVERY (UDP)
// ===========================
bool discoverServer() {
    if (WiFi.status() != WL_CONNECTED) return false;

    LOG("Looking for server via UDP broadcast...\n");
    WiFiUDP udp;
    if (!udp.begin(DISCOVERY_LOCAL_PORT)) return false;

    IPAddress bcast((uint32_t)WiFi.localIP() | ~(uint32_t)WiFi.subnetMask());

    for (int attempt = 0; attempt < 2; attempt++) {
        udp.beginPacket(bcast, DISCOVERY_PORT);
        udp.print("ESP32CAM_DISCOVER");
        udp.endPacket();

        unsigned long t = millis();
        while (millis() - t < 1000) {
            if (udp.parsePacket() > 0) {
                char buf[64];
                int len = udp.read(buf, sizeof(buf) - 1);
                if (len > 0) {
                    buf[len] = 0;
                    unsigned port = 0;
                    if (sscanf(buf, "ESP32CAM_SERVER %u", &port) == 1 && port > 0) {
                        serverUrl = "http://" + udp.remoteIP().toString() + ":" +
                                    String(port) + "/upload";
                        LOG("Server found: %s\n", serverUrl.c_str());
                        udp.stop();
                        return true;
                    }
                }
            }
            delay(20);
        }
    }
    udp.stop();
    LOG("No server answered discovery\n");
    return false;
}

// ===========================
// CAMERA INIT
// ===========================
bool initCamera() {
    camera_config_t config;
    memset(&config, 0, sizeof(config));

    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer   = LEDC_TIMER_0;
    config.pin_d0       = Y2_GPIO_NUM;
    config.pin_d1       = Y3_GPIO_NUM;
    config.pin_d2       = Y4_GPIO_NUM;
    config.pin_d3       = Y5_GPIO_NUM;
    config.pin_d4       = Y6_GPIO_NUM;
    config.pin_d5       = Y7_GPIO_NUM;
    config.pin_d6       = Y8_GPIO_NUM;
    config.pin_d7       = Y9_GPIO_NUM;
    config.pin_xclk     = XCLK_GPIO_NUM;
    config.pin_pclk     = PCLK_GPIO_NUM;
    config.pin_vsync    = VSYNC_GPIO_NUM;
    config.pin_href     = HREF_GPIO_NUM;
    config.pin_sscb_sda = SIOD_GPIO_NUM;
    config.pin_sscb_scl = SIOC_GPIO_NUM;
    config.pin_pwdn     = PWDN_GPIO_NUM;
    config.pin_reset    = RESET_GPIO_NUM;
    config.xclk_freq_hz = 20000000;
    config.pixel_format = PIXFORMAT_JPEG;
    config.frame_size   = FRAMESIZE_VGA;
    config.jpeg_quality = 12;
    config.fb_count     = 1;
    config.fb_location  = CAMERA_FB_IN_PSRAM;
    config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;

    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        LOG("Camera init failed: 0x%x\n", err);
        return false;
    }

    sensor_t* s = esp_camera_sensor_get();
    s->set_vflip(s, 1);
    s->set_hmirror(s, 1);
    return true;
}

// ===========================
// CAPTURE
// ===========================
bool captureFrame(long cycle, int index) {
    if (index < 1 || index > MAX_FRAMES) {
        LOG("Bad frame index %d\n", index);
        return false;
    }

    if (cycle != bufferedCycle || index == 1) {
        clearFrames();
        bufferedCycle = cycle;
    }

    for (int attempt = 1; attempt <= 2; attempt++) {
        digitalWrite(FLASH_LED_PIN, HIGH);
        delay(FLASH_ON_MS);

        camera_fb_t* stale = esp_camera_fb_get();
        if (stale) esp_camera_fb_return(stale);
        camera_fb_t* fb = esp_camera_fb_get();

        digitalWrite(FLASH_LED_PIN, LOW);

        if (!fb) {
            LOG("Frame capture failed (attempt %d)\n", attempt);
            delay(100);
            continue;
        }

        uint8_t* copy = allocBuf(fb->len);
        if (!copy) {
            LOG("Memory alloc failed for frame (%u bytes)\n", (unsigned)fb->len);
            esp_camera_fb_return(fb);
            return false;
        }
        memcpy(copy, fb->buf, fb->len);
        size_t len = fb->len;
        esp_camera_fb_return(fb);

        int slot = index - 1;
        free(frames[slot].buf);
        frames[slot].buf = copy;
        frames[slot].len = len;

        LOG("Frame %ld.%d stored (%u bytes)\n", cycle, index, (unsigned)len);
        return true;
    }
    return false;
}

// ===========================
// HTTP POST
// ===========================
int postBody(uint8_t* body, size_t size, const String& boundary) {
    WiFiClientSecure secure;
    WiFiClient       plain;
    WiFiClient*      client = &plain;
    if (USE_HTTPS) {
        secure.setInsecure();
        client = &secure;
    }

    HTTPClient http;
    if (!http.begin(*client, serverUrl)) return -1;
    http.addHeader("Content-Type", "multipart/form-data; boundary=" + boundary);
    http.setConnectTimeout(4000);
    http.setTimeout(10000);

    int code = http.POST(body, size);
    if (code < 0) {
        LOG("HTTP error %d: %s\n", code, http.errorToString(code).c_str());
    }
    http.end();
    return code;
}

String formField(const String& boundary, const char* name, const String& value) {
    String s = "--" + boundary + "\r\n";
    s += "Content-Disposition: form-data; name=\"";
    s += name;
    s += "\"\r\n\r\n";
    s += value;
    s += "\r\n";
    return s;
}

// ===========================
// BATCH UPLOAD
// ===========================
bool uploadBatch(long cycle, int sensorValue) {
    if (cycle != bufferedCycle) {
        LOG("No frames stored for cycle %ld\n", cycle);
        return false;
    }
    int count = storedFrameCount();
    if (count == 0) {
        LOG("Nothing to upload\n");
        return false;
    }

    String boundary = "----ESP32Boundary7MA4YWxk";
    String preamble = formField(boundary, "cycle",  String(cycle));
    preamble       += formField(boundary, "sensor", String(sensorValue));
    preamble       += formField(boundary, "frames", String(count));

    String partHead[MAX_FRAMES];
    size_t total = preamble.length();
    for (int i = 0; i < MAX_FRAMES; i++) {
        if (!frames[i].buf) continue;
        partHead[i]  = "--" + boundary + "\r\n";
        partHead[i] += "Content-Disposition: form-data; name=\"image" + String(i + 1) + "\"; ";
        partHead[i] += "filename=\"frame_" + String(i + 1) + ".jpg\"\r\n";
        partHead[i] += "Content-Type: image/jpeg\r\n\r\n";
        total += partHead[i].length() + frames[i].len + 2;
    }
    String tail = "--" + boundary + "--\r\n";
    total += tail.length();

    uint8_t* body = allocBuf(total);
    if (!body) {
        LOG("Memory alloc failed for upload body (%u bytes)\n", (unsigned)total);
        return false;
    }

    size_t off = 0;
    memcpy(body + off, preamble.c_str(), preamble.length());  off += preamble.length();
    for (int i = 0; i < MAX_FRAMES; i++) {
        if (!frames[i].buf) continue;
        memcpy(body + off, partHead[i].c_str(), partHead[i].length());  off += partHead[i].length();
        memcpy(body + off, frames[i].buf, frames[i].len);               off += frames[i].len;
        body[off++] = '\r';
        body[off++] = '\n';
    }
    memcpy(body + off, tail.c_str(), tail.length());  off += tail.length();

    LOG("Uploading cycle %ld: %d frames, %u bytes, sensor=%d\n",
        cycle, count, (unsigned)total, sensorValue);

    bool ok = false;
    bool discoveryTried = false;

    for (int attempt = 1; attempt <= MAX_UPLOAD_ATTEMPTS; attempt++) {
        if (WiFi.status() != WL_CONNECTED) {
            LOG("WiFi dropped, reconnecting...\n");
            if (!connectWiFi(15000, false)) continue;
        }

        int code = postBody(body, total, boundary);

        if (code < 0) {
            for (int ci = 0; ci < 2; ci++) {
                if (serverUrl == serverCandidates[ci]) continue;
                serverUrl = serverCandidates[ci];
                LOG("Trying fallback IP: %s\n", serverUrl.c_str());
                code = postBody(body, total, boundary);
                if (code > 0) break;
            }
        }

        if (code < 0 && !discoveryTried) {
            discoveryTried = true;
            if (discoverServer()) code = postBody(body, total, boundary);
        }
        LOG("Upload attempt %d: HTTP %d\n", attempt, code);
        if (code > 0 && code < 400) { ok = true; break; }

        if (attempt < MAX_UPLOAD_ATTEMPTS) delay(1000UL << (attempt - 1));
    }

    free(body);
    if (ok) clearFrames();
    return ok;
}

// ===========================
// SETUP
// ===========================
void setup() {
    Serial.begin(115200);
    Serial.setTimeout(200);
    delay(500);

    esp_log_level_set("cam_hal", ESP_LOG_NONE);

    pinMode(FLASH_LED_PIN, OUTPUT);
    digitalWrite(FLASH_LED_PIN, LOW);

    // Debug AP starts immediately at boot — always available
    startDebugAP();

    // Try hotspot
    bool wifiOk = connectWiFi(8000, true);
    if (!wifiOk) {
        LOG("WiFi retry 1/1...\n");
        wifiOk = connectWiFi(7000, false);
    }

    delay(200);

    cameraReady = initCamera();
    if (cameraReady) LOG("Camera OK\n");
    else             LOG("Camera INIT FAILED\n");

    Serial.println("READY");
}

// ===========================
// LOOP
// ===========================
void loop() {
    if (apActive) debugServer.handleClient();

    if (!Serial.available()) return;

    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.length() == 0) return;

    if (line.startsWith("#PING")) {
        Serial.println("READY");
    }
    else if (line.startsWith("#CAPTURE")) {
        long c = 0;
        int  i = 0;
        int  n = sscanf(line.c_str(), "#CAPTURE %ld %d", &c, &i);
        if (n < 2) { Serial.println("ERR 0 0"); return; }
        if (!cameraReady) cameraReady = initCamera();
        if (!cameraReady) {
            LOG("Camera not ready\n");
            Serial.printf("ERR %ld %d\n", c, i);
            return;
        }
        if (captureFrame(c, i)) Serial.printf("ACK %ld %d\n", c, i);
        else                    Serial.printf("ERR %ld %d\n", c, i);
    }
    else if (line.startsWith("#BATCH")) {
        long c = 0;
        int  s = 0;
        int  n = sscanf(line.c_str(), "#BATCH %ld %d", &c, &s);
        if (n < 1) { Serial.println("ERR 0 0"); return; }
        if (uploadBatch(c, s)) Serial.printf("OK %ld\n", c);
        else                   Serial.printf("ERR %ld 0\n", c);
    }
    else if (line.startsWith("#")) {
        Serial.println("# UNKNOWN CMD");
    }
}
#include <Servo.h>
#include <HardwareSerial.h>

// ===========================
// UART TO ESP32-CAM
// (renamed from Serial1 so it can't clash with the core's own Serial1)
// PA10 = D2 (RX) <- ESP32 TX,   PA9 = D8 (TX) -> ESP32 RX,   GND common
// ===========================
HardwareSerial espSerial(PA10, PA9);

// ===========================
// SERVO — SG90 (180°)
// ===========================
Servo myServo;
#define SERVO_PIN     D7

// ===========================
// MQ SENSOR
// ===========================
#define MQ_PIN        PA0

// ===========================
// SERVO SWEEP
// ===========================
#define ANGLE_MIN     0
#define ANGLE_MAX   180
#define ANGLE_CENTER 90
#define STEP_DEG      1
#define STEP_DELAY    8

// ===========================
// CYCLE TIMING
// ===========================
#define SETTLE_MS      250      // let the servo/camera settle before a photo
#define ACK_TIMEOUT   4000      // capture is local now (flash + 2 grabs + copy)
#define BATCH_TIMEOUT 75000     // > worst-case upload: 3 x (4s connect + 10s reply)
                                //   + backoff + discovery + one WiFi reconnect
#define CYCLE_GAP_MS  8000      // idle time between the END of one cycle and the next
#define SENSOR_PERIOD 1000      // read MQ every 1s

// ===========================
// MQ RING BUFFER
// ===========================
#define MQ_SAMPLES    10

// ===========================
// RESPONSE CODES
// ===========================
#define RESP_TIMEOUT -1
#define RESP_ERR      0
#define RESP_OK       1

// ===========================
// STATE
// ===========================
float currentAngle = 90.0;

int mqBuffer[MQ_SAMPLES];
int mqIndex = 0;

unsigned long lastSensorRead = 0;
unsigned long lastCycleEnd   = 0;

uint32_t cycleCount = 1;          // 32-bit: no wrap-around at 255

String rxBuf;                     // partial line from the ESP32

// ===========================
// SENSOR (NON-BLOCKING)
// ===========================
void readSensorIfDue() {
    if (millis() - lastSensorRead < SENSOR_PERIOD) return;

    int v = analogRead(MQ_PIN);
    mqBuffer[mqIndex] = v;
    mqIndex = (mqIndex + 1) % MQ_SAMPLES;

    Serial.print("MQ: ");
    Serial.println(v);

    lastSensorRead = millis();
}

int sensorAverage() {
    long sum = 0;
    for (int i = 0; i < MQ_SAMPLES; i++) sum += mqBuffer[i];
    return (int)(sum / MQ_SAMPLES);
}

// delay() that keeps sampling the MQ sensor
void waitMs(unsigned long ms) {
    unsigned long t = millis();
    while (millis() - t < ms) {
        readSensorIfDue();
        delay(1);
    }
}

// ===========================
// SMOOTH SWEEP
// ===========================
void sweepTo(float target) {
    if (target < ANGLE_MIN) target = ANGLE_MIN;
    if (target > ANGLE_MAX) target = ANGLE_MAX;

    float delta = target - currentAngle;
    float dir   = (delta >= 0) ? 1.0 : -1.0;
    int   steps = (int)(fabs(delta) / STEP_DEG);

    for (int i = 0; i < steps; i++) {
        currentAngle += dir * STEP_DEG;
        myServo.write((int)currentAngle);
        waitMs(STEP_DELAY);
    }
    currentAngle = target;
    myServo.write((int)currentAngle);
}

// ===========================
// UART HELPERS
// ===========================
void flushEsp() {
    while (espSerial.available()) espSerial.read();
    rxBuf = "";
}

// Non-blocking line reader. Returns true when a full line is available in `out`.
bool readLine(String &out) {
    while (espSerial.available()) {
        char c = espSerial.read();
        if (c == '\n') {
            out = rxBuf;
            rxBuf = "";
            out.trim();
            return true;
        } else if (c != '\r') {
            if (rxBuf.length() < 120) rxBuf += c;
        }
    }
    return false;
}

// Wait for "<okPrefix> <cycle> [index]" or "ERR <cycle> [index]".
// index == 0 means "don't check the index".
// Lines starting with '#' are ESP32 debug output: shown, never matched.
int waitForResponse(const char* okPrefix, uint32_t cycle, uint8_t index,
                    unsigned long timeout_ms) {
    unsigned long start = millis();
    String line;

    while (millis() - start < timeout_ms) {
        readSensorIfDue();

        while (readLine(line)) {
            if (line.length() == 0) continue;

            Serial.print("ESP32: ");
            Serial.println(line);

            if (line.startsWith("#")) continue;

            bool isOk  = line.startsWith(okPrefix);
            bool isErr = line.startsWith("ERR");
            if (!isOk && !isErr) continue;

            unsigned long c2 = 0;
            int i2 = 0;
            int n = sscanf(line.c_str(), "%*s %lu %d", &c2, &i2);
            if (n < 1 || c2 != cycle) continue;
            if (index != 0 && n >= 2 && i2 != index) continue;

            return isOk ? RESP_OK : RESP_ERR;
        }
        delay(1);
    }
    return RESP_TIMEOUT;
}

void sendCapture(uint32_t cycle, uint8_t index) {
    flushEsp();
    espSerial.print("#CAPTURE ");
    espSerial.print(cycle);
    espSerial.print(" ");
    espSerial.println(index);
}

void sendBatch(uint32_t cycle, int sensorValue) {
    flushEsp();
    espSerial.print("#BATCH ");
    espSerial.print(cycle);
    espSerial.print(" ");
    espSerial.println(sensorValue);
}

// ===========================
// SETUP
// ===========================
void setup() {
    Serial.begin(115200);
    espSerial.begin(115200);
    myServo.attach(SERVO_PIN);

    // Pre-fill MQ buffer so the first average isn't garbage
    for (int i = 0; i < MQ_SAMPLES; i++) {
        mqBuffer[i] = analogRead(MQ_PIN);
        delay(20);
    }

    Serial.println("\nSTM32 booting...");

    // ---- Handshake with ESP32 ----
    // Drop anything stale (boot logs, old READY), then ping until we get a
    // fresh, exact "READY" line back.
    Serial.println("Waiting for ESP32 READY (up to 30s)...");
    flushEsp();

    unsigned long t = millis();
    unsigned long lastPing = 0;
    bool ready = false;
    String line;

    while (millis() - t < 30000 && !ready) {
        if (lastPing == 0 || millis() - lastPing > 2000) {
            espSerial.println("#PING");
            Serial.println("Sent: #PING");
            lastPing = millis();
        }
        while (readLine(line)) {
            if (line.length() == 0) continue;
            Serial.print("RX: ");
            Serial.println(line);
            if (line == "READY") { ready = true; break; }
        }
        delay(5);
    }
    Serial.println(ready ? "ESP32 ready!" : "WARNING: no handshake, continuing anyway");

    sweepTo(ANGLE_CENTER);
    waitMs(300);

    lastCycleEnd = millis();
}

// ===========================
// ONE IMAGE CYCLE
// ===========================
void runCycle() {
    Serial.print("\n=== Cycle ");
    Serial.print(cycleCount);
    Serial.println(" ===");

    // ---- Capture 3 frames: 0°, 90°, 180° (stored on the ESP32) ----
    const float angles[3] = {0, 90, 180};
    uint8_t framesOk = 0;

    for (uint8_t i = 0; i < 3; i++) {
        Serial.print("Angle: ");
        Serial.print(angles[i]);
        Serial.println(" deg");

        sweepTo(angles[i]);
        waitMs(SETTLE_MS);

        sendCapture(cycleCount, i + 1);
        int r = waitForResponse("ACK", cycleCount, i + 1, ACK_TIMEOUT);
        if (r == RESP_OK) {
            framesOk++;
        } else if (r == RESP_ERR) {
            Serial.println("Frame capture failed (ESP32 reported ERR) — continuing");
        } else {
            Serial.println("Frame capture timeout — continuing");
        }
    }

    // ---- Return to center ----
    sweepTo(ANGLE_CENTER);
    waitMs(200);

    if (framesOk == 0) {
        Serial.println("No frames captured — skipping upload");
        cycleCount++;
        return;
    }

    // ---- Send batch: ESP32 POSTs all frames + sensor value in one request ----
    int avg = sensorAverage();
    Serial.print("Batch POST, frames = ");
    Serial.print(framesOk);
    Serial.print(", sensor avg = ");
    Serial.println(avg);

    sendBatch(cycleCount, avg);
    int r = waitForResponse("OK", cycleCount, 0, BATCH_TIMEOUT);
    if (r == RESP_OK)           Serial.println("Batch uploaded");
    else if (r == RESP_ERR)     Serial.println("Batch upload failed (ESP32 reported ERR)");
    else                        Serial.println("Batch upload timeout");

    cycleCount++;
}

// ===========================
// MAIN LOOP
// ===========================
void loop() {
    readSensorIfDue();

    // Next cycle starts CYCLE_GAP_MS after the previous one FINISHED
    if (millis() - lastCycleEnd >= CYCLE_GAP_MS) {
        runCycle();
        lastCycleEnd = millis();
    }
}

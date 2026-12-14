// ECE 116 final project - XIAO ESP32-S3 hardware test
// Checks: MPU6050 on I2C, LEDs, button, motor PWM through Q1, shunt current.
// Serial Monitor / Plotter at 115200. Board: XIAO_ESP32S3, USB CDC On Boot: Enabled.
// Keys: 0-9 = 0-90% duty, f = 100%, s = stop, l = LED test, i = I2C scan

#include <Arduino.h>
#include <Wire.h>
#include <math.h>

// XIAO silkscreen -> GPIO
const int PIN_PWM    = 2;   // D1 -> 330R -> Q1 base
const int PIN_SENSE  = 1;   // D0/A0 <- 330R <- J2 <- shunt top (N4)
const int PIN_SDA    = 5;   // D4
const int PIN_SCL    = 6;   // D5
const int PIN_RED    = 4;   // D3  mechanical fault
const int PIN_BLUE   = 43;  // D6  electrical fault
const int PIN_GREEN  = 44;  // D7  normal
const int PIN_BUTTON = 8;   // D9 -> button -> GND

const float R_SHUNT_OHMS = 2.0f;      // replace with your multimeter value
const uint32_t PWM_FREQ_HZ = 20000;   // above hearing range
const uint8_t PWM_BITS = 8;
const float OVERCURRENT_MA = 900.0f; // safety stop for this test
const uint8_t MPU_ADDR = 0x68;

const int SAMPLES_PER_WINDOW = 200;   // ~200 ms at 1 kHz
const uint32_t SAMPLE_PERIOD_US = 1000;
const int ADC_AVERAGE = 32;           // averages out the 20 kHz PWM chopping

int dutyPct = 0;
bool mpuOk = false;

void setDuty(int pct) {
  dutyPct = constrain(pct, 0, 100);
  ledcWrite(PIN_PWM, (uint32_t)(dutyPct * ((1 << PWM_BITS) - 1) / 100));
}

bool mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

int mpuWhoAmI() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x75);
  if (Wire.endTransmission(false) != 0) return -1;
  if (Wire.requestFrom((uint16_t)MPU_ADDR, (size_t)1, true) != 1) return -1;
  return Wire.read();
}

bool mpuReadAccel(float &ax, float &ay, float &az) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint16_t)MPU_ADDR, (size_t)6, true) != 6) return false;
  int16_t x = (Wire.read() << 8) | Wire.read();
  int16_t y = (Wire.read() << 8) | Wire.read();
  int16_t z = (Wire.read() << 8) | Wire.read();
  ax = x / 8192.0f;  // +/-4 g range
  ay = y / 8192.0f;
  az = z / 8192.0f;
  return true;
}

void i2cScan() {
  Serial.println("I2C scan:");
  int found = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) {
      Serial.printf("  device at 0x%02X\n", a);
      found++;
    }
  }
  if (found == 0) Serial.println("  nothing found - check SDA/SCL/VCC/GND");
}

void ledTest() {
  int pins[3] = {PIN_RED, PIN_BLUE, PIN_GREEN};
  const char *names[3] = {"red", "blue", "green"};
  for (int i = 0; i < 3; i++) {
    Serial.printf("LED %s on\n", names[i]);
    digitalWrite(pins[i], HIGH);
    delay(500);
    digitalWrite(pins[i], LOW);
  }
}

float readCurrentmA() {
  uint32_t sum = 0;
  for (int i = 0; i < ADC_AVERAGE; i++) sum += analogReadMilliVolts(PIN_SENSE);
  return (sum / (float)ADC_AVERAGE) / R_SHUNT_OHMS;  // mV / ohm = mA
}

void setup() {
  Serial.begin(115200);
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) { }

  pinMode(PIN_RED, OUTPUT);
  pinMode(PIN_BLUE, OUTPUT);
  pinMode(PIN_GREEN, OUTPUT);
  pinMode(PIN_BUTTON, INPUT_PULLUP);

  ledcAttach(PIN_PWM, PWM_FREQ_HZ, PWM_BITS);
  setDuty(0);

  analogReadResolution(12);
  analogSetPinAttenuation(PIN_SENSE, ADC_11db);  // 0 to ~3.1 V, covers stall current

  Wire.begin(PIN_SDA, PIN_SCL, 400000);
  i2cScan();
  int who = mpuWhoAmI();
  Serial.printf("MPU6050 WHO_AM_I = 0x%02X (0x68 expected; clones may show 0x70/0x72/0x98)\n", who);
  mpuOk = (who >= 0) && mpuWrite(0x6B, 0x00)   // wake up
                     && mpuWrite(0x1A, 0x00)   // DLPF off: ~260 Hz bandwidth
                     && mpuWrite(0x1C, 0x08)   // +/-4 g
                     && mpuWrite(0x19, 0x00);  // 1 kHz output
  Serial.println(mpuOk ? "MPU6050 configured" : "MPU6050 NOT responding");

  ledTest();
  digitalWrite(PIN_GREEN, HIGH);
  Serial.println("keys: 0-9 = 0-90% duty, f = 100%, s = stop, l = LED test, i = I2C scan");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c >= '0' && c <= '9') setDuty((c - '0') * 10);
    else if (c == 'f') setDuty(100);
    else if (c == 's') setDuty(0);
    else if (c == 'l') { ledTest(); digitalWrite(PIN_GREEN, HIGH); }
    else if (c == 'i') i2cScan();
  }

  double sumI = 0, sumI2 = 0, peakI = 0;
  double sx = 0, sy = 0, sz = 0, sxx = 0, syy = 0, szz = 0;
  int accelOk = 0;
  uint32_t start = micros();

  for (int i = 0; i < SAMPLES_PER_WINDOW; i++) {
    uint32_t t0 = micros();
    float mA = readCurrentmA();
    sumI += mA; sumI2 += (double)mA * mA;
    if (mA > peakI) peakI = mA;

    float ax, ay, az;
    if (mpuOk && mpuReadAccel(ax, ay, az)) {
      sx += ax; sy += ay; sz += az;
      sxx += (double)ax * ax; syy += (double)ay * ay; szz += (double)az * az;
      accelOk++;
    }
    while (micros() - t0 < SAMPLE_PERIOD_US) { }
  }
  float windowMs = (micros() - start) / 1000.0f;

  double meanI = sumI / SAMPLES_PER_WINDOW;
  double rippleI = sqrt(fmax(0.0, sumI2 / SAMPLES_PER_WINDOW - meanI * meanI));
  double vibMg = 0, meanAz = 0;
  if (accelOk > 1) {
    double n = accelOk;
    double vx = sxx / n - (sx / n) * (sx / n);
    double vy = syy / n - (sy / n) * (sy / n);
    double vz = szz / n - (sz / n) * (sz / n);
    vibMg = 1000.0 * sqrt(fmax(0.0, vx + vy + vz));  // vibration strength in milli-g
    meanAz = sz / n;
  }
  int btn = (digitalRead(PIN_BUTTON) == LOW) ? 1 : 0;

  if (meanI > OVERCURRENT_MA && dutyPct > 0) {
    setDuty(0);
    digitalWrite(PIN_RED, HIGH);
    Serial.println("OVERCURRENT - motor stopped (press s, then restart)");
  } else if (dutyPct == 0) {
    digitalWrite(PIN_RED, LOW);
  }

  Serial.printf("duty:%d,mean_mA:%.1f,ripple_mA:%.1f,peak_mA:%.1f,vib_mg:%.1f,az_g:%.3f,btn:%d,win_ms:%.0f\n",
                dutyPct, meanI, rippleI, peakI, vibMg, meanAz, btn, windowMs);
}

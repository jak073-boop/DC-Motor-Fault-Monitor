// data_collect.ino  -  ECE 116 motor fault monitor: data-collection firmware
// XIAO ESP32-S3 | Q1 low-side switch on D1 | 2-ohm shunt -> A0 | MPU6050 on I2C
//
// Streams one CSV feature line per 256-sample window (~256 ms at 1 kHz):
//   F,ms,state,run_ok,duty,fs,i_mean,i_std,i_p2p,vib_mg,pk_hz,cent_hz,b0..b7
// state: 0 idle, 1 zero (offset cal), 2 kick, 3 run, 4 latched (safety stop)
// run_ok = 1 only if every sample in the window was in the RUN state.
//
// Serial commands (115200):
//   1 = start at SPEED_LO   2 = start at SPEED_HI   s = stop
//   r = reset latch (or press the button)          ? = print config
//
// Start sequence: motor off ZERO_MS (current offset calibration) ->
//                 KICK_DUTY for KICK_MS (break static friction) -> target duty.
//
// Safety interlock (hardware protection, separate from the classifier policy):
//   window mean > TRIP_INSTANT_MA, or > TRIP_SUSTAIN_MA for TRIP_SUSTAIN_WIN
//   consecutive RUN windows -> motor off, red LED solid, latched until reset.
// Warnings (log + red blink only, no action):
//   SENSE_OPEN: running but current ~0 for 3 windows (sense/drive wire open)
//   MPU_FAIL:   I2C read failures or all-zero accel in a window (re-init tried)

#include <Arduino.h>
#include <Wire.h>
#include <math.h>

// ---------------- pins (silkscreen -> GPIO) ----------------
const int PIN_PWM    = 2;   // D1 -> 220R -> Q1 base
const int PIN_SENSE  = 1;   // A0 <- 330R <- shunt top (Q1 emitter)
const int PIN_SDA    = 5;   // D4
const int PIN_SCL    = 6;   // D5
const int PIN_RED    = 4;   // D3
const int PIN_BLUE   = 43;  // D6
const int PIN_GREEN  = 44;  // D7
const int PIN_BUTTON = 8;   // D9 (button to GND)

// ---------------- configuration ----------------
const float    R_SHUNT_OHMS = 2.0f;
const uint32_t PWM_FREQ_HZ  = 20000;
const uint8_t  PWM_BITS     = 8;
const int      SPEED_LO     = 40;    // %
const int      SPEED_HI     = 60;    // %
const int      KICK_DUTY    = 80;    // %
const uint32_t KICK_MS      = 400;
const uint32_t ZERO_MS      = 300;

const int      FS_HZ   = 1000;
const uint32_t TS_US   = 1000000UL / FS_HZ;
const int      N       = 256;        // window length, power of 2
const int      NBANDS  = 8;          // linear bands over 0..fs/2
const int      ADC_AVG = 4;

const float TRIP_INSTANT_MA  = 1000.0f;
const float TRIP_SUSTAIN_MA  = 700.0f;
const int   TRIP_SUSTAIN_WIN = 3;
const float OPEN_MA          = 5.0f;
const int   OPEN_WIN         = 3;

const uint8_t MPU_ADDR = 0x68;

// ---------------- state ----------------
enum State { ST_IDLE = 0, ST_ZERO = 1, ST_KICK = 2, ST_RUN = 3, ST_LATCH = 4 };
State    state = ST_IDLE;
uint32_t tState = 0;
int      dutyPct = 0;
int      targetDuty = 0;

float    offset_mV = 0.0f;
double   zeroSum = 0.0;
uint32_t zeroCnt = 0;

float bufAx[N], bufAy[N], bufAz[N], bufI[N];
uint8_t bufSt[N];
int   idx = 0;
int   mpuFailsInWin = 0;
uint32_t winStartUs = 0;

float re[N], im[N], pw[N / 2];

int  overCnt = 0;
int  openCnt = 0;
bool warnSense = false, warnMpu = false;
bool blinkPhase = false;
bool mpuOk = false;

uint32_t nextUs = 0;

// ---------------- helpers ----------------
void setDuty(int pct) {
  dutyPct = constrain(pct, 0, 100);
  ledcWrite(PIN_PWM, (uint32_t)(dutyPct * ((1 << PWM_BITS) - 1) / 100));
}

void evt(const char *what) {
  Serial.printf("EVT,%lu,%s\n", (unsigned long)millis(), what);
}

bool mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

bool mpuInit() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x75);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)MPU_ADDR, 1) != 1) return false;
  uint8_t who = Wire.read();
  bool ok = mpuWrite(0x6B, 0x00)    // wake
         && mpuWrite(0x1A, 0x00)    // DLPF 260 Hz
         && mpuWrite(0x1C, 0x08)    // +-4 g
         && mpuWrite(0x19, 0x00);   // 1 kHz sample rate
  return ok && (who == 0x68 || who == 0x70 || who == 0x72 || who == 0x98);
}

bool mpuRead(float &ax, float &ay, float &az) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)MPU_ADDR, 6) != 6) return false;
  int16_t x = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t y = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t z = (int16_t)((Wire.read() << 8) | Wire.read());
  ax = x / 8192.0f; ay = y / 8192.0f; az = z / 8192.0f;   // g at +-4 g
  return true;
}

float readSense_mV() {
  uint32_t s = 0;
  for (int k = 0; k < ADC_AVG; k++) s += analogReadMilliVolts(PIN_SENSE);
  return s / (float)ADC_AVG;
}

// in-place radix-2 FFT
void fft(float *xr, float *xi, int n) {
  for (int i = 1, j = 0; i < n; i++) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { float t = xr[i]; xr[i] = xr[j]; xr[j] = t; t = xi[i]; xi[i] = xi[j]; xi[j] = t; }
  }
  for (int len = 2; len <= n; len <<= 1) {
    float ang = -2.0f * PI / len;
    float wr = cosf(ang), wi = sinf(ang);
    for (int i = 0; i < n; i += len) {
      float cr = 1.0f, ci = 0.0f;
      for (int k = 0; k < len / 2; k++) {
        int a = i + k, b = i + k + len / 2;
        float vr = xr[b] * cr - xi[b] * ci;
        float vi = xr[b] * ci + xi[b] * cr;
        xr[b] = xr[a] - vr; xi[b] = xi[a] - vi;
        xr[a] += vr;        xi[a] += vi;
        float t = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = t;
      }
    }
  }
}

// add the power spectrum of one axis (in mg, mean removed, Hann window) into pw[]
void addAxisSpectrum(const float *a, float mean) {
  for (int i = 0; i < N; i++) {
    float w = 0.5f - 0.5f * cosf(2.0f * PI * i / (N - 1));
    re[i] = (a[i] - mean) * 1000.0f * w;
    im[i] = 0.0f;
  }
  fft(re, im, N);
  for (int k = 0; k < N / 2; k++) pw[k] += re[k] * re[k] + im[k] * im[k];
}

void updateLeds() {
  blinkPhase = !blinkPhase;
  bool warn = warnSense || warnMpu;
  if (state == ST_LATCH) {
    digitalWrite(PIN_RED, HIGH);
    digitalWrite(PIN_GREEN, LOW);
  } else {
    digitalWrite(PIN_RED, warn && blinkPhase ? HIGH : LOW);
    digitalWrite(PIN_GREEN, (state == ST_RUN && !warn) ? HIGH : LOW);
  }
  digitalWrite(PIN_BLUE, LOW);   // reserved for the classifier's "slow" action
}

void stopMotor(State next) {
  setDuty(0);
  state = next;
  tState = millis();
  overCnt = 0;
  openCnt = 0;
}

void startRun(int duty) {
  if (state == ST_LATCH) { evt("START_REFUSED_LATCHED"); return; }
  targetDuty = duty;
  setDuty(0);
  zeroSum = 0; zeroCnt = 0;
  state = ST_ZERO;
  tState = millis();
  warnSense = false;
  overCnt = 0; openCnt = 0;
  char b[32];
  snprintf(b, sizeof(b), "START,%d", duty);
  evt(b);
}

void printConfig() {
  Serial.printf("CFG,fs=%d,N=%d,R_shunt=%.2f,lo=%d,hi=%d,kick=%d%%/%lums,zero=%lums,trip=%.0f/%.0fx%d\n",
                FS_HZ, N, R_SHUNT_OHMS, SPEED_LO, SPEED_HI, KICK_DUTY,
                (unsigned long)KICK_MS, (unsigned long)ZERO_MS,
                TRIP_INSTANT_MA, TRIP_SUSTAIN_MA, TRIP_SUSTAIN_WIN);
}

void printHeader() {
  Serial.print("HDR,ms,state,run_ok,duty,fs,i_mean,i_std,i_p2p,vib_mg,pk_hz,cent_hz");
  for (int b = 0; b < NBANDS; b++) Serial.printf(",b%d", b);
  Serial.println();
}

// ---------------- window processing ----------------
void processWindow(uint32_t winEndUs) {
  // current statistics
  float iSum = 0, iMin = 1e9f, iMax = -1e9f;
  for (int i = 0; i < N; i++) { iSum += bufI[i]; iMin = min(iMin, bufI[i]); iMax = max(iMax, bufI[i]); }
  float iMean = iSum / N;
  float iVar = 0;
  for (int i = 0; i < N; i++) { float d = bufI[i] - iMean; iVar += d * d; }
  float iStd = sqrtf(iVar / N);

  // accel statistics
  float mx = 0, my = 0, mz = 0;
  for (int i = 0; i < N; i++) { mx += bufAx[i]; my += bufAy[i]; mz += bufAz[i]; }
  mx /= N; my /= N; mz /= N;
  float vx = 0, vy = 0, vz = 0;
  for (int i = 0; i < N; i++) {
    float dx = bufAx[i] - mx, dy = bufAy[i] - my, dz = bufAz[i] - mz;
    vx += dx * dx; vy += dy * dy; vz += dz * dz;
  }
  float vibMg = 1000.0f * sqrtf((vx + vy + vz) / N);
  bool allZero = (mx == 0.0f && my == 0.0f && mz == 0.0f);

  // spectrum (sum over axes)
  for (int k = 0; k < N / 2; k++) pw[k] = 0.0f;
  addAxisSpectrum(bufAx, mx);
  addAxisSpectrum(bufAy, my);
  addAxisSpectrum(bufAz, mz);

  float fs = (winEndUs > winStartUs) ? (N * 1e6f / (float)(winEndUs - winStartUs)) : (float)FS_HZ;
  float df = fs / N;
  int   kPk = 2;
  float sumP = 0, sumFP = 0;
  for (int k = 1; k < N / 2; k++) {
    if (k >= 2 && pw[k] > pw[kPk]) kPk = k;
    sumP += pw[k];
    sumFP += pw[k] * k * df;
  }
  float pkHz   = kPk * df;
  float centHz = (sumP > 0) ? sumFP / sumP : 0.0f;
  int binsPerBand = (N / 2) / NBANDS;
  float band[NBANDS];
  for (int b = 0; b < NBANDS; b++) {
    float s = 0;
    int k0 = max(1, b * binsPerBand);
    for (int k = k0; k < (b + 1) * binsPerBand; k++) s += pw[k];
    band[b] = log10f(1.0f + s);
  }

  // run_ok = whole window in RUN
  int runOk = 1;
  for (int i = 0; i < N; i++) if (bufSt[i] != ST_RUN) { runOk = 0; break; }

  // ---- MPU health (warning only) ----
  bool mpuBad = allZero || (mpuFailsInWin > N / 4);
  if (mpuBad && !warnMpu) evt("WARN,MPU_FAIL");
  if (!mpuBad && warnMpu) evt("CLEAR,MPU_FAIL");
  warnMpu = mpuBad;
  if (mpuBad) mpuOk = mpuInit();

  // ---- safety interlock + open-circuit warning ----
  if (state == ST_KICK || state == ST_RUN) {
    if (iMean > TRIP_INSTANT_MA) {
      stopMotor(ST_LATCH);
      char b[48]; snprintf(b, sizeof(b), "TRIP,INSTANT,%.0f", iMean); evt(b);
    }
  }
  if (state == ST_RUN && runOk) {
    overCnt = (iMean > TRIP_SUSTAIN_MA) ? overCnt + 1 : 0;
    if (overCnt >= TRIP_SUSTAIN_WIN) {
      stopMotor(ST_LATCH);
      char b[48]; snprintf(b, sizeof(b), "TRIP,SUSTAINED,%.0f", iMean); evt(b);
    }
    openCnt = (iMean < OPEN_MA) ? openCnt + 1 : 0;
    bool isOpen = openCnt >= OPEN_WIN;
    if (isOpen && !warnSense) evt("WARN,SENSE_OPEN");
    warnSense = isOpen;
  }

  updateLeds();

  Serial.printf("F,%lu,%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f",
                (unsigned long)millis(), (int)state, runOk, dutyPct, fs,
                iMean, iStd, iMax - iMin, vibMg, pkHz, centHz);
  for (int b = 0; b < NBANDS; b++) Serial.printf(",%.3f", band[b]);
  Serial.println();
}

// ---------------- sampling ----------------
void takeSample() {
  uint32_t ms = millis();
  if (state == ST_ZERO && ms - tState >= ZERO_MS) {
    if (zeroCnt > 0) offset_mV = (float)(zeroSum / zeroCnt);
    char b[40]; snprintf(b, sizeof(b), "ZERO,%.1fmV", offset_mV); evt(b);
    setDuty(KICK_DUTY);
    state = ST_KICK; tState = ms;
  } else if (state == ST_KICK && ms - tState >= KICK_MS) {
    setDuty(targetDuty);
    state = ST_RUN; tState = ms;
    evt("RUN");
  }

  if (idx == 0) { winStartUs = micros(); mpuFailsInWin = 0; }

  float mv = readSense_mV();
  if (state == ST_ZERO) { zeroSum += mv; zeroCnt++; }
  bufI[idx] = (mv - offset_mV) / R_SHUNT_OHMS;

  float ax = 0, ay = 0, az = 0;
  if (!mpuRead(ax, ay, az)) mpuFailsInWin++;
  bufAx[idx] = ax; bufAy[idx] = ay; bufAz[idx] = az;
  bufSt[idx] = (uint8_t)state;

  if (++idx >= N) {
    idx = 0;
    processWindow(micros());
  }
}

void handleSerial() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '1')      startRun(SPEED_LO);
    else if (c == '2') startRun(SPEED_HI);
    else if (c == 's') { if (state != ST_LATCH) stopMotor(ST_IDLE); evt("STOP"); }
    else if (c == 'r') { if (state == ST_LATCH) { stopMotor(ST_IDLE); evt("RESET"); } }
    else if (c == '?') { printConfig(); printHeader(); }
  }
}

void handleButton() {
  static uint32_t lastMs = 0;
  if (digitalRead(PIN_BUTTON) == LOW && millis() - lastMs > 300) {
    lastMs = millis();
    if (state == ST_LATCH) { stopMotor(ST_IDLE); evt("RESET,BUTTON"); }
  }
}

// ---------------- setup / loop ----------------
void setup() {
  Serial.begin(115200);
  delay(1500);
  pinMode(PIN_RED, OUTPUT); pinMode(PIN_BLUE, OUTPUT); pinMode(PIN_GREEN, OUTPUT);
  pinMode(PIN_BUTTON, INPUT_PULLUP);
  ledcAttach(PIN_PWM, PWM_FREQ_HZ, PWM_BITS);
  setDuty(0);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_SENSE, ADC_11db);

  Wire.begin(PIN_SDA, PIN_SCL, 400000);
  Wire.setTimeOut(5);
  mpuOk = mpuInit();
  Serial.printf("MPU %s\n", mpuOk ? "ok" : "NOT FOUND");

  // boot-time current offset (motor off)
  double s = 0;
  for (int i = 0; i < 300; i++) { s += readSense_mV(); delay(1); }
  offset_mV = (float)(s / 300.0);

  printConfig();
  printHeader();
  nextUs = micros();
}

void loop() {
  handleSerial();
  handleButton();
  uint32_t now = micros();
  if ((int32_t)(now - nextUs) < 0) return;
  nextUs += TS_US;
  if ((int32_t)(now - nextUs) > (int32_t)(10 * TS_US)) nextUs = now + TS_US;  // resync after a stall
  takeSample();
}

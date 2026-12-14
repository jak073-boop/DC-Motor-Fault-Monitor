// fault_monitor.ino  -  ECE 116 motor fault monitor: on-device inference + event gate  (MODEL v3.1)
// v2 change: model retrained on mount-1 + mount-2 dev runs; band inputs are relative band power.
// v3.3: v3.1 + 23 runs recorded in mount 3 (after MPU re-tightening) + healthy windows from the v3.2 check run, mount-3 data weighted x3; rules fix: SENSE_OPEN uses peak-to-peak current. Based on v3 + healthy windows from the pre-evaluation check run (current setup state). trained on all dev runs + windows from earlier trials, input-noise augmentation; gate TAU 0.90, K 3 (chosen on held-out groups).
// XIAO ESP32-S3 | Q1 low-side switch on D1 | 2-ohm shunt -> A0 | MPU6050 on I2C
//
// Same acquisition and features as data_collect.ino (1 kHz, 256-sample windows,
// 3-axis FFT). Every steady RUN window is classified by an int8 MLP
// (model_weights.h, 12 -> 16 -> 16 -> 3) into normal / mech / elec.
//
// EVENT GATE (frozen configuration)
//   eligible window : state RUN, whole window in RUN, >= SETTLE_MS since the last
//                     duty change, MPU healthy, vibration >= STALL_MG
//   accepted class  : c = argmax(p); accepted only if c != normal and p[c] >= TAU
//   confirmation    : K_CONFIRM consecutive eligible windows with the same accepted class
//   actions         : mech -> STOP  (motor off, red solid, latched)
//                     elec -> SLOW  (limp mode: speed capped at SPEED_LO, blue solid)
//                     normal/other -> never acts
//   repeat suppression: STOP is latched (no further events). While in SLOW, further
//                     elec events are suppressed; a mech event still escalates to STOP.
//   re-arming       : button (D9) or 'r'. From STOP -> idle, armed. From SLOW -> limp
//                     cleared, commanded speed restored, gate settles again.
//
// RULES LAYER (no ML, warn/log only): SENSE_OPEN, MPU_FAIL, STALL.
// SAFETY INTERLOCK (hardware protection): overcurrent trip -> motor off, latched.
//
// Serial output per window:
//   P,ms,state,duty,spd,vib_mg,pk_hz,cent_hz,b0..b7,p_normal,p_mech,p_elec,
//     acc,streak,limp,infer_us,proc_us
//   acc = accepted class this window (-1 = not eligible, 0 = none, 1 mech, 2 elec)
// Events: EVT,ms,<what>   e.g. EVT,123456,ACTION,STOP,mech,0.97
//
// Serial commands: 1 = start lo, 2 = start hi, s = stop, r = re-arm, ? = config

#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include "model_infer.h"

// ---------------- pins ----------------
const int PIN_PWM    = 2;   // D1
const int PIN_SENSE  = 1;   // A0
const int PIN_SDA    = 5;   // D4
const int PIN_SCL    = 6;   // D5
const int PIN_RED    = 4;   // D3
const int PIN_BLUE   = 43;  // D6
const int PIN_GREEN  = 44;  // D7
const int PIN_BUTTON = 8;   // D9

// ---------------- acquisition (identical to data_collect) ----------------
const float    R_SHUNT_OHMS = 2.0f;
const uint32_t PWM_FREQ_HZ  = 20000;
const uint8_t  PWM_BITS     = 8;
const int      SPEED_LO     = 40;
const int      SPEED_HI     = 60;
const int      KICK_DUTY    = 80;
const uint32_t KICK_MS      = 400;
const uint32_t ZERO_MS      = 300;
const int      FS_HZ   = 1000;
const uint32_t TS_US   = 1000000UL / FS_HZ;
const int      N       = 256;
const int      NBANDS  = 8;
const int      ADC_AVG = 4;

// ---------------- event gate (frozen) ----------------
const float    TAU        = 0.90f;
const int      K_CONFIRM  = 3;
const uint32_t SETTLE_MS  = 1000;
const float    STALL_MG   = 60.0f;

// ---------------- safety / rules ----------------
const float TRIP_INSTANT_MA  = 1000.0f;
const float TRIP_SUSTAIN_MA  = 700.0f;
const int   TRIP_SUSTAIN_WIN = 3;
const float OPEN_P2P_MA      = 20.0f;   // open sense/drive wire: peak-to-peak current below this
const int   OPEN_WIN         = 3;
const int   STALL_WIN        = 3;
const uint8_t MPU_ADDR = 0x68;

// ---------------- state ----------------
enum State { ST_IDLE = 0, ST_ZERO = 1, ST_KICK = 2, ST_RUN = 3, ST_LATCH = 4, ST_STOPPED = 5 };
State    state = ST_IDLE;
uint32_t tState = 0;
uint32_t tDutyChange = 0;
int      dutyPct = 0;
int      targetDuty = 0;     // what the operator commanded
bool     limp = false;       // elec action active (speed capped at SPEED_LO)

float    offset_mV = 0.0f;
double   zeroSum = 0.0;
uint32_t zeroCnt = 0;

float bufAx[N], bufAy[N], bufAz[N], bufI[N];
uint8_t bufSt[N];
int   idx = 0;
int   mpuFailsInWin = 0;
uint32_t winStartUs = 0;
float re[N], im[N], pw[N / 2];

int  overCnt = 0, openCnt = 0, stallCnt = 0;
bool warnSense = false, warnMpu = false, warnStall = false;
bool blinkPhase = false;
bool mpuOk = false;

int  streakCls = 0, streakLen = 0;
uint32_t nextUs = 0;

// ---------------- helpers ----------------
void setDuty(int pct) {
  dutyPct = constrain(pct, 0, 100);
  ledcWrite(PIN_PWM, (uint32_t)(dutyPct * ((1 << PWM_BITS) - 1) / 100));
  tDutyChange = millis();
  streakCls = 0; streakLen = 0;          // gate re-settles after any speed change
}

void evt(const char *what) { Serial.printf("EVT,%lu,%s\n", (unsigned long)millis(), what); }

bool mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR); Wire.write(reg); Wire.write(val);
  return Wire.endTransmission() == 0;
}
bool mpuInit() {
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x75);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)MPU_ADDR, 1) != 1) return false;
  uint8_t who = Wire.read();
  bool ok = mpuWrite(0x6B, 0x00) && mpuWrite(0x1A, 0x00) && mpuWrite(0x1C, 0x08) && mpuWrite(0x19, 0x00);
  return ok && (who == 0x68 || who == 0x70 || who == 0x72 || who == 0x98);
}
bool mpuRead(float &ax, float &ay, float &az) {
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)MPU_ADDR, 6) != 6) return false;
  int16_t x = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t y = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t z = (int16_t)((Wire.read() << 8) | Wire.read());
  ax = x / 8192.0f; ay = y / 8192.0f; az = z / 8192.0f;
  return true;
}
float readSense_mV() {
  uint32_t s = 0;
  for (int k = 0; k < ADC_AVG; k++) s += analogReadMilliVolts(PIN_SENSE);
  return s / (float)ADC_AVG;
}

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
  bool warn = warnSense || warnMpu || warnStall;
  bool redSolid = (state == ST_LATCH || state == ST_STOPPED);
  digitalWrite(PIN_RED, redSolid ? HIGH : (warn && blinkPhase ? HIGH : LOW));
  digitalWrite(PIN_BLUE, (limp && !redSolid) ? HIGH : LOW);
  digitalWrite(PIN_GREEN, (state == ST_RUN && !limp && !warn) ? HIGH : LOW);
}

void stopMotor(State next) {
  setDuty(0);
  state = next; tState = millis();
  overCnt = 0; openCnt = 0; stallCnt = 0; warnSense = false; warnStall = false;
}

void startRun(int duty) {
  if (state == ST_LATCH || state == ST_STOPPED) { evt("START_REFUSED_LATCHED"); return; }
  if (limp && duty > SPEED_LO) { evt("START_CAPPED_LIMP"); duty = SPEED_LO; }
  targetDuty = duty;
  setDuty(0);
  zeroSum = 0; zeroCnt = 0;
  state = ST_ZERO; tState = millis();
  warnSense = false; warnStall = false;
  overCnt = 0; openCnt = 0; stallCnt = 0; warnSense = false; warnStall = false;
  char b[32]; snprintf(b, sizeof(b), "START,%d", duty); evt(b);
}

void rearm(const char *src) {
  char b[40];
  if (state == ST_LATCH || state == ST_STOPPED) {
    stopMotor(ST_IDLE); limp = false;
    snprintf(b, sizeof(b), "REARM,%s,from_stop", src); evt(b);
  } else if (limp) {
    limp = false;
    if (state == ST_RUN) setDuty(targetDuty);       // restore commanded speed, gate re-settles
    snprintf(b, sizeof(b), "REARM,%s,from_slow", src); evt(b);
  }
}

void printConfig() {
  Serial.printf("CFG,model=v3.3,rules=p2p,fs=%d,N=%d,lo=%d,hi=%d,tau=%.2f,K=%d,settle=%lums,stall=%.0fmg,model_in=%d\n",
                FS_HZ, N, SPEED_LO, SPEED_HI, TAU, K_CONFIRM, (unsigned long)SETTLE_MS, STALL_MG, MODEL_N_IN);
}
void printHeader() {
  Serial.print("HDR,ms,state,duty,spd,vib_mg,pk_hz,cent_hz");
  for (int b = 0; b < NBANDS; b++) Serial.printf(",b%d", b);
  Serial.println(",p_normal,p_mech,p_elec,acc,streak,limp,infer_us,proc_us");
}

// ---------------- window processing ----------------
void processWindow(uint32_t winEndUs) {
  uint32_t t0 = micros();

  float iSum = 0, iMin = 1e9f, iMax = -1e9f;
  for (int i = 0; i < N; i++) { iSum += bufI[i]; if (bufI[i] < iMin) iMin = bufI[i]; if (bufI[i] > iMax) iMax = bufI[i]; }
  float iMean = iSum / N;
  float iP2P = iMax - iMin;   // peak-to-peak: some samples always land in the PWM on-phase, so this survives aliasing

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

  for (int k = 0; k < N / 2; k++) pw[k] = 0.0f;
  addAxisSpectrum(bufAx, mx); addAxisSpectrum(bufAy, my); addAxisSpectrum(bufAz, mz);

  float fs = (winEndUs > winStartUs) ? (N * 1e6f / (float)(winEndUs - winStartUs)) : (float)FS_HZ;
  float df = fs / N;
  int kPk = 2; float sumP = 0, sumFP = 0;
  for (int k = 1; k < N / 2; k++) {
    if (k >= 2 && pw[k] > pw[kPk]) kPk = k;
    sumP += pw[k]; sumFP += pw[k] * k * df;
  }
  float pkHz = kPk * df;
  float centHz = (sumP > 0) ? sumFP / sumP : 0.0f;
  int binsPerBand = (N / 2) / NBANDS;
  float band[NBANDS], bandS[NBANDS], sumS = 0.0f;
  for (int b = 0; b < NBANDS; b++) {
    float s = 0; int k0 = max(1, b * binsPerBand);
    for (int k = k0; k < (b + 1) * binsPerBand; k++) s += pw[k];
    bandS[b] = s; sumS += s;
    band[b] = log10f(1.0f + s);
  }

  int runOk = 1;
  for (int i = 0; i < N; i++) if (bufSt[i] != ST_RUN) { runOk = 0; break; }

  // ---- rules layer: MPU health ----
  bool mpuBad = allZero || (mpuFailsInWin > N / 4);
  if (mpuBad && !warnMpu) evt("WARN,MPU_FAIL");
  if (!mpuBad && warnMpu) evt("CLEAR,MPU_FAIL");
  warnMpu = mpuBad;
  if (mpuBad) mpuOk = mpuInit();

  // ---- safety interlock + rules ----
  if ((state == ST_KICK || state == ST_RUN) && iMean > TRIP_INSTANT_MA) {
    stopMotor(ST_LATCH);
    char b[48]; snprintf(b, sizeof(b), "TRIP,INSTANT,%.0f", iMean); evt(b);
  }
  if (state == ST_RUN && runOk) {
    overCnt = (iMean > TRIP_SUSTAIN_MA) ? overCnt + 1 : 0;
    if (overCnt >= TRIP_SUSTAIN_WIN) {
      stopMotor(ST_LATCH);
      char b[48]; snprintf(b, sizeof(b), "TRIP,SUSTAINED,%.0f", iMean); evt(b);
    }
    openCnt = (iP2P < OPEN_P2P_MA) ? openCnt + 1 : 0;   // rules fix: mean current aliases to ~0 at 40% duty
    bool isOpen = openCnt >= OPEN_WIN;
    if (isOpen && !warnSense) evt("WARN,SENSE_OPEN");
    warnSense = isOpen;
    stallCnt = (vibMg < STALL_MG) ? stallCnt + 1 : 0;
    bool isStall = stallCnt >= STALL_WIN;
    if (isStall && !warnStall) evt("WARN,STALL");
    if (!isStall && warnStall) evt("CLEAR,STALL");
    warnStall = isStall;
  }

  // ---- classifier + event gate ----
  float p[3] = {NAN, NAN, NAN};
  int acc = -1;
  uint32_t inferUs = 0;
  int spd = (dutyPct >= SPEED_HI) ? 1 : 0;
  bool eligible = (state == ST_RUN) && runOk && (millis() - tDutyChange >= SETTLE_MS)
                  && !warnMpu && (vibMg >= STALL_MG);
  if (eligible) {
    float x[MODEL_N_IN];
    x[0] = (float)spd;
    x[1] = log10f(vibMg < 1.0f ? 1.0f : vibMg);
    x[2] = pkHz;
    x[3] = centHz;
    // v2: relative band power (fraction of total spectral power, log10) - independent of mount coupling gain
    for (int b = 0; b < NBANDS; b++) x[4 + b] = log10f((sumS > 0.0f ? bandS[b] / sumS : 0.0f) + 1e-6f);
    uint32_t ti = micros();
    model_predict(x, p);
    inferUs = micros() - ti;

    int c = 0;
    for (int k = 1; k < 3; k++) if (p[k] > p[c]) c = k;
    acc = (c != 0 && p[c] >= TAU) ? c : 0;
    if (acc == 2 && limp) acc = 0;                 // repeat suppression for SLOW
    if (acc > 0 && acc == streakCls) streakLen++;
    else { streakCls = acc; streakLen = (acc > 0) ? 1 : 0; }

    if (acc > 0 && streakLen >= K_CONFIRM) {
      char b[64];
      if (acc == 1) {
        stopMotor(ST_STOPPED);
        snprintf(b, sizeof(b), "ACTION,STOP,mech,%.3f", p[1]); evt(b);
      } else {
        limp = true;
        if (dutyPct > SPEED_LO) setDuty(SPEED_LO);
        snprintf(b, sizeof(b), "ACTION,SLOW,elec,%.3f,duty=%d", p[2], SPEED_LO); evt(b);
      }
      streakCls = 0; streakLen = 0;
    }
  } else if (state != ST_RUN) {
    streakCls = 0; streakLen = 0;
  }

  updateLeds();
  uint32_t procUs = micros() - t0;

  Serial.printf("P,%lu,%d,%d,%d,%.1f,%.1f,%.1f", (unsigned long)millis(), (int)state, dutyPct, spd,
                vibMg, pkHz, centHz);
  for (int b = 0; b < NBANDS; b++) Serial.printf(",%.3f", band[b]);
  Serial.printf(",%.4f,%.4f,%.4f,%d,%d,%d,%lu,%lu\n", p[0], p[1], p[2], acc, streakLen, (int)limp,
                (unsigned long)inferUs, (unsigned long)procUs);
}

// ---------------- sampling ----------------
void takeSample() {
  uint32_t ms = millis();
  if (state == ST_ZERO && ms - tState >= ZERO_MS) {
    if (zeroCnt > 0) offset_mV = (float)(zeroSum / zeroCnt);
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
  if (++idx >= N) { idx = 0; processWindow(micros()); }
}

void handleSerial() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '1')      startRun(SPEED_LO);
    else if (c == '2') startRun(SPEED_HI);
    else if (c == 's') { if (state != ST_LATCH && state != ST_STOPPED) stopMotor(ST_IDLE); evt("STOP_CMD"); }
    else if (c == 'r') rearm("serial");
    else if (c == '?') { printConfig(); printHeader(); }
  }
}
void handleButton() {
  static uint32_t lastMs = 0;
  if (digitalRead(PIN_BUTTON) == LOW && millis() - lastMs > 300) {
    lastMs = millis();
    rearm("button");
  }
}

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
  double s = 0;
  for (int i = 0; i < 300; i++) { s += readSense_mV(); delay(1); }
  offset_mV = (float)(s / 300.0);

  // self-test: one inference on a fixed vector, timed (latency evidence at boot)
  float x[MODEL_N_IN], p[3];
  for (int i = 0; i < MODEL_N_IN; i++) x[i] = MODEL_MU[i];
  uint32_t t = micros();
  for (int r = 0; r < 100; r++) model_predict(x, p);
  t = micros() - t;
  Serial.printf("SELFTEST,infer_avg_us=%.2f,p=%.3f/%.3f/%.3f,model_bytes=%u\n", t / 100.0f, p[0], p[1], p[2],
                (unsigned)(sizeof(MODEL_W0) + sizeof(MODEL_W1) + sizeof(MODEL_W2) + sizeof(MODEL_B0) +
                           sizeof(MODEL_B1) + sizeof(MODEL_B2) + sizeof(MODEL_MU) + sizeof(MODEL_SD) +
                           sizeof(MODEL_SX) + sizeof(MODEL_SW)));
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
  if ((int32_t)(now - nextUs) > (int32_t)(10 * TS_US)) nextUs = now + TS_US;
  takeSample();
}
